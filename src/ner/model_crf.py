import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel, get_linear_schedule_with_warmup

from src.ner.align import IGNORE_INDEX, load_tokenizer, tokenize_and_align, word_start_mask
from src.ner.crf import CRF, bio_constraints
from src.ner.data import load_splits
from src.ner.metrics import evaluate_tags, print_scores
from src.ner.utils import get_device, load_json, save_json, set_seed


def compact(values, word_starts):
    # moves the first-subtoken positions to the left, in order, so the crf sees one position per word
    lengths = word_starts.sum(dim=1)
    order = torch.argsort((~word_starts).int(), dim=1, stable=True)[:, : int(lengths.max())]
    mask = torch.arange(order.size(1), device=values.device).unsqueeze(0) < lengths.unsqueeze(1)
    if values.dim() == 2:
        return values.gather(1, order).masked_fill(~mask, 0), mask
    index = order.unsqueeze(-1).expand(-1, -1, values.size(-1))
    return values.gather(1, index).masked_fill(~mask.unsqueeze(-1), 0), mask


class TransformerCRF(nn.Module):
    def __init__(self, encoder, num_labels, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(encoder.config.hidden_size, num_labels)
        self.crf = CRF(num_labels)

    def emissions(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.classifier(self.dropout(hidden)).float()

    def forward(self, input_ids, attention_mask, word_starts, labels):
        emissions, mask = compact(self.emissions(input_ids, attention_mask), word_starts)
        tags, _ = compact(labels, word_starts)
        with torch.autocast(device_type=emissions.device.type, enabled=False):
            return self.crf(emissions, tags, mask)

    def decode(self, input_ids, attention_mask, word_starts, allowed=None):
        emissions, mask = compact(self.emissions(input_ids, attention_mask), word_starts)
        return self.crf.decode(emissions, mask, allowed)


def build_features(sentences, tokenizer, label2id, max_length):
    encodings = tokenize_and_align(sentences, tokenizer, label2id, max_length)
    return [
        {
            "input_ids": encodings["input_ids"][i],
            "labels": encodings["labels"][i],
            "word_starts": word_start_mask(encodings.word_ids(i)),
            "num_words": len(sentence["tokens"]),
        }
        for i, sentence in enumerate(sentences)
    ]


def collate(features, pad_id):
    longest = max(len(f["input_ids"]) for f in features)

    def pad(key, value):
        return torch.tensor([f[key] + [value] * (longest - len(f[key])) for f in features])

    return {
        "input_ids": pad("input_ids", pad_id),
        "attention_mask": torch.tensor([[1] * len(f["input_ids"]) + [0] * (longest - len(f["input_ids"])) for f in features]),
        "labels": pad("labels", IGNORE_INDEX),
        "word_starts": pad("word_starts", False),
    }


@torch.no_grad()
def predict(model, features, id2label, batch_size, device, pad_id, allowed=None):
    model.eval()
    if allowed is not None:
        allowed = {key: value.to(device) for key, value in allowed.items()}
    predictions = []
    for i in range(0, len(features), batch_size):
        chunk = features[i:i + batch_size]
        batch = collate(chunk, pad_id)
        paths = model.decode(
            batch["input_ids"].to(device), batch["attention_mask"].to(device), batch["word_starts"].to(device), allowed
        )
        for feature, path in zip(chunk, paths):
            tags = [id2label[j] for j in path]
            predictions.append(tags + ["O"] * (feature["num_words"] - len(tags)))
    return predictions


def parameter_groups(model, lr, crf_lr, weight_decay):
    decay, no_decay = [], []
    for name, parameter in list(model.encoder.named_parameters()) + list(model.classifier.named_parameters()):
        (no_decay if "bias" in name or "LayerNorm" in name or "layer_norm" in name else decay).append(parameter)
    return [
        {"params": decay, "lr": lr, "weight_decay": weight_decay},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
        {"params": list(model.crf.parameters()), "lr": crf_lr, "weight_decay": 0.0},
    ]


def save_model(model, tokenizer, directory, config):
    directory = Path(directory)
    model.encoder.save_pretrained(directory / "encoder")
    tokenizer.save_pretrained(directory / "encoder")
    torch.save({"classifier": model.classifier.state_dict(), "crf": model.crf.state_dict()}, directory / "head.pt")
    save_json(config, directory / "config.json")


def load_model(directory, device="cpu"):
    directory = Path(directory)
    config = load_json(directory / "config.json")
    model = TransformerCRF(AutoModel.from_pretrained(directory / "encoder"), len(config["label2id"]))
    head = torch.load(directory / "head.pt", map_location=device)
    model.classifier.load_state_dict(head["classifier"])
    model.crf.load_state_dict(head["crf"])
    return model.to(device), load_tokenizer(str(directory / "encoder")), config


def subset(sentences, limit):
    return sentences[:limit] if limit else sentences


def train(args):
    set_seed(args.seed)
    device = get_device(args.device)
    use_fp16 = device.type == "cuda" and not args.no_fp16
    splits, label2id, id2label = load_splits(args.split_dir)
    tokenizer = load_tokenizer(args.model_name)
    features = {
        name: build_features(subset(splits[name], limit), tokenizer, label2id, args.max_length)
        for name, limit in [("train", args.max_train_sentences), ("val", args.max_eval_sentences), ("test", args.max_eval_sentences)]
    }
    gold = {name: [s["tags"] for s in subset(splits[name], args.max_eval_sentences)] for name in ["val", "test"]}

    model = TransformerCRF(AutoModel.from_pretrained(args.model_name), len(label2id), args.dropout).to(device)
    loader = DataLoader(
        features["train"],
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
        generator=torch.Generator().manual_seed(args.seed),
    )
    total_steps = len(loader) * args.epochs
    optimizer = torch.optim.AdamW(parameter_groups(model, args.lr, args.crf_lr, args.weight_decay))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    num_parameters = sum(p.numel() for p in model.parameters())
    print(f"model {args.model_name} + crf, parameters {num_parameters:,}, train sentences {len(features['train'])}, device {device}")

    output_dir = Path(args.output_dir)
    model_config = {"model_name": args.model_name, "label2id": label2id, "max_length": args.max_length}
    history, best_f1, best_epoch, best_val = [], -1.0, 0, None
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(loader, 1):
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
                loss = model(**batch)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()
            if step % args.log_every == 0:
                print(f"epoch {epoch} step {step}/{len(loader)} loss {total_loss / step:.4f}")

        val_pred = predict(model, features["val"], id2label, args.batch_size * 2, device, tokenizer.pad_token_id)
        val_scores = evaluate_tags(gold["val"], val_pred)
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / len(loader),
            "val_f1": val_scores["f1"],
            "val_macro_f1": val_scores["macro_f1"],
            "val_invalid_transitions": val_scores["invalid"]["invalid_transitions"],
            "seconds": round(time.time() - start, 1),
        })
        print(f"epoch {epoch}  loss {history[-1]['train_loss']:.4f}  val F1 {val_scores['f1']:.4f}  "
              f"macro {val_scores['macro_f1']:.4f}  invalid {history[-1]['val_invalid_transitions']}  {history[-1]['seconds']}s")
        if val_scores["f1"] > best_f1:
            best_f1, best_epoch, best_val = val_scores["f1"], epoch, val_scores
            save_model(model, tokenizer, output_dir / "best", model_config)
    train_seconds = round(time.time() - start, 1)

    model, _, _ = load_model(output_dir / "best", device)
    test_pred = predict(model, features["test"], id2label, args.batch_size * 2, device, tokenizer.pad_token_id)
    test_scores = evaluate_tags(gold["test"], test_pred)
    constrained_pred = predict(
        model, features["test"], id2label, args.batch_size * 2, device, tokenizer.pad_token_id, bio_constraints(id2label)
    )
    constrained_scores = evaluate_tags(gold["test"], constrained_pred)
    print(f"test set, best epoch {best_epoch}")
    print_scores(test_scores)
    print(f"with BIO-constrained viterbi: F1 {constrained_scores['f1']:.4f}, invalid {constrained_scores['invalid']}")

    save_json(test_pred, output_dir / "test_predictions.json")
    labels = [id2label[i] for i in range(len(id2label))]
    results = {
        "model": f"{args.model_name}-crf",
        "config": vars(args),
        "device": str(device),
        "parameters": num_parameters,
        "train_seconds": train_seconds,
        "best_epoch": best_epoch,
        "history": history,
        "val": best_val,
        "test": test_scores,
        "test_constrained": constrained_scores,
        "crf": {
            "labels": labels,
            "transitions": model.crf.transitions.tolist(),
            "start_transitions": model.crf.start_transitions.tolist(),
            "end_transitions": model.crf.end_transitions.tolist(),
        },
    }
    save_json(results, Path(args.results_dir) / f"{args.run_name}.json")
    print(f"saved model to {output_dir / 'best'} and results to {Path(args.results_dir) / (args.run_name + '.json')}")
    if args.hub_model_id:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.hub_model_id, exist_ok=True)
        api.upload_folder(repo_id=args.hub_model_id, folder_path=str(output_dir / "best"),
                          commit_message=f"{args.run_name}: test F1 {test_scores['f1']:.4f}")
        print(f"pushed to https://huggingface.co/{args.hub_model_id}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a Transformer encoder with a CRF layer on top.")
    parser.add_argument("--model-name", default="distilbert-base-cased")
    parser.add_argument("--split-dir", default="data/splits")
    parser.add_argument("--output-dir", default="models/distilbert_crf")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--run-name", default="distilbert_crf")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--crf-lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--hub-model-id", default="")
    parser.add_argument("--max-train-sentences", type=int, default=0)
    parser.add_argument("--max-eval-sentences", type=int, default=0)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
