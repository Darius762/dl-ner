import argparse
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader

from src.ner.align import IGNORE_INDEX
from src.ner.crf import CRF, bio_constraints
from src.ner.data import load_splits
from src.ner.metrics import evaluate_tags, print_scores
from src.ner.utils import get_device, save_json, set_seed

PAD, UNK = "<pad>", "<unk>"


def build_vocab(sentences, min_freq=2):
    counts = Counter(token for sentence in sentences for token in sentence["tokens"])
    words = sorted(word for word, count in counts.items() if count >= min_freq)
    return {word: i for i, word in enumerate([PAD, UNK] + words)}


def encode(sentence, vocab, label2id):
    ids = [vocab.get(token, vocab[UNK]) for token in sentence["tokens"]]
    labels = [label2id[tag] for tag in sentence["tags"]]
    return ids, labels


def collate(batch):
    lengths = torch.tensor([len(ids) for ids, _ in batch])
    input_ids = torch.full((len(batch), int(lengths.max())), 0, dtype=torch.long)
    labels = torch.full((len(batch), int(lengths.max())), IGNORE_INDEX, dtype=torch.long)
    for i, (ids, tags) in enumerate(batch):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        labels[i, :len(tags)] = torch.tensor(tags)
    return input_ids, labels, lengths


class BiLSTMTagger(nn.Module):
    def __init__(self, vocab_size, num_labels, embedding_dim=100, hidden_dim=128, dropout=0.5, use_crf=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden_dim, num_labels)
        self.crf = CRF(num_labels) if use_crf else None

    def forward(self, input_ids, lengths):
        embedded = self.dropout(self.embedding(input_ids))
        # packing keeps the backward lstm from reading the padding first
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        output, _ = self.lstm(packed)
        output, _ = pad_packed_sequence(output, batch_first=True, total_length=input_ids.size(1))
        return self.classifier(self.dropout(output))

    def loss(self, input_ids, lengths, labels):
        emissions = self(input_ids, lengths)
        if self.crf is None:
            return nn.functional.cross_entropy(
                emissions.reshape(-1, emissions.size(-1)), labels.reshape(-1), ignore_index=IGNORE_INDEX
            )
        mask = labels != IGNORE_INDEX
        return self.crf(emissions, labels.masked_fill(~mask, 0), mask)

    @torch.no_grad()
    def decode(self, input_ids, lengths, allowed=None):
        emissions = self(input_ids, lengths)
        if self.crf is None:
            return [row[:n] for row, n in zip(emissions.argmax(dim=-1).tolist(), lengths.tolist())]
        mask = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0) < lengths.to(input_ids.device).unsqueeze(1)
        return self.crf.decode(emissions, mask, allowed)


@torch.no_grad()
def predict(model, sentences, vocab, label2id, id2label, batch_size, device, allowed=None):
    model.eval()
    if allowed is not None:
        allowed = {key: value.to(device) for key, value in allowed.items()}
    encoded = [encode(sentence, vocab, label2id) for sentence in sentences]
    loader = DataLoader(encoded, batch_size=batch_size, collate_fn=collate)
    predictions = []
    for input_ids, _, lengths in loader:
        for path in model.decode(input_ids.to(device), lengths, allowed):
            predictions.append([id2label[i] for i in path])
    return predictions


def subset(sentences, limit):
    return sentences[:limit] if limit else sentences


def train(args):
    set_seed(args.seed)
    device = get_device(args.device)
    splits, label2id, id2label = load_splits(args.split_dir)
    train_sentences = subset(splits["train"], args.max_train_sentences)
    val_sentences = subset(splits["val"], args.max_eval_sentences)
    test_sentences = subset(splits["test"], args.max_eval_sentences)

    vocab = build_vocab(train_sentences, args.min_freq)
    model = BiLSTMTagger(len(vocab), len(label2id), args.embedding_dim, args.hidden_dim, args.dropout, args.crf).to(device)
    groups = [{"params": [p for name, p in model.named_parameters() if not name.startswith("crf.")], "lr": args.lr}]
    if args.crf:
        groups.append({"params": list(model.crf.parameters()), "lr": args.crf_lr})
    optimizer = torch.optim.Adam(groups)
    loader = DataLoader(
        [encode(sentence, vocab, label2id) for sentence in train_sentences],
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(args.seed),
    )
    num_parameters = sum(p.numel() for p in model.parameters())
    model_name = "bilstm-crf" if args.crf else "bilstm-softmax"
    print(f"{model_name}, device {device}, vocab {len(vocab)}, parameters {num_parameters:,}, train sentences {len(train_sentences)}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history, best_f1, best_epoch, best_val = [], -1.0, 0, None
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for input_ids, labels, lengths in loader:
            optimizer.zero_grad()
            loss = model.loss(input_ids.to(device), lengths, labels.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            total_loss += loss.item()

        val_pred = predict(model, val_sentences, vocab, label2id, id2label, args.batch_size, device)
        val_scores = evaluate_tags([s["tags"] for s in val_sentences], val_pred)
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
            torch.save(model.state_dict(), output_dir / "model.pt")
        elif epoch - best_epoch >= args.patience:
            print(f"early stopping: no improvement for {args.patience} epochs")
            break
    train_seconds = round(time.time() - start, 1)

    model.load_state_dict(torch.load(output_dir / "model.pt", map_location=device))
    test_pred = predict(model, test_sentences, vocab, label2id, id2label, args.batch_size, device)
    test_scores = evaluate_tags([s["tags"] for s in test_sentences], test_pred)
    print(f"test set, best epoch {best_epoch}")
    print_scores(test_scores)

    save_json(vocab, output_dir / "vocab.json")
    save_json(label2id, output_dir / "labels.json")
    save_json(test_pred, output_dir / "test_predictions.json")
    results = {
        "model": model_name,
        "config": vars(args),
        "device": str(device),
        "vocab_size": len(vocab),
        "parameters": num_parameters,
        "train_seconds": train_seconds,
        "best_epoch": best_epoch,
        "history": history,
        "val": best_val,
        "test": test_scores,
    }
    if args.crf:
        constrained_pred = predict(model, test_sentences, vocab, label2id, id2label, args.batch_size, device, bio_constraints(id2label))
        results["test_constrained"] = evaluate_tags([s["tags"] for s in test_sentences], constrained_pred)
        print(f"with BIO-constrained viterbi: F1 {results['test_constrained']['f1']:.4f}, invalid {results['test_constrained']['invalid']}")
        results["crf"] = {
            "labels": [id2label[i] for i in range(len(id2label))],
            "transitions": model.crf.transitions.tolist(),
            "start_transitions": model.crf.start_transitions.tolist(),
            "end_transitions": model.crf.end_transitions.tolist(),
        }
    save_json(results, Path(args.results_dir) / f"{args.run_name}.json")
    print(f"saved model to {output_dir} and results to {Path(args.results_dir) / (args.run_name + '.json')}")


def main():
    parser = argparse.ArgumentParser(description="Train the BiLSTM baseline (word-level, embeddings from scratch) with a softmax or CRF output.")
    parser.add_argument("--crf", action="store_true")
    parser.add_argument("--split-dir", default="data/splits")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--embedding-dim", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--crf-lr", type=float, default=1e-2)
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-train-sentences", type=int, default=0)
    parser.add_argument("--max-eval-sentences", type=int, default=0)
    args = parser.parse_args()
    default_name = "bilstm_crf" if args.crf else "bilstm_softmax"
    args.run_name = args.run_name or default_name
    args.output_dir = args.output_dir or f"models/{default_name}"
    train(args)


if __name__ == "__main__":
    main()
