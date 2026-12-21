import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from src.ner.align import load_tokenizer, tokenize_and_align, word_predictions
from src.ner.data import load_splits
from src.ner.metrics import align_predictions, evaluate_tags, print_scores
from src.ner.utils import save_json, set_seed


class TokenDataset(torch.utils.data.Dataset):
    def __init__(self, encodings):
        self.encodings = encodings

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, i):
        return {key: self.encodings[key][i] for key in ["input_ids", "attention_mask", "labels"]}


def make_compute_metrics(id2label):
    def compute_metrics(eval_pred):
        logits, label_ids = eval_pred
        true_tags, pred_tags = align_predictions(np.argmax(logits, axis=-1), label_ids, id2label)
        scores = evaluate_tags(true_tags, pred_tags)
        return {
            "precision": scores["precision"],
            "recall": scores["recall"],
            "f1": scores["f1"],
            "macro_f1": scores["macro_f1"],
            "strict_f1": scores["strict_f1"],
            "invalid_transitions": scores["invalid"]["invalid_transitions"],
        }
    return compute_metrics


def predict_words(trainer, sentences, encodings, id2label):
    logits = trainer.predict(TokenDataset(encodings)).predictions
    predictions = []
    for i, sentence in enumerate(sentences):
        subtoken_ids = np.argmax(logits[i], axis=-1).tolist()
        word_ids = encodings.word_ids(i)
        ids = word_predictions(word_ids, subtoken_ids, len(sentence["tokens"]), fallback=0)
        predictions.append([id2label[j] for j in ids])
    return predictions


def subset(sentences, limit):
    return sentences[:limit] if limit else sentences


def train(args):
    set_seed(args.seed)
    splits, label2id, id2label = load_splits(args.split_dir)
    train_sentences = subset(splits["train"], args.max_train_sentences)
    val_sentences = subset(splits["val"], args.max_eval_sentences)
    test_sentences = subset(splits["test"], args.max_eval_sentences)

    tokenizer = load_tokenizer(args.model_name)
    encode = lambda sentences: tokenize_and_align(sentences, tokenizer, label2id, args.max_length)
    train_encodings, val_encodings, test_encodings = encode(train_sentences), encode(val_sentences), encode(test_sentences)

    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name, num_labels=len(label2id), id2label=id2label, label2id=label2id
    )
    output_dir = Path(args.output_dir)
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_strategy="epoch",
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        fp16=torch.cuda.is_available() and not args.no_fp16,
        push_to_hub=bool(args.hub_model_id),
        hub_model_id=args.hub_model_id or None,
        hub_strategy="end",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=TokenDataset(train_encodings),
        eval_dataset=TokenDataset(val_encodings),
        data_collator=DataCollatorForTokenClassification(tokenizer),
        processing_class=tokenizer,
        compute_metrics=make_compute_metrics(id2label),
    )
    num_parameters = sum(p.numel() for p in model.parameters())
    print(f"model {args.model_name}, parameters {num_parameters:,}, train sentences {len(train_sentences)}, device {training_args.device}")

    start = time.time()
    trainer.train()
    train_seconds = round(time.time() - start, 1)

    val_scores = evaluate_tags([s["tags"] for s in val_sentences], predict_words(trainer, val_sentences, val_encodings, id2label))
    test_pred = predict_words(trainer, test_sentences, test_encodings, id2label)
    test_scores = evaluate_tags([s["tags"] for s in test_sentences], test_pred)
    print("test set")
    print_scores(test_scores)

    best_dir = output_dir / "best"
    trainer.save_model(str(best_dir))
    save_json(test_pred, output_dir / "test_predictions.json")
    results = {
        "model": f"{args.model_name}-softmax",
        "config": vars(args),
        "device": str(training_args.device),
        "parameters": num_parameters,
        "train_seconds": train_seconds,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "history": [entry for entry in trainer.state.log_history if "eval_f1" in entry or "loss" in entry],
        "val": val_scores,
        "test": test_scores,
    }
    save_json(results, Path(args.results_dir) / f"{args.run_name}.json")
    print(f"saved model to {best_dir} and results to {Path(args.results_dir) / (args.run_name + '.json')}")
    if args.hub_model_id:
        trainer.push_to_hub(commit_message=f"{args.run_name}: test F1 {test_scores['f1']:.4f}")
        print(f"pushed to https://huggingface.co/{args.hub_model_id}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a Transformer token classifier with a softmax head.")
    parser.add_argument("--model-name", default="distilbert-base-cased")
    parser.add_argument("--split-dir", default="data/splits")
    parser.add_argument("--output-dir", default="models/distilbert_softmax")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--run-name", default="distilbert_softmax")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--hub-model-id", default="")
    parser.add_argument("--max-train-sentences", type=int, default=0)
    parser.add_argument("--max-eval-sentences", type=int, default=0)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
