import argparse
from collections import Counter, defaultdict

from seqeval.metrics import classification_report
from seqeval.scheme import IOB2

from src.ner.align import IGNORE_INDEX
from src.ner.data import load_splits


def entity_scores(true_tags, pred_tags, strict=False):
    options = {"mode": "strict", "scheme": IOB2} if strict else {}
    report = classification_report(true_tags, pred_tags, output_dict=True, zero_division=0, **options)
    per_class = {
        name: {
            "precision": float(values["precision"]),
            "recall": float(values["recall"]),
            "f1": float(values["f1-score"]),
            "support": int(values["support"]),
        }
        for name, values in report.items()
        if not name.endswith("avg")
    }
    return {
        "precision": float(report["micro avg"]["precision"]),
        "recall": float(report["micro avg"]["recall"]),
        "f1": float(report["micro avg"]["f1-score"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class": per_class,
    }


def extract_spans(tags):
    spans = []
    entity_type, start = None, None
    for i, tag in enumerate(list(tags) + ["O"]):
        if tag.startswith("I-") and tag[2:] == entity_type:
            continue
        if entity_type is not None:
            spans.append((entity_type, start, i))
            entity_type = None
        if tag.startswith("B-"):
            entity_type, start = tag[2:], i
    return spans


def span_scores(true_tags, pred_tags):
    true_spans = {(n, *span) for n, tags in enumerate(true_tags) for span in extract_spans(tags)}
    pred_spans = {(n, *span) for n, tags in enumerate(pred_tags) for span in extract_spans(tags)}
    correct = len(true_spans & pred_spans)
    precision = correct / len(pred_spans) if pred_spans else 0.0
    recall = correct / len(true_spans) if true_spans else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def count_invalid_transitions(tags):
    invalid = 0
    previous = "O"
    for tag in tags:
        if tag.startswith("I-") and previous[2:] != tag[2:]:
            invalid += 1
        previous = tag
    return invalid


def invalid_sequence_stats(sequences):
    counts = [count_invalid_transitions(tags) for tags in sequences]
    return {
        "invalid_transitions": sum(counts),
        "sentences_with_invalid": sum(1 for c in counts if c),
        "sentences": len(sequences),
    }


def token_accuracy(true_tags, pred_tags):
    pairs = [(t, p) for true, pred in zip(true_tags, pred_tags) for t, p in zip(true, pred)]
    return sum(t == p for t, p in pairs) / len(pairs)


def align_predictions(pred_ids, label_ids, id2label):
    true_tags, pred_tags = [], []
    for predictions, labels in zip(pred_ids, label_ids):
        kept = [(int(p), int(l)) for p, l in zip(predictions, labels) if l != IGNORE_INDEX]
        true_tags.append([id2label[l] for _, l in kept])
        pred_tags.append([id2label[p] for p, _ in kept])
    return true_tags, pred_tags


def evaluate_tags(true_tags, pred_tags):
    scores = entity_scores(true_tags, pred_tags)
    strict = entity_scores(true_tags, pred_tags, strict=True)
    return {
        **scores,
        "strict_f1": strict["f1"],
        "token_accuracy": token_accuracy(true_tags, pred_tags),
        "invalid": invalid_sequence_stats(pred_tags),
    }


def print_scores(scores):
    print(f"micro  P {scores['precision']:.4f}  R {scores['recall']:.4f}  F1 {scores['f1']:.4f}")
    print(f"macro F1 {scores['macro_f1']:.4f}   strict F1 {scores['strict_f1']:.4f}   token accuracy {scores['token_accuracy']:.4f}")
    print(f"invalid transitions {scores['invalid']}")
    print(f"{'class':<6}{'P':>8}{'R':>8}{'F1':>8}{'support':>9}")
    for name, values in sorted(scores["per_class"].items(), key=lambda kv: -kv[1]["support"]):
        print(f"{name:<6}{values['precision']:>8.4f}{values['recall']:>8.4f}{values['f1']:>8.4f}{values['support']:>9}")


def most_frequent_tag_baseline(train, sentences):
    counts = defaultdict(Counter)
    for sentence in train:
        for token, tag in zip(sentence["tokens"], sentence["tags"]):
            counts[token][tag] += 1
    return [
        [counts[token].most_common(1)[0][0] if token in counts else "O" for token in sentence["tokens"]]
        for sentence in sentences
    ]


def main():
    parser = argparse.ArgumentParser(description="Sanity check of the metrics with a most-frequent-tag-per-word baseline.")
    parser.add_argument("--split-dir", default="data/splits")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    args = parser.parse_args()

    splits, _, _ = load_splits(args.split_dir)
    sentences = splits[args.split]
    true_tags = [s["tags"] for s in sentences]
    pred_tags = most_frequent_tag_baseline(splits["train"], sentences)

    print(f"most frequent tag per word, trained on train, evaluated on {args.split}")
    scores = evaluate_tags(true_tags, pred_tags)
    print_scores(scores)
    own = span_scores(true_tags, pred_tags)
    print(f"own span F1 {own['f1']:.4f} (should equal strict F1 {scores['strict_f1']:.4f})")
    print(f"gold labels: {invalid_sequence_stats(true_tags)}")


if __name__ == "__main__":
    main()
