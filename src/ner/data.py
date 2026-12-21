import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd


def load_entity_corpus(csv_path):
    df = pd.read_csv(csv_path, encoding="cp1252", keep_default_na=False)
    sentence_col = df["Sentence #"].where(df["Sentence #"] != "").ffill()
    sentences = []
    for sentence_id, group in df.groupby(sentence_col, sort=False):
        sentences.append({
            "id": int(sentence_id.split(":")[1]),
            "tokens": group["Word"].tolist(),
            "tags": group["Tag"].tolist(),
        })
    return sentences


LOADERS = {"entity_corpus": load_entity_corpus}


def deduplicate(sentences):
    seen = set()
    unique = []
    for sentence in sentences:
        key = tuple(sentence["tokens"])
        if key not in seen:
            seen.add(key)
            unique.append(sentence)
    return unique


def build_label_maps(sentences):
    labels = sorted({tag for sentence in sentences for tag in sentence["tags"]} - {"O"})
    labels = ["O"] + labels
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}
    return label2id, id2label


def split_sentences(sentences, train_frac=0.8, val_frac=0.1, seed=42):
    indices = list(range(len(sentences)))
    random.Random(seed).shuffle(indices)
    n_train = int(len(indices) * train_frac)
    n_val = int(len(indices) * val_frac)
    return {
        "train": [sentences[i] for i in indices[:n_train]],
        "val": [sentences[i] for i in indices[n_train:n_train + n_val]],
        "test": [sentences[i] for i in indices[n_train + n_val:]],
    }


def save_splits(splits, label2id, out_dir, config):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, sentences in splits.items():
        with open(out_dir / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(sentences, f, ensure_ascii=False)
    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(label2id, f, indent=2)
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def load_splits(split_dir):
    split_dir = Path(split_dir)
    splits = {}
    for name in ["train", "val", "test"]:
        with open(split_dir / f"{name}.json", encoding="utf-8") as f:
            splits[name] = json.load(f)
    with open(split_dir / "labels.json", encoding="utf-8") as f:
        label2id = json.load(f)
    id2label = {i: label for label, i in label2id.items()}
    return splits, label2id, id2label


def split_fingerprint(sentences):
    return hashlib.md5(",".join(str(s["id"]) for s in sentences).encode()).hexdigest()[:12]


def entity_counts(sentences):
    return Counter(tag[2:] for sentence in sentences for tag in sentence["tags"] if tag.startswith("B-"))


def extract_entities(tokens, tags):
    entities = []
    for token, tag in zip(tokens, tags):
        if tag.startswith("B-"):
            entities.append([tag[2:], [token]])
        elif tag.startswith("I-") and entities and entities[-1][0] == tag[2:]:
            entities[-1][1].append(token)
    return [(entity_type, " ".join(words)) for entity_type, words in entities]


def tag_counts(sentences):
    return Counter(tag for sentence in sentences for tag in sentence["tags"])


def sentence_lengths(sentences):
    return [len(sentence["tokens"]) for sentence in sentences]


def summary(sentences):
    lengths = sentence_lengths(sentences)
    return {
        "sentences": len(sentences),
        "tokens": sum(lengths),
        "mean_length": round(sum(lengths) / len(lengths), 2),
        "max_length": max(lengths),
        "entities": dict(sorted(entity_counts(sentences).items())),
    }


def main():
    parser = argparse.ArgumentParser(description="Load the NER dataset, split it by sentence and save the splits.")
    parser.add_argument("--dataset", default="entity_corpus", choices=sorted(LOADERS))
    parser.add_argument("--csv", default="data/ner_dataset.csv")
    parser.add_argument("--out-dir", default="data/splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--no-dedup", action="store_true")
    args = parser.parse_args()

    sentences = LOADERS[args.dataset](args.csv)
    print(f"loaded {len(sentences)} sentences")
    if not args.no_dedup:
        sentences = deduplicate(sentences)
        print(f"after deduplication: {len(sentences)} sentences")

    label2id, _ = build_label_maps(sentences)
    splits = split_sentences(sentences, args.train_frac, args.val_frac, args.seed)
    save_splits(splits, label2id, args.out_dir, vars(args))

    print(f"{len(label2id)} labels: {list(label2id)}")
    for name, part in splits.items():
        print(name, split_fingerprint(part), json.dumps(summary(part)))
    print(f"saved to {args.out_dir}")


if __name__ == "__main__":
    main()
