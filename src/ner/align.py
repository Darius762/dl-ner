import argparse
from collections import Counter

from transformers import AutoTokenizer

from src.ner.data import load_splits

IGNORE_INDEX = -100


def load_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if not tokenizer.is_fast:
        raise ValueError(f"{model_name} has no fast tokenizer, word_ids() is not available")
    return tokenizer


def align_labels(word_ids, word_label_ids, label_all_subtokens=False):
    labels = []
    previous = None
    for word_id in word_ids:
        if word_id is None:
            labels.append(IGNORE_INDEX)
        elif word_id != previous or label_all_subtokens:
            labels.append(word_label_ids[word_id])
        else:
            labels.append(IGNORE_INDEX)
        previous = word_id
    return labels


def tokenize_and_align(sentences, tokenizer, label2id, max_length=128, label_all_subtokens=False):
    encodings = tokenizer(
        [s["tokens"] for s in sentences],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
    )
    all_labels = []
    for i, sentence in enumerate(sentences):
        word_label_ids = [label2id[tag] for tag in sentence["tags"]]
        all_labels.append(align_labels(encodings.word_ids(i), word_label_ids, label_all_subtokens))
    encodings["labels"] = all_labels
    return encodings


def word_start_mask(word_ids):
    mask = []
    previous = None
    for word_id in word_ids:
        mask.append(word_id is not None and word_id != previous)
        previous = word_id
    return mask


def word_predictions(word_ids, subtoken_predictions, num_words, fallback):
    predictions = [fallback] * num_words
    previous = None
    for word_id, prediction in zip(word_ids, subtoken_predictions):
        if word_id is not None and word_id != previous:
            predictions[word_id] = prediction
        previous = word_id
    return predictions


def alignment_report(sentences, tokenizer, max_length):
    lengths = []
    truncated = 0
    words_without_subtokens = Counter()
    for sentence in sentences:
        encoding = tokenizer(sentence["tokens"], is_split_into_words=True)
        lengths.append(len(encoding["input_ids"]))
        if lengths[-1] > max_length:
            truncated += 1
        covered = {w for w in encoding.word_ids() if w is not None}
        for i, token in enumerate(sentence["tokens"]):
            if i not in covered:
                words_without_subtokens[token] += 1
    words = sum(len(s["tokens"]) for s in sentences)
    return {
        "sentences": len(sentences),
        "subtokens_per_word": round((sum(lengths) - 2 * len(lengths)) / words, 3),
        "max_subtokens": max(lengths),
        "truncated_sentences": truncated,
        "words_without_subtokens": dict(words_without_subtokens.most_common()),
    }


def show_example(sentence, tokenizer, label2id, id2label):
    encoding = tokenize_and_align([sentence], tokenizer, label2id)
    subtokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"][0])
    print(f"{'subtoken':<16}{'word_id':>8}  {'label':<8}")
    for subtoken, word_id, label in zip(subtokens, encoding.word_ids(0), encoding["labels"][0]):
        shown = "-100" if label == IGNORE_INDEX else id2label[label]
        print(f"{subtoken:<16}{str(word_id):>8}  {shown:<8}")


def main():
    parser = argparse.ArgumentParser(description="Check subword tokenization and label alignment on the saved splits.")
    parser.add_argument("--model-name", default="distilbert-base-cased")
    parser.add_argument("--split-dir", default="data/splits")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--example-index", type=int, default=0)
    args = parser.parse_args()

    splits, label2id, id2label = load_splits(args.split_dir)
    tokenizer = load_tokenizer(args.model_name)

    show_example(splits["train"][args.example_index], tokenizer, label2id, id2label)
    for name, sentences in splits.items():
        print(name, alignment_report(sentences, tokenizer, args.max_length))


if __name__ == "__main__":
    main()
