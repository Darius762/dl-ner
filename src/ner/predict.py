import argparse
import re
from pathlib import Path

import torch

from src.ner.align import word_predictions
from src.ner.metrics import count_invalid_transitions
from src.ner.utils import load_json

TOKEN_PATTERN = re.compile(
    r"(?:[A-Za-z]\.){2,}"
    r"|(?:Mr|Mrs|Ms|Dr|Gen|Sen|Rep|Gov|Lt|Col|Capt|Sgt|St|Jr|Sr|Prof)\."
    r"|\d+(?:[.,:]\d+)*"
    r"|'s\b"
    r"|\w+(?:-\w+)*(?='s\b)"
    r"|\w+(?:[-']\w+)*"
    r"|\S"
)
MODELS = {
    "DistilBERT + CRF": {"kind": "crf", "source": "dariurs/dl-ner-distilbert-crf"},
    "DistilBERT + softmax": {"kind": "softmax", "source": "dariurs/dl-ner-distilbert-softmax"},
    "BERT-base + CRF": {"kind": "crf", "source": "dariurs/dl-ner-bert-crf"},
    "BERT-base + softmax": {"kind": "softmax", "source": "dariurs/dl-ner-bert-softmax"},
    "BiLSTM + CRF": {"kind": "bilstm", "source": "models/bilstm_crf", "results": "results/bilstm_crf.json"},
    "BiLSTM + softmax": {"kind": "bilstm", "source": "models/bilstm_softmax", "results": "results/bilstm_softmax.json"},
}


def tokenize(text):
    return TOKEN_PATTERN.findall(text)


def segments(tokens, tags):
    result, current = [], None
    for token, tag in zip(tokens, tags):
        entity_type = None if tag == "O" else tag[2:]
        continues = current is not None and tag.startswith("I-") and entity_type == current["type"]
        if continues:
            current["text"] += " " + token
            continue
        current = {"text": token, "type": entity_type, "invalid": tag.startswith("I-")}
        result.append(current)
        if entity_type is None:
            current = None
    return result


def available_models():
    return [name for name, spec in MODELS.items() if spec["kind"] != "bilstm" or Path(spec["source"], "model.pt").exists()]


def load_softmax(source, device):
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForTokenClassification.from_pretrained(source).to(device).eval()
    id2label = {int(i): label for i, label in model.config.id2label.items()}
    outside = {label: i for i, label in id2label.items()}["O"]

    @torch.no_grad()
    def tag(tokens):
        encoding = tokenizer(tokens, is_split_into_words=True, truncation=True, max_length=128, return_tensors="pt")
        predictions = model(**encoding.to(device)).logits.argmax(dim=-1)[0].tolist()
        ids = word_predictions(encoding.word_ids(0), predictions, len(tokens), fallback=outside)
        return [id2label[i] for i in ids]

    return tag


def load_crf(source, device):
    from src.ner.model_crf import build_features, load_model, predict

    directory = Path(source)
    if not directory.exists():
        from huggingface_hub import snapshot_download

        directory = Path(snapshot_download(source))
    model, tokenizer, config = load_model(directory, device)
    label2id = config["label2id"]
    id2label = {i: label for label, i in label2id.items()}

    def tag(tokens):
        features = build_features([{"tokens": tokens, "tags": ["O"] * len(tokens)}], tokenizer, label2id, config.get("max_length", 128))
        return predict(model, features, id2label, 1, device, tokenizer.pad_token_id)[0]

    return tag


def load_bilstm(source, results_path, device):
    from src.ner.baseline import BiLSTMTagger, predict

    config = load_json(results_path)["config"]
    vocab = load_json(Path(source, "vocab.json"))
    label2id = load_json(Path(source, "labels.json"))
    id2label = {i: label for label, i in label2id.items()}
    model = BiLSTMTagger(len(vocab), len(label2id), config["embedding_dim"], config["hidden_dim"], config["dropout"], config["crf"])
    model.load_state_dict(torch.load(Path(source, "model.pt"), map_location=device))
    model.to(device)

    def tag(tokens):
        return predict(model, [{"tokens": tokens, "tags": ["O"] * len(tokens)}], vocab, label2id, id2label, 1, device)[0]

    return tag


def load_tagger(name, device="cpu"):
    spec = MODELS[name]
    if spec["kind"] == "softmax":
        return load_softmax(spec["source"], device)
    if spec["kind"] == "crf":
        return load_crf(spec["source"], device)
    return load_bilstm(spec["source"], spec["results"], device)


def main():
    parser = argparse.ArgumentParser(description="Tag one sentence with a trained model.")
    parser.add_argument("text")
    parser.add_argument("--model", choices=list(MODELS), default="DistilBERT + CRF")
    args = parser.parse_args()
    tokens = tokenize(args.text)
    tags = load_tagger(args.model)(tokens)
    for token, tag in zip(tokens, tags):
        print(f"{token:<15} {tag}")
    print("entities:", [(s["text"], s["type"]) for s in segments(tokens, tags) if s["type"]])
    print("invalid transitions:", count_invalid_transitions(tags))


if __name__ == "__main__":
    main()
