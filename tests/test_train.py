import numpy as np
import pytest

from src.ner.align import IGNORE_INDEX
from src.ner.train import TokenDataset, make_compute_metrics

ID2LABEL = {0: "O", 1: "B-per", 2: "I-per"}


def one_hot_logits(ids, num_labels=3):
    logits = np.zeros((len(ids), num_labels))
    logits[np.arange(len(ids)), ids] = 1.0
    return logits


def test_compute_metrics_ignores_subtokens_and_special_tokens():
    labels = np.array([[IGNORE_INDEX, 1, 2, IGNORE_INDEX, 0, IGNORE_INDEX]])
    predictions = np.array([one_hot_logits([0, 1, 2, 0, 0, 2])])
    scores = make_compute_metrics(ID2LABEL)((predictions, labels))
    assert scores["f1"] == pytest.approx(1.0)
    assert scores["invalid_transitions"] == 0


def test_compute_metrics_detects_wrong_boundary():
    labels = np.array([[IGNORE_INDEX, 1, 2, 0, IGNORE_INDEX]])
    predictions = np.array([one_hot_logits([0, 1, 0, 0, 0])])
    assert make_compute_metrics(ID2LABEL)((predictions, labels))["f1"] == 0.0


def test_token_dataset_returns_model_inputs():
    encodings = {"input_ids": [[101, 5, 102]], "attention_mask": [[1, 1, 1]], "labels": [[IGNORE_INDEX, 1, IGNORE_INDEX]], "extra": [[0]]}
    dataset = TokenDataset(encodings)
    assert len(dataset) == 1
    assert dataset[0] == {"input_ids": [101, 5, 102], "attention_mask": [1, 1, 1], "labels": [IGNORE_INDEX, 1, IGNORE_INDEX]}


def test_collator_pads_labels_with_ignore_index():
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("distilbert-base-cased")
    except OSError:
        pytest.skip("tokenizer not available offline")
    collator = transformers.DataCollatorForTokenClassification(tokenizer)
    batch = collator([
        {"input_ids": [101, 5, 102], "attention_mask": [1, 1, 1], "labels": [IGNORE_INDEX, 1, IGNORE_INDEX]},
        {"input_ids": [101, 102], "attention_mask": [1, 1], "labels": [IGNORE_INDEX, IGNORE_INDEX]},
    ])
    assert batch["input_ids"].shape == (2, 3)
    assert batch["labels"][1].tolist() == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]
    assert batch["attention_mask"][1].tolist() == [1, 1, 0]
