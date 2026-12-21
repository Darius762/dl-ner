import pytest
import torch
from transformers import AutoModel, DistilBertConfig

from src.ner.align import IGNORE_INDEX
from src.ner.model_crf import TransformerCRF, collate, compact, load_model, predict, save_model

ID2LABEL = {0: "O", 1: "B-per", 2: "I-per"}


def tiny_model():
    torch.manual_seed(0)
    config = DistilBertConfig(vocab_size=60, dim=16, n_layers=1, n_heads=2, hidden_dim=32, max_position_embeddings=32)
    return TransformerCRF(AutoModel.from_config(config), num_labels=3)


def test_compact_keeps_only_first_subtokens_in_order():
    values = torch.tensor([[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25]])
    word_starts = torch.tensor([[False, True, False, True, True, False], [False, False, True, False, False, False]])
    compacted, mask = compact(values, word_starts)
    assert compacted.tolist() == [[11, 13, 14], [22, 0, 0]]
    assert mask.tolist() == [[True, True, True], [True, False, False]]


def test_compact_works_on_emission_vectors():
    emissions = torch.arange(12, dtype=torch.float).reshape(1, 4, 3)
    word_starts = torch.tensor([[False, True, False, True]])
    compacted, _ = compact(emissions, word_starts)
    assert compacted[0].tolist() == [[3.0, 4.0, 5.0], [9.0, 10.0, 11.0]]


def test_collate_pads_every_field():
    features = [
        {"input_ids": [101, 7, 8, 102], "labels": [IGNORE_INDEX, 1, IGNORE_INDEX, IGNORE_INDEX], "word_starts": [False, True, False, False], "num_words": 1},
        {"input_ids": [101, 9, 102], "labels": [IGNORE_INDEX, 0, IGNORE_INDEX], "word_starts": [False, True, False], "num_words": 1},
    ]
    batch = collate(features, pad_id=0)
    assert batch["input_ids"][1].tolist() == [101, 9, 102, 0]
    assert batch["attention_mask"][1].tolist() == [1, 1, 1, 0]
    assert batch["labels"][1].tolist() == [IGNORE_INDEX, 0, IGNORE_INDEX, IGNORE_INDEX]
    assert batch["word_starts"][1].tolist() == [False, True, False, False]


def test_loss_is_positive_and_backpropagates_to_encoder():
    model = tiny_model()
    input_ids = torch.tensor([[1, 5, 6, 7, 2], [1, 8, 2, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    word_starts = torch.tensor([[False, True, False, True, False], [False, True, False, False, False]])
    labels = torch.tensor([[IGNORE_INDEX, 1, IGNORE_INDEX, 2, IGNORE_INDEX], [IGNORE_INDEX, 0, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]])
    loss = model(input_ids, attention_mask, word_starts, labels)
    loss.backward()
    assert loss.item() > 0
    assert model.encoder.embeddings.word_embeddings.weight.grad is not None
    assert model.crf.transitions.grad is not None


def test_predict_returns_one_tag_per_word_and_pads_truncated_words():
    model = tiny_model()
    features = [
        {"input_ids": [1, 5, 6, 7, 2], "labels": [], "word_starts": [False, True, False, True, False], "num_words": 2},
        {"input_ids": [1, 8, 2], "labels": [], "word_starts": [False, True, False], "num_words": 3},
    ]
    for feature in features:
        feature["labels"] = [IGNORE_INDEX] * len(feature["input_ids"])
    predictions = predict(model, features, ID2LABEL, batch_size=2, device=torch.device("cpu"), pad_id=0)
    assert [len(p) for p in predictions] == [2, 3]
    assert predictions[1][1:] == ["O", "O"]


def test_save_and_load_roundtrip(tmp_path):
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("distilbert-base-cased")
    except OSError:
        pytest.skip("tokenizer not available offline")
    model = tiny_model().eval()
    save_model(model, tokenizer, tmp_path, {"model_name": "tiny", "label2id": {"O": 0, "B-per": 1, "I-per": 2}, "max_length": 32})
    loaded, _, config = load_model(tmp_path)
    loaded.eval()
    input_ids = torch.tensor([[1, 5, 6, 2]])
    attention_mask = torch.ones_like(input_ids)
    assert torch.allclose(model.emissions(input_ids, attention_mask), loaded.emissions(input_ids, attention_mask), atol=1e-6)
    assert torch.equal(model.crf.transitions, loaded.crf.transitions)
    assert config["max_length"] == 32
