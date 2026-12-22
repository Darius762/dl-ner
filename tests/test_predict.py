import torch
from transformers import DistilBertConfig, DistilBertModel

from src.ner.predict import load_crf, segments, tokenize


def test_tokenize_keeps_abbreviations_titles_and_numbers():
    assert tokenize("Mr. Smith left the U.S. with 1,000.5 dollars.") == [
        "Mr.", "Smith", "left", "the", "U.S.", "with", "1,000.5", "dollars", "."
    ]


def test_tokenize_splits_possessive_and_punctuation_like_the_dataset():
    assert tokenize("Iraq's leader, al-Maliki, didn't come!") == [
        "Iraq", "'s", "leader", ",", "al-Maliki", ",", "didn't", "come", "!"
    ]


def test_segments_group_entities_and_flag_invalid_starts():
    tokens = ["New", "York", "and", "Paris", "said"]
    result = segments(tokens, ["B-geo", "I-geo", "O", "I-geo", "O"])
    assert [(s["text"], s["type"], s["invalid"]) for s in result] == [
        ("New York", "geo", False), ("and", None, False), ("Paris", "geo", True), ("said", None, False)
    ]


def test_segments_split_adjacent_entities_of_different_types():
    result = segments(["Obama", "Monday"], ["B-per", "I-tim"])
    assert [(s["text"], s["type"]) for s in result] == [("Obama", "per"), ("Monday", "tim")]


def test_load_crf_from_a_saved_directory(tmp_path):
    from transformers import BertTokenizerFast

    from src.ner.model_crf import TransformerCRF, save_model

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "john", "lives", "in", "paris", "."]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt"))
    torch.manual_seed(0)
    encoder = DistilBertModel(DistilBertConfig(vocab_size=len(vocab), dim=16, n_layers=1, n_heads=2, hidden_dim=32))
    label2id = {"O": 0, "B-per": 1, "I-per": 2, "B-geo": 3, "I-geo": 4}
    save_model(TransformerCRF(encoder, len(label2id)), tokenizer, tmp_path / "model", {"label2id": label2id, "max_length": 32})
    tags = load_crf(str(tmp_path / "model"), "cpu")(["John", "lives", "in", "Paris", "."])
    assert len(tags) == 5 and all(tag in label2id for tag in tags)
