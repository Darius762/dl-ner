import pytest
import torch

from src.ner.align import IGNORE_INDEX
from src.ner.baseline import PAD, UNK, BiLSTMTagger, build_vocab, collate, encode, predict
from src.ner.utils import set_seed

LABEL2ID = {"O": 0, "B-per": 1, "I-per": 2}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}
SENTENCES = [
    {"id": 1, "tokens": ["John", "Smith", "runs"], "tags": ["B-per", "I-per", "O"]},
    {"id": 2, "tokens": ["John", "walks"], "tags": ["B-per", "O"]},
]


def test_build_vocab_keeps_frequent_words_after_specials():
    vocab = build_vocab(SENTENCES, min_freq=2)
    assert vocab == {PAD: 0, UNK: 1, "John": 2}
    assert len(build_vocab(SENTENCES, min_freq=1)) == 2 + 4


def test_encode_maps_unknown_words_to_unk():
    vocab = build_vocab(SENTENCES, min_freq=2)
    ids, labels = encode(SENTENCES[0], vocab, LABEL2ID)
    assert ids == [2, vocab[UNK], vocab[UNK]]
    assert labels == [1, 2, 0]


def test_collate_pads_inputs_and_ignores_padded_labels():
    input_ids, labels, lengths = collate([([5, 6, 7], [1, 2, 0]), ([5], [1])])
    assert input_ids.tolist() == [[5, 6, 7], [5, 0, 0]]
    assert labels.tolist() == [[1, 2, 0], [1, IGNORE_INDEX, IGNORE_INDEX]]
    assert lengths.tolist() == [3, 1]


def test_model_output_shape():
    model = BiLSTMTagger(vocab_size=10, num_labels=3, embedding_dim=8, hidden_dim=6)
    logits = model(torch.tensor([[2, 3, 4], [2, 0, 0]]), torch.tensor([3, 1]))
    assert logits.shape == (2, 3, 3)


def test_padding_does_not_change_outputs():
    set_seed(0)
    model = BiLSTMTagger(vocab_size=10, num_labels=3, embedding_dim=8, hidden_dim=6).eval()
    alone = model(torch.tensor([[2, 3]]), torch.tensor([2]))
    padded = model(torch.tensor([[2, 3, 0, 0], [4, 5, 6, 7]]), torch.tensor([2, 4]))
    assert torch.allclose(alone[0], padded[0, :2], atol=1e-6)


def test_predict_returns_one_tag_per_word():
    vocab = build_vocab(SENTENCES, min_freq=1)
    model = BiLSTMTagger(len(vocab), len(LABEL2ID), embedding_dim=8, hidden_dim=6)
    predictions = predict(model, SENTENCES, vocab, LABEL2ID, ID2LABEL, batch_size=2, device=torch.device("cpu"))
    assert [len(p) for p in predictions] == [3, 2]
    assert all(tag in LABEL2ID for p in predictions for tag in p)


def test_set_seed_makes_initialization_reproducible():
    set_seed(42)
    first = BiLSTMTagger(10, 3, 8, 6).classifier.weight.clone()
    set_seed(42)
    second = BiLSTMTagger(10, 3, 8, 6).classifier.weight.clone()
    assert torch.equal(first, second)


def test_crf_loss_is_positive_and_ignores_padding():
    set_seed(0)
    model = BiLSTMTagger(vocab_size=10, num_labels=3, embedding_dim=8, hidden_dim=6, use_crf=True).eval()
    input_ids, labels, lengths = collate([([2, 3, 4], [1, 2, 0]), ([5], [1])])
    loss = model.loss(input_ids, lengths, labels)
    assert loss.item() > 0
    single_ids, single_labels, single_lengths = collate([([5], [1])])
    both = model.crf(model(input_ids, lengths), labels.masked_fill(labels == IGNORE_INDEX, 0), labels != IGNORE_INDEX)
    alone = model.crf(model(single_ids, single_lengths), single_labels, single_labels != IGNORE_INDEX)
    first = model.crf(model(input_ids[:1], lengths[:1]), labels[:1], labels[:1] != IGNORE_INDEX)
    assert both.item() == pytest.approx((first.item() + alone.item()) / 2, abs=1e-5)


def test_crf_decode_matches_crf_viterbi_and_lengths():
    set_seed(1)
    model = BiLSTMTagger(vocab_size=10, num_labels=3, embedding_dim=8, hidden_dim=6, use_crf=True).eval()
    input_ids, _, lengths = collate([([2, 3, 4], [0, 0, 0]), ([5, 6], [0, 0])])
    paths = model.decode(input_ids, lengths)
    assert [len(p) for p in paths] == [3, 2]
    mask = torch.tensor([[True, True, True], [True, True, False]])
    assert paths == model.crf.decode(model(input_ids, lengths), mask)


def test_softmax_and_crf_predict_one_tag_per_word():
    vocab = build_vocab(SENTENCES, min_freq=1)
    for use_crf in [False, True]:
        model = BiLSTMTagger(len(vocab), len(LABEL2ID), embedding_dim=8, hidden_dim=6, use_crf=use_crf)
        predictions = predict(model, SENTENCES, vocab, LABEL2ID, ID2LABEL, batch_size=2, device=torch.device("cpu"))
        assert [len(p) for p in predictions] == [3, 2]
