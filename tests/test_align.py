import pytest

from src.ner.align import IGNORE_INDEX, align_labels, tokenize_and_align, word_predictions, word_start_mask

LABEL2ID = {"O": 0, "B-geo": 1, "B-per": 2, "I-per": 3}


def test_align_labels_first_subtoken_only():
    word_ids = [None, 0, 1, 1, 1, 2, None]
    assert align_labels(word_ids, [2, 3, 0]) == [IGNORE_INDEX, 2, 3, IGNORE_INDEX, IGNORE_INDEX, 0, IGNORE_INDEX]


def test_align_labels_all_subtokens():
    word_ids = [None, 0, 1, 1, None]
    assert align_labels(word_ids, [2, 3], label_all_subtokens=True) == [IGNORE_INDEX, 2, 3, 3, IGNORE_INDEX]


def test_word_start_mask_matches_aligned_labels():
    word_ids = [None, 0, 1, 1, 1, 2, None]
    assert word_start_mask(word_ids) == [False, True, True, False, False, True, False]
    labels = align_labels(word_ids, [2, 3, 0])
    assert word_start_mask(word_ids) == [label != IGNORE_INDEX for label in labels]


def test_word_predictions_takes_first_subtoken():
    word_ids = [None, 0, 1, 1, 1, 2, None]
    subtoken_predictions = [9, 2, 3, 1, 1, 0, 9]
    assert word_predictions(word_ids, subtoken_predictions, num_words=3, fallback=0) == [2, 3, 0]


def test_word_predictions_fills_missing_words_with_fallback():
    word_ids = [None, 0, 1, None]
    assert word_predictions(word_ids, [9, 2, 3, 9], num_words=4, fallback=0) == [2, 3, 0, 0]


def test_align_then_invert_recovers_word_labels():
    word_ids = [None, 0, 0, 1, 2, 2, 2, None]
    word_labels = [2, 3, 1]
    aligned = align_labels(word_ids, word_labels)
    assert word_predictions(word_ids, aligned, num_words=3, fallback=0) == word_labels


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("distilbert-base-cased")
    except OSError:
        pytest.skip("tokenizer not available offline")


def test_real_tokenizer_keeps_one_label_per_word(tokenizer):
    sentence = {"tokens": ["Ahmadinejad", "visited", "London"], "tags": ["B-per", "O", "B-geo"]}
    encoding = tokenize_and_align([sentence], tokenizer, LABEL2ID)
    word_ids = encoding.word_ids(0)
    labels = encoding["labels"][0]
    assert len(word_ids) > len(sentence["tokens"]) + 2
    assert [label for label in labels if label != IGNORE_INDEX] == [2, 0, 1]
    assert labels[0] == IGNORE_INDEX and labels[-1] == IGNORE_INDEX
    recovered = word_predictions(word_ids, labels, num_words=3, fallback=0)
    assert recovered == [2, 0, 1]


def test_real_tokenizer_truncation(tokenizer):
    sentence = {"tokens": ["word"] * 50, "tags": ["O"] * 50}
    encoding = tokenize_and_align([sentence], tokenizer, {"O": 0}, max_length=16)
    assert len(encoding["input_ids"][0]) == 16
    assert len(encoding["labels"][0]) == 16
