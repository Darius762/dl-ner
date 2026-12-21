import random

import pytest

from src.ner.align import IGNORE_INDEX
from src.ner.metrics import (
    align_predictions,
    count_invalid_transitions,
    entity_scores,
    extract_spans,
    invalid_sequence_stats,
    span_scores,
    token_accuracy,
)

TRUE = [["B-per", "I-per", "O", "B-geo"], ["B-org", "O"]]
PRED = [["B-per", "I-per", "O", "B-org"], ["B-org", "O"]]


def test_hand_computed_micro_and_per_class_scores():
    scores = entity_scores(TRUE, PRED)
    assert scores["precision"] == pytest.approx(2 / 3)
    assert scores["recall"] == pytest.approx(2 / 3)
    assert scores["f1"] == pytest.approx(2 / 3)
    assert scores["per_class"]["per"]["f1"] == pytest.approx(1.0)
    assert scores["per_class"]["geo"]["f1"] == pytest.approx(0.0)
    assert scores["per_class"]["org"]["precision"] == pytest.approx(0.5)
    assert scores["per_class"]["org"]["recall"] == pytest.approx(1.0)
    assert scores["macro_f1"] == pytest.approx((1 + 0 + 2 / 3) / 3)


def test_boundary_error_counts_as_wrong_entity():
    scores = entity_scores([["B-per", "I-per", "O"]], [["B-per", "O", "O"]])
    assert scores["f1"] == 0.0


def test_strict_mode_rejects_entity_without_begin_tag():
    true, pred = [["O", "B-per", "I-per"]], [["O", "I-per", "I-per"]]
    assert entity_scores(true, pred)["f1"] == pytest.approx(1.0)
    assert entity_scores(true, pred, strict=True)["f1"] == 0.0


def test_token_accuracy_is_high_even_when_no_entity_is_found():
    true = [["O"] * 9 + ["B-geo"]]
    pred = [["O"] * 10]
    assert token_accuracy(true, pred) == pytest.approx(0.9)
    assert entity_scores(true, pred)["f1"] == 0.0


def test_extract_spans():
    tags = ["B-per", "I-per", "O", "I-geo", "B-geo", "B-geo", "I-org"]
    assert extract_spans(tags) == [("per", 0, 2), ("geo", 4, 5), ("geo", 5, 6)]


def test_count_invalid_transitions():
    assert count_invalid_transitions(["O", "I-per", "B-geo", "I-per", "I-per"]) == 2
    assert count_invalid_transitions(["I-geo"]) == 1
    assert count_invalid_transitions(["B-per", "I-per", "O", "B-geo", "I-geo"]) == 0
    stats = invalid_sequence_stats([["O", "I-per"], ["B-per", "I-per"], ["I-geo", "I-org"]])
    assert stats == {"invalid_transitions": 3, "sentences_with_invalid": 2, "sentences": 3}


def test_own_span_scores_match_seqeval_strict_on_random_sequences():
    rng = random.Random(0)
    labels = ["O", "O", "O", "B-per", "I-per", "B-geo", "I-geo"]
    true = [[rng.choice(labels) for _ in range(rng.randint(1, 12))] for _ in range(300)]
    pred = [[rng.choice(labels) for _ in sentence] for sentence in true]
    own = span_scores(true, pred)
    reference = entity_scores(true, pred, strict=True)
    assert own["precision"] == pytest.approx(reference["precision"])
    assert own["recall"] == pytest.approx(reference["recall"])
    assert own["f1"] == pytest.approx(reference["f1"])


def test_align_predictions_drops_ignored_positions():
    id2label = {0: "O", 1: "B-per", 2: "I-per"}
    pred_ids = [[0, 1, 2, 2, 0, 0]]
    label_ids = [[IGNORE_INDEX, 1, 2, IGNORE_INDEX, 0, IGNORE_INDEX]]
    true_tags, pred_tags = align_predictions(pred_ids, label_ids, id2label)
    assert true_tags == [["B-per", "I-per", "O"]]
    assert pred_tags == [["B-per", "I-per", "O"]]
