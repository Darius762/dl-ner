import itertools

import pytest
import torch

from src.ner.crf import CRF, bio_constraints
from src.ner.metrics import count_invalid_transitions

NUM_LABELS = 3


def brute_force(crf, emissions, length):
    scores = {}
    for path in itertools.product(range(NUM_LABELS), repeat=length):
        tags = torch.tensor([list(path) + [0] * (emissions.size(0) - length)])
        mask = torch.tensor([[t < length for t in range(emissions.size(0))]])
        scores[path] = crf.score(emissions.unsqueeze(0), tags, mask).item()
    return scores


def make_batch(seed=0):
    torch.manual_seed(seed)
    crf = CRF(NUM_LABELS)
    emissions = torch.randn(3, 4, NUM_LABELS)
    lengths = [4, 2, 1]
    mask = torch.tensor([[t < n for t in range(4)] for n in lengths])
    return crf, emissions, mask, lengths


def test_score_of_a_single_path_by_hand():
    crf = CRF(2)
    with torch.no_grad():
        crf.start_transitions.copy_(torch.tensor([0.1, 0.2]))
        crf.end_transitions.copy_(torch.tensor([0.3, 0.4]))
        crf.transitions.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    emissions = torch.tensor([[[0.5, 0.6], [0.7, 0.8]]])
    tags = torch.tensor([[0, 1]])
    mask = torch.tensor([[True, True]])
    expected = 0.1 + 0.5 + 2.0 + 0.8 + 0.4
    assert crf.score(emissions, tags, mask).item() == pytest.approx(expected)


def test_log_partition_matches_brute_force():
    crf, emissions, mask, lengths = make_batch()
    log_z = crf.log_partition(emissions, mask)
    for b, length in enumerate(lengths):
        scores = torch.tensor(list(brute_force(crf, emissions[b], length).values()))
        assert log_z[b].item() == pytest.approx(torch.logsumexp(scores, dim=0).item(), abs=1e-5)


def test_viterbi_matches_brute_force():
    crf, emissions, mask, lengths = make_batch(seed=1)
    paths = crf.decode(emissions, mask)
    for b, length in enumerate(lengths):
        scores = brute_force(crf, emissions[b], length)
        assert tuple(paths[b]) == max(scores, key=scores.get)
        assert len(paths[b]) == length


def test_probabilities_of_all_paths_sum_to_one():
    crf, emissions, mask, lengths = make_batch(seed=2)
    log_z = crf.log_partition(emissions, mask)
    total = sum(torch.exp(torch.tensor(s) - log_z[1]).item() for s in brute_force(crf, emissions[1], lengths[1]).values())
    assert total == pytest.approx(1.0, abs=1e-5)


def test_negative_log_likelihood_is_positive_and_decreases_with_training():
    crf, emissions, mask, _ = make_batch(seed=3)
    tags = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 0], [2, 0, 0, 0]])
    optimizer = torch.optim.SGD(crf.parameters(), lr=0.5)
    first = crf(emissions, tags, mask)
    assert first.item() > 0
    for _ in range(50):
        optimizer.zero_grad()
        loss = crf(emissions, tags, mask)
        loss.backward()
        optimizer.step()
    assert loss.item() < first.item()


def test_bio_constraints():
    id2label = {0: "O", 1: "B-per", 2: "I-per", 3: "B-geo", 4: "I-geo"}
    allowed = bio_constraints(id2label)
    assert allowed["start"].tolist() == [True, True, False, True, False]
    assert not allowed["transitions"][0, 2]
    assert allowed["transitions"][1, 2] and allowed["transitions"][2, 2]
    assert not allowed["transitions"][3, 2]
    assert allowed["transitions"][2, 3] and allowed["transitions"][4, 0]


def test_constrained_decoding_never_returns_invalid_sequences():
    id2label = {0: "O", 1: "B-per", 2: "I-per", 3: "B-geo", 4: "I-geo"}
    torch.manual_seed(4)
    crf = CRF(5)
    emissions = torch.randn(50, 6, 5)
    emissions[:, :, 2] += 3.0
    mask = torch.ones(50, 6, dtype=torch.bool)
    free = crf.decode(emissions, mask)
    constrained = crf.decode(emissions, mask, allowed=bio_constraints(id2label))
    count = lambda paths: sum(count_invalid_transitions([id2label[i] for i in p]) for p in paths)
    assert count(free) > 0
    assert count(constrained) == 0
