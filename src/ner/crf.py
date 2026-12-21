import torch
from torch import nn

FORBIDDEN = -10000.0


class CRF(nn.Module):
    def __init__(self, num_labels):
        super().__init__()
        self.num_labels = num_labels
        self.start_transitions = nn.Parameter(torch.empty(num_labels).uniform_(-0.1, 0.1))
        self.end_transitions = nn.Parameter(torch.empty(num_labels).uniform_(-0.1, 0.1))
        self.transitions = nn.Parameter(torch.empty(num_labels, num_labels).uniform_(-0.1, 0.1))

    def forward(self, emissions, tags, mask):
        return (self.log_partition(emissions, mask) - self.score(emissions, tags, mask)).mean()

    def score(self, emissions, tags, mask):
        batch = torch.arange(emissions.size(0), device=emissions.device)
        mask = mask.to(emissions.dtype)
        score = self.start_transitions[tags[:, 0]] + emissions[batch, 0, tags[:, 0]]
        for t in range(1, emissions.size(1)):
            step = self.transitions[tags[:, t - 1], tags[:, t]] + emissions[batch, t, tags[:, t]]
            score = score + step * mask[:, t]
        last = mask.long().sum(dim=1) - 1
        score = score + self.end_transitions[tags[batch, last]]
        return score

    def log_partition(self, emissions, mask):
        alpha = self.start_transitions + emissions[:, 0]
        for t in range(1, emissions.size(1)):
            # alpha[b, j] = log sum over i of exp(alpha[b, i] + transitions[i, j]) + emissions[b, t, j]
            candidate = torch.logsumexp(alpha.unsqueeze(2) + self.transitions, dim=1) + emissions[:, t]
            alpha = torch.where(mask[:, t].unsqueeze(1), candidate, alpha)
        return torch.logsumexp(alpha + self.end_transitions, dim=1)

    @torch.no_grad()
    def decode(self, emissions, mask, allowed=None):
        transitions, start = self.transitions, self.start_transitions
        if allowed is not None:
            transitions = transitions.masked_fill(~allowed["transitions"], FORBIDDEN)
            start = start.masked_fill(~allowed["start"], FORBIDDEN)
        score = start + emissions[:, 0]
        history = []
        for t in range(1, emissions.size(1)):
            candidate, best_previous = (score.unsqueeze(2) + transitions).max(dim=1)
            candidate = candidate + emissions[:, t]
            score = torch.where(mask[:, t].unsqueeze(1), candidate, score)
            history.append(best_previous)
        score = score + self.end_transitions

        lengths = mask.long().sum(dim=1).tolist()
        best_last = score.argmax(dim=1).tolist()
        paths = []
        for b, length in enumerate(lengths):
            path = [best_last[b]]
            for t in range(length - 1, 0, -1):
                path.append(history[t - 1][b, path[-1]].item())
            paths.append(path[::-1])
        return paths


def bio_constraints(id2label):
    labels = [id2label[i] for i in range(len(id2label))]
    start = torch.tensor([not label.startswith("I-") for label in labels])
    transitions = torch.tensor([
        [not to.startswith("I-") or (previous != "O" and previous[2:] == to[2:]) for to in labels]
        for previous in labels
    ])
    return {"start": start, "transitions": transitions}
