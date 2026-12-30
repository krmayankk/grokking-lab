"""The whole network: one transformer layer, about 222,000 knobs, every matrix written out.

Shapes: n = number of questions, 3 = tokens per question ("a", "b", "=").
"""
import torch
import torch.nn as nn

p = 97         # numbers 0..96
EQUALS = p     # the "=" token gets the next free label, 97
d = 128        # length of the list of numbers that represents a token
heads = 4      # attention heads, each working on 32 numbers
d_head = d // heads
hidden = 512   # neurons in the middle layer


def knobs(*shape):
    """A table of small random numbers that training is allowed to change."""
    return nn.Parameter(torch.randn(*shape) / shape[-1] ** 0.5)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = knobs(p + 1, d)              # one row per label
        self.position = knobs(3, d)               # one row per place in the question
        self.query = knobs(heads, d_head, d)      # what "=" is looking for
        self.key = knobs(heads, d_head, d)        # what each token offers
        self.value = knobs(heads, d_head, d)      # what each token hands over
        self.combine = knobs(d, d)                # merges the 4 heads
        self.layer_in = knobs(hidden, d)          # into the 512 neurons
        self.bias_in = nn.Parameter(torch.zeros(hidden))
        self.layer_out = knobs(d, hidden)         # back out of them
        self.bias_out = nn.Parameter(torch.zeros(d))
        self.unembed = knobs(p, d)                # one score per possible answer

    def summary(self, questions):
        """Turn each question into one row of 128 numbers."""
        # 1. Look up each label's row, and add where it sits in the question.
        x = self.embed[questions] + self.position                 # n, 3, d

        # 2. Attention: "=" looks at all three tokens and collects from each.
        # (Only "=" gives an answer, so only "=" needs to look.)
        q = torch.einsum("hkd,nd->nhk", self.query, x[:, -1])
        k = torch.einsum("hkd,ntd->nhtk", self.key, x)
        v = torch.einsum("hkd,ntd->nhtk", self.value, x)
        match = torch.einsum("nhk,nhtk->nht", q, k) / d_head ** 0.5
        share = match.softmax(-1)                                 # adds up to 1
        moved = torch.einsum("nht,nhtk->nhk", share, v).flatten(1)
        x = x[:, -1] + moved @ self.combine.T                     # n, d

        # 3. "=" now carries a mix of a and b. The neurons combine them.
        neurons = torch.relu(x @ self.layer_in.T + self.bias_in)  # n, hidden
        return x + neurons @ self.layer_out.T + self.bias_out     # n, d

    def forward(self, questions):
        # 4. Compare the summary with each of the 97 answer rows: one score each.
        return self.summary(questions) @ self.unembed.T           # n, p
