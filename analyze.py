"""Open the trained networks and check what they learned.

    python3 analyze.py          reads results/*.pt, writes results/analysis.json
"""
import json
import math
from pathlib import Path

import torch

from model import EQUALS, Net, p

numbers = torch.arange(p)
speeds = range(1, p // 2 + 1)      # 1..48: how many times round the circle, from 0 to 96

# For each speed k, a circle is a cosine and a sine wave over the numbers 0..96.
waves = {k: torch.stack([torch.cos(2 * math.pi * k * numbers / p),
                         torch.sin(2 * math.pi * k * numbers / p)]) * (2 / p) ** 0.5
         for k in speeds}

everything = torch.cartesian_prod(numbers, numbers)
all_q = torch.cat([everything, torch.full((p * p, 1), EQUALS)], 1)
all_a = everything.sum(1) % p


def circle_strength(embed):
    """What share of the number table does each circle account for? Adds up to 1."""
    table = embed[:p] - embed[:p].mean(0)
    power = torch.stack([(waves[k] @ table).square().sum() for k in speeds])
    return power / table.square().sum()


def keep_circles(embed, keep):
    """Rebuild the number table from only the chosen circles."""
    table, new = embed[:p], embed.clone()
    new[:p] = table.mean(0) + sum(waves[k].T @ (waves[k] @ table) for k in keep)
    return new


def score(net, q, a, embed=None):
    original = net.embed.data
    if embed is not None:
        net.embed.data = embed
    result = (net(q).argmax(-1) == a).double().mean().item()
    net.embed.data = original
    return result


def view(embed, k, final):
    """Flatten 128 numbers to 2, from the angle where circle k shows best at the end."""
    directions = torch.linalg.qr((waves[k] @ final[:p]).T)[0]
    return ((embed[:p] - final[:p].mean(0)) @ directions)


@torch.no_grad()
def look(name):
    saved = torch.load(f"results/{name}.pt")
    net = Net()
    net.load_state_dict(saved["model"])
    embed = net.embed.data.clone()
    strength = circle_strength(embed)
    # "Main" circles: at least 5% each. With no pattern, each would have about 2%.
    main = [k for k in speeds if strength[k - 1] > 0.05]
    out = dict(strength=strength.tolist(), circles=main, circles_total=strength[[k - 1 for k in main]].sum().item())

    test_q, test_a = saved["test_q"], saved["test_a"]
    out["test"] = score(net, test_q, test_a)
    if main:
        rest = [k for k in speeds if k not in main]
        out["only_circles"] = score(net, test_q, test_a, keep_circles(embed, main))
        out["without_circles"] = score(net, test_q, test_a, keep_circles(embed, rest))

    # Hidden questions whose mirror (b + a) was not in the training set either.
    trained = {(a, b) for a, b, _ in saved["train_q"].tolist()}
    fresh = torch.tensor([(b, a) not in trained for a, b, _ in test_q.tolist()])
    out["mirror_hidden_too"] = dict(count=fresh.sum().item(), test=score(net, test_q[fresh], test_a[fresh]))

    # How much of the network's scores does cos(speed * (a + b - c)) account for?
    scores = net(all_q)
    scores = (scores - scores.mean(1, keepdim=True)).double()
    gap = (everything.sum(1, keepdim=True) - numbers) % p
    if main:
        X = torch.stack([torch.cos(2 * math.pi * k * gap / p).flatten() for k in main], 1).double()
        fit = torch.linalg.lstsq(X, scores.flatten()[:, None]).solution
        left = scores.flatten() - (X @ fit)[:, 0]
        out["formula_explains"] = 1 - (left.square().sum() / scores.square().sum()).item()
    return out, saved, embed


if __name__ == "__main__":
    report = {}
    for file in sorted(Path("results").glob("*.pt")):
        report[file.stem], saved, embed = look(file.stem)
        r = report[file.stem]
        print(f"{file.stem:10}", {k: round(v, 4) if isinstance(v, float) else v
                                  for k, v in r.items() if k != "strength"},
              "top", sorted(((round(s, 3), i + 1) for i, s in enumerate(r["strength"])), reverse=True)[:6])
        if file.stem == "main":
            r["views"] = {k: {step: [[round(v, 3) for v in xy] for xy in view(e, k, embed).tolist()]
                              for step, e in saved["snapshots"].items() if step <= 10000}
                          for k in r["circles"]}
            r["strength_over_time"] = {step: [round(v, 4) for v in circle_strength(e).tolist()]
                                       for step, e in saved["snapshots"].items() if step <= 10000}
    Path("results/analysis.json").write_text(json.dumps(report))
