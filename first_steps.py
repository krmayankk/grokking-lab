"""Watch one training question, 63 + 40 = 6, through the first 200 steps of the main run.

    python3 first_steps.py      about a minute; these are the numbers in the tutorial's walkthrough
"""
import torch

from data import n_train, train
from model import EQUALS, Net

A, B, RIGHT = 63, 40, 6
assert (A, B, RIGHT) in train

torch.manual_seed(0)          # the same start as the main run
net = Net()
optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=1.0)
questions = torch.tensor([(a, b, EQUALS) for a, b, c in train])
answers = torch.tensor([c for a, b, c in train])


def show(row):
    return " ".join(f"{v:7.3f}" for v in row[:3].tolist()) + f"  ...  {row[-1].item():7.3f}"


@torch.no_grad()
def look(step):
    question = torch.tensor([[A, B, EQUALS]])
    scores = net(question)[0].double()
    chance = scores.softmax(-1)
    print(f"step {step:3d}  first knob of {A}: {net.embed[A, 0]:.4f}  chance of {RIGHT}: {chance[RIGHT]:.4%}"
          f"  error: {-chance[RIGHT].log():.4f}  top guess: {chance.argmax().item()}")
    if step in (0, 200):
        for name, row in zip((A, B, "="), net.embed[question[0]] + net.position):
            print(f"   input  {name:>3}", show(row))
        print("   summary   ", show(net.summary(question)[0]))
        for c in (0, RIGHT, 96):
            print(f"   answer {c:>3}", show(net.unembed[c]), f"  score {scores[c]:.2f}  chance {chance[c]:.4%}")


for step in range(201):
    if step in (0, 1, 2, 5, 10, 25, 50, 75, 100, 125, 150, 200):
        look(step)
    log_chance = net(questions).double().log_softmax(-1)
    loss = -log_chance[range(n_train), answers].mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
