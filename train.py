"""Train the network: guess, measure, find slopes, nudge, repeat.

    python3 train.py                       the main run
    python3 train.py --weight-decay 0      no pressure towards small knobs
    python3 train.py --scramble            answers shuffled, so no rule to find
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from data import data
from model import EQUALS, Net, p

args = argparse.ArgumentParser()
args.add_argument("--name", default="main")
args.add_argument("--seed", type=int, default=0)
args.add_argument("--steps", type=int, default=20000)
args.add_argument("--train-share", type=float, default=0.3)
args.add_argument("--weight-decay", type=float, default=1.0)
args.add_argument("--scramble", action="store_true")
args.add_argument("--threads", type=int, default=4)
args = args.parse_args()

torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)
shuffler = random.Random(args.seed)

# The data. data.py already shuffled it with seed 0; other seeds reshuffle it.
examples = list(data)
if args.seed != 0:
    shuffler.shuffle(examples)
if args.scramble:
    answers = [c for a, b, c in examples]
    shuffler.shuffle(answers)
    examples = [(a, b, c) for (a, b, _), c in zip(examples, answers)]

questions = torch.tensor([(a, b, EQUALS) for a, b, c in examples])
answers = torch.tensor([c for a, b, c in examples])
n = int(args.train_share * len(examples))
train_q, train_a, test_q, test_a = questions[:n], answers[:n], questions[n:], answers[n:]


def loss_function(scores, answers):
    """Average of -log(probability given to the right answer). 0 is perfect."""
    log_probability = scores.double().log_softmax(-1)   # double: avoids rounding to 0
    return -log_probability[range(len(answers)), answers].mean()


def accuracy(scores, answers):
    return (scores.argmax(-1) == answers).double().mean().item()


model = Net()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.98),
                              weight_decay=args.weight_decay)
print("knobs:", sum(k.numel() for k in model.parameters()), " training examples:", n)

history, snapshots, start = [], {}, time.time()
for step in range(args.steps + 1):
    scores = model(train_q)                   # 1. guess, for every training example
    loss = loss_function(scores, train_a)     # 2. measure how wrong

    if step % 100 == 0:                       # look, without learning from it
        with torch.no_grad():
            test_scores = model(test_q)
            row = dict(step=step, train_loss=loss.item(), train_acc=accuracy(scores, train_a),
                       test_loss=loss_function(test_scores, test_a).item(),
                       test_acc=accuracy(test_scores, test_a),
                       knob_size=sum((k ** 2).sum() for k in model.parameters()).item())
        history.append(row)
        if step % 500 == 0:
            snapshots[step] = model.embed.detach().clone()
        if step % 1000 == 0:
            print(f"step {step:6d}  train {row['train_acc']:6.1%}  test {row['test_acc']:6.1%}  "
                  f"loss {row['train_loss']:.2e}  {time.time() - start:5.0f}s", flush=True)

    optimizer.zero_grad()                     # forget the previous slopes
    loss.backward()                           # 3. find the slope for every knob
    optimizer.step()                          # 4. nudge every knob

out = Path("results")
out.mkdir(exist_ok=True)
(out / f"{args.name}.json").write_text(json.dumps(dict(settings=vars(args), history=history)))
torch.save(dict(model=model.state_dict(), snapshots=snapshots, train_q=train_q, test_q=test_q,
                train_a=train_a, test_a=test_a), out / f"{args.name}.pt")
