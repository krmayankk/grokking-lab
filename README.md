# Grokking lab: a tiny network that memorized first and understood later

We trained a small neural network to add numbers on a 97-hour clock, using only
examples. It memorized them within 200 steps and still failed almost every new
question. By step 5,000 it was answering every new question correctly too. Inside, it
had arranged the numbers in circles, like a clock face, without being told to.

**[Read the tutorial](https://krmayankk.github.io/grokking-lab/)**. It starts with the
whole story on one page and goes one layer deeper on each page after that. You need
basic Python and school-level math.

## Why it matters

A network that has only memorized looks perfect until you ask it something new. Here we
can watch one move from memorizing to a real rule, find out what causes it, and check
what it learned, because we already know the rule.

## What we found

| Test | Score on hidden questions |
|---|---|
| Main run | 100%, passing 95% at step 4,100 |
| Four more random starts | All above 99.9%, passing 95% between steps 5,700 and 14,600 |
| Without weight decay (the pull towards small numbers) | 6.9% |
| Shuffled answers, so there is no rule | 1%, the same as guessing |
| Main run, keeping only its four circles | 99.98% |
| Main run, removing only those circles | 1.2% |

Each run was 20,000 steps, and every one reached 100% on its training questions.

**What's new and what isn't:** grokking was discovered by
[Power and others (2022)](https://arxiv.org/abs/2201.02177), and the circles by
[Nanda and others (2023)](https://arxiv.org/abs/2301.05217), whose setup we follow
closely. This is a reproduction you can read line by line and rerun for free.
The [limits](https://krmayankk.github.io/grokking-lab/next.html) page says what we did not show.

## Run it

```
pip install -r requirements.txt
python3 data.py        # the puzzle: 9,409 questions, 70% of them hidden
python3 train.py       # train the network (14 minutes on a free GitHub machine)
python3 trace.py       # follow one question through it
python3 analyze.py     # find the circles, and test whether it uses them
```

To repeat all 11 runs without your own computer, fork the repo and start the
"experiments" workflow in the Actions tab. Put the files it produces in `results/`.

## What's here

| File | What it does |
|---|---|
| `data.py` | Makes the questions and hides 70% |
| `model.py` | The whole network, with every matrix written out |
| `train.py` | The training loop: guess, measure, find slopes, nudge |
| `first_steps.py` | Shows one training question over the first 200 steps, for the tutorial's walkthrough |
| `trace.py` | Follows one question through the network, before and after training |
| `analyze.py` | Finds the circles and tests them |
| `results/` | The measured results behind every chart |
| `site_data.py`, `site/` | The tutorial |
| `LEARNINGS.md` | What surprised us and what we got wrong |
