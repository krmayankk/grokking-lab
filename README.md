# Grokking lab: watching a tiny neural network go from memorizing to understanding

We train a very small neural network on one simple puzzle and explain every step,
starting from nothing. You need basic Python and school-level math.

**Status:** in progress. The data is ready. The model is not built yet, so there are
no results here yet.

## 1. The question

A student can pass a test in two ways: memorize the answer sheet, or understand the
subject. You can only tell which by asking questions that weren't on the sheet.

Neural networks have the same two options. Sometimes a network memorizes its training
examples, keeps failing on new ones, and then, after much more training, starts
getting the new ones right too. This is called **grokking**. We want to make it happen,
then open the network up and see what it learned.

## 2. The puzzle: adding on a clock

Imagine a clock with 97 hours, numbered 0 to 96. Add two numbers, and if you go past
the end, wrap around. In math this is written `(a + b) mod 97`.

| Question | Plain sum | Answer on the clock |
|---|---|---|
| 5 + 10 | 15 | 15 |
| 50 + 60 | 110 | 110 - 97 = 13 |
| 90 + 10 | 100 | 100 - 97 = 3 |

**Doesn't the network already know addition?** No. A chatbot has read about clocks and
addition, but our network starts as random numbers and has never seen any text. To it,
`63` is only a label. We could swap every number for a picture (🐸 + 🍕 = 🚗) and the
puzzle would be the same. We never give it the rule, only examples.

**Why such a simple puzzle?** Because we know the rule, we can check what the network
discovered.

## 3. The data

There are 97 x 97 = **9,409** possible questions. We shuffle them and split them:

| Set | Examples | Purpose |
|---|---|---|
| Train | 2,822 (30%) | The network learns from these |
| Test | 6,587 (70%) | Never used for learning, only for checking |

- **Why hide some?** If the network saw every question, memorizing and understanding
  would look the same.
- **Why shuffle?** The questions are generated in order. Without shuffling, the training
  set would only contain values of `a` from 0 to 29, and the test would ask about
  numbers the network had never seen in that position.

Random guessing gets about 1 in 97 right, or roughly 1%. That is the score to beat.

Run it yourself (plain Python, nothing to install):

```
python3 data.py
```

## 4. How training works, with one knob

A neural network is a calculation with adjustable numbers in it, called **weights**.
Think of them as knobs. Training means turning the knobs until the answers are good.

Take the smallest possible model, with one knob `w`:

```
guess = w * 2        the right answer is 6
```

The knob should end up at 3, but the model doesn't know that. Start at `w = 1` and
repeat four steps:

1. **Guess:** 1 * 2 = 2
2. **Measure the error (the loss):** (2 - 6)^2 = 16. Zero would be perfect.
3. **Find the slope:** if `w` goes up a little, does the loss go up or down, and how
   fast? Here it is 2 * (2 - 6) * 2 = -16. Negative means turning `w` up lowers the loss.
4. **Nudge** `w` a small step against the slope: 1 - 0.1 * (-16) = 2.6.
   The 0.1 is the step size, called the **learning rate**.

| Round | w | Guess | Loss | Slope |
|---|---|---|---|---|
| 1 | 1 | 2 | 16 | -16 |
| 2 | 2.6 | 5.2 | 0.64 | -3.2 |
| 3 | 2.92 | 5.84 | 0.0256 | -0.64 |

The knob closes in on 3 just by making the error smaller each time.

## 5. Two knobs, and then many

Now chain two knobs, so the first one's output feeds the second:

```
h     = w1 * 2
guess = w2 * h       the right answer is 6
```

Start with `w1 = 1` and `w2 = 2`.

**Forward, to make the guess:** h = 2, guess = 4, loss = (4 - 6)^2 = 4.

**Backward, to find how much each knob contributed to the error:**

| Slope of the loss for... | Calculation | Result |
|---|---|---|
| the guess | 2 * (4 - 6) | -4 |
| `w2` | -4 * h = -4 * 2 | -8 |
| `h` | -4 * w2 = -4 * 2 | -8 |
| `w1` | -8 * 2 | -16 |

**Nudge both** with step size 0.01: `w1 = 1.16`, `w2 = 2.08`. The new guess is about
4.83, and the loss falls from 4 to about 1.38.

The last row reuses the result of the row above it. Working backward and reusing
results like this is called **backpropagation**.

A network with 200,000 knobs is trained the same way. Testing each knob separately
would take about 200,000 extra guesses for a single nudge. Backpropagation gets every
slope from one forward pass and one backward pass.

## 6. What the loss does not tell us

The loss only measures mistakes on the training examples. Memorizing all 2,822 answers
gives a low loss, and so does learning the real rule. The loss alone can't tell them
apart, which is why we keep the hidden test set.

## Next

How the network turns a label like `63` into something it can calculate with.
