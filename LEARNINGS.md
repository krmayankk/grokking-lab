# Learnings

## 2026-12-29: first full set of runs

- **A better-than-guessing score wasn't understanding.** Without weight decay the network
  got 6.9% of the hidden questions. Nearly all of it came from questions whose mirror
  image (b + a) was in the training set: 23% on those, 0.2% on the rest. We now report
  both numbers.
- **The jump is sudden only from the outside.** At step 2,000 the score was 13.5%, but the
  four circles had already tripled their share of the number table, from 8% to 26%.
- **Timing is mostly luck.** Changing only the random start and shuffle moved the jump from
  step 4,100 to step 14,600. Don't read much into a single run's timing.
- **We expected one circle and got four or five.** An early draft said the numbers would
  simply line up like a clock. They do, but on several circles at once, and most of them
  go round in jumps.
- **A circle in a picture is weak evidence.** With 128 dimensions, a well-chosen angle can
  make random data look round. Removing the circles and testing again is what settled it.
- **Our first model did work it didn't need.** Only "=" produces the answer, so only "="
  has to look at the other tokens. Dropping the rest gave identical scores and simpler code.

## 2026-12-29: explaining it

- **Start with one question, not the parts.** Our first draft opened with a table of parts and
  knob counts, and it lost the reader. What worked was a spreadsheet picture: 3 rows go in,
  they become 1 summary row, and that's compared with 97 answer rows.
- **Pick the example with care.** We first explained nudging with 75 + 66, but that is a hidden
  question, so the network is never corrected on it. The walkthrough now uses 63 + 40.

## 2026-12-29: running everything twice

- **The same seed didn't give identical runs.** Repeating all 11 on GitHub's machines gave the
  same conclusions, but the jump moved by up to 7% (the main run: step 4,100, then 3,800).
  The likely cause is rounding that differs between machines; we haven't confirmed it. So
  we quote steps as measurements of one run, not as fixed facts.
- **The circles aren't fixed either.** Of the 7 runs that learned to add, 4 rebuilt exactly the
  same circles and 3 changed one or two. All 7 still relied on whichever circles they had.
