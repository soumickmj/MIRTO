# Evaluation

The paper [arXiv:2610.02136](https://arxiv.org/abs/2610.02136) asks how much of a ranking of methods is decided by the way of
measuring, and how to make that visible. This page explains the parts in plain words.

## Gates

A *gate* is a condition that must hold before a number may be reported. The most important one, **G1'**, checks registration:
each method draws its map on its own grid, and the map must be moved onto the grid of the reference (the expert's labels). A flip
or a swap of axes there can ruin a result without any error message. Other gates check that all methods are scored against the
same reference, that no validation subject is in the test numbers, and that basic identities between the numbers hold.

## Diagnostics

Tests that look for location errors: does the score fall when the map is flipped on purpose? Do methods agree on which subjects
are hard? How many subjects score below chance?

## Thresholds and budgets

A threshold must be chosen without looking at the test subjects. The false-positive volume that was actually reached on the test
subjects is reported next to the budget that was aimed at.

## Multiverse

An analysis has many reasonable choices: metric, threshold rule, budget, post-processing, how a lesion is defined, how subjects
are averaged. One full set of choices is one *universe*. The comparison is repeated in all of them. Then one asks: how often do two
methods change places, and how much of the variation comes from the method and how much from the choices?

## In the repository

| What | Where |
| --- | --- |
| Metrics, gates, diagnostics, risk control | [src/mirto/evaluation/evaluator.py](https://github.com/soumickmj/MIRTO/blob/HEAD/src/mirto/evaluation/evaluator.py) |
| Flip shares, variance shares, rank agreement, bootstrap | [src/mirto/evaluation/multiverse.py](https://github.com/soumickmj/MIRTO/blob/HEAD/src/mirto/evaluation/multiverse.py) |
| Scripts that recompute the paper's analyses from maps | [experiments/paper](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/paper) |
| Training notes | [experiments/training](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training) |
| What was hypothesised | [Hypotheses and decision criteria](hypotheses.md) |
| What to report in your own study | [Reporting checklist](reporting-checklist.md) |

All tests in the paper are exploratory. See [hypotheses](hypotheses.md#status-of-the-evidence).

A usage example is in the
[README](https://github.com/soumickmj/MIRTO/blob/HEAD/README.md#the-evaluation-protocol).
