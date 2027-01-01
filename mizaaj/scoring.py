"""Score predictions. Every model in this project is scored by this file.

Labels are 0 = negative, 1 = neutral, 2 = positive. INVALID marks a reply that was not a
label (this can happen with Gemini) and always counts as wrong.
"""

from collections.abc import Callable

import numpy as np

INVALID = -1
N_LABELS = 3


def confusion_matrix(truth: np.ndarray, guess: np.ndarray) -> np.ndarray:
    """Rows are true labels. Columns are predicted labels, then a last column for invalid."""
    column = np.where(guess == INVALID, N_LABELS, guess)
    cells = np.bincount(truth * (N_LABELS + 1) + column, minlength=N_LABELS * (N_LABELS + 1))
    return cells.reshape(N_LABELS, N_LABELS + 1)


def f1_per_label(confusion: np.ndarray) -> np.ndarray:
    """F1 = 2 * right / (times predicted + times true). It is 0 for a label never seen."""
    right = np.diag(confusion)
    total = confusion[:, :N_LABELS].sum(axis=0) + confusion.sum(axis=1)
    return 2 * right / np.maximum(total, 1)


def macro_f1(truth: np.ndarray, guess: np.ndarray) -> float:
    """The plain average of the three F1 scores, so each label matters equally."""
    return float(f1_per_label(confusion_matrix(truth, guess)).mean())


def score(truth, guess) -> dict:
    truth, guess = np.asarray(truth), np.asarray(guess)
    if len(truth) != len(guess):
        raise ValueError(f"different length: {len(truth)} true labels, {len(guess)} predictions")
    if not np.isin(truth, range(N_LABELS)).all() or not np.isin(guess, range(-1, N_LABELS)).all():
        raise ValueError("unknown label: expected 0, 1 or 2 (or -1 for an invalid prediction)")
    confusion = confusion_matrix(truth, guess)
    f1 = f1_per_label(confusion)
    return {
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=confusion.sum(axis=1))),
        "accuracy": float((truth == guess).mean()),
        "f1": f1.tolist(),
        "confusion": confusion.tolist(),
        "invalid": int((guess == INVALID).sum()),
    }


def _bootstrap(measure: Callable, n: int, resamples: int, seed: int) -> tuple[float, float]:
    """Redraw n tweets with replacement many times; return the middle 95% of `measure`."""
    rng = np.random.default_rng(seed)
    values = [measure(rng.integers(0, n, n)) for _ in range(resamples)]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_interval(truth, guess, resamples: int, seed: int) -> tuple[float, float]:
    """95% interval for macro F1: how much it could move with a different set of tweets."""
    truth, guess = np.asarray(truth), np.asarray(guess)
    return _bootstrap(lambda rows: macro_f1(truth[rows], guess[rows]), len(truth), resamples, seed)


def average_interval(truth, group: list, resamples: int, seed: int) -> tuple[float, float]:
    """95% interval for the average macro F1 of the same model trained with several seeds."""
    truth, group = np.asarray(truth), [np.asarray(guess) for guess in group]

    def average(rows):
        return sum(macro_f1(truth[rows], guess[rows]) for guess in group) / len(group)

    return _bootstrap(average, len(truth), resamples, seed)


def average_difference(
    truth, group_a: list, group_b: list, resamples: int, seed: int
) -> tuple[float, float, float]:
    """Average macro F1 of group a minus that of group b, with a 95% interval.

    A group holds the answers of one model, or of the same model trained with several seeds.
    All are scored on the same redrawn tweets each time, so luck in which tweets were drawn
    affects both sides equally. If the interval excludes 0, the gap is unlikely to be luck.
    """
    truth = np.asarray(truth)
    group_a, group_b = [np.asarray(a) for a in group_a], [np.asarray(b) for b in group_b]

    def average(group, rows):
        return sum(macro_f1(truth[rows], guess[rows]) for guess in group) / len(group)

    def gap(rows):
        return average(group_a, rows) - average(group_b, rows)

    return gap(np.arange(len(truth))), *_bootstrap(gap, len(truth), resamples, seed)


def paired_difference(truth, a, b, resamples: int, seed: int) -> tuple[float, float, float]:
    """Macro F1 of model a minus model b, with a 95% interval."""
    return average_difference(truth, [a], [b], resamples, seed)


def mean_and_spread(values: list[float]) -> tuple[float, float]:
    """The mean and the sample standard deviation of the scores from several seeds.

    YOUR PIECE FOR MILESTONE 3. The hand calculation in tests/test_scoring.py is the
    specification. Note that it divides by n - 1, not n; be ready to explain why.
    """
    raise NotImplementedError
