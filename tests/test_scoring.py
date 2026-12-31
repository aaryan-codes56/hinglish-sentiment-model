import numpy as np
import pytest
from sklearn.metrics import f1_score

from mizaaj.scoring import (
    INVALID,
    bootstrap_interval,
    macro_f1,
    mean_and_spread,
    paired_difference,
    score,
)

# Worked out by hand:
#   negative: 2 right, 0 extra, 1 missed -> F1 = 4/5
#   neutral:  1 right, 1 extra, 1 missed -> F1 = 2/4
#   positive: 1 right, 1 extra, 0 missed -> F1 = 2/3
TRUTH = [0, 0, 0, 1, 1, 2]
GUESS = [0, 0, 1, 1, 2, 2]


def test_f1_scores_match_the_hand_calculation():
    result = score(TRUTH, GUESS)
    assert result["f1"] == pytest.approx([4 / 5, 1 / 2, 2 / 3])
    assert result["macro_f1"] == pytest.approx((4 / 5 + 1 / 2 + 2 / 3) / 3)
    assert result["weighted_f1"] == pytest.approx((3 * 4 / 5 + 2 * 1 / 2 + 1 * 2 / 3) / 6)
    assert result["accuracy"] == pytest.approx(4 / 6)


def test_confusion_matrix_has_true_labels_as_rows_and_invalid_as_last_column():
    result = score(TRUTH, [INVALID, *GUESS[1:]])
    assert result["confusion"] == [[1, 1, 0, 1], [0, 1, 1, 0], [0, 0, 1, 0]]


def test_an_invalid_reply_counts_as_wrong():
    result = score(TRUTH, [INVALID, *GUESS[1:]])
    assert result["invalid"] == 1
    assert result["f1"][0] == pytest.approx(2 / 4)  # 1 right, 0 extra, 2 missed
    assert result["accuracy"] == pytest.approx(3 / 6)


def test_a_label_that_is_never_right_scores_zero():
    assert score([0, 1, 2], [0, 1, 1])["f1"][2] == 0


def test_macro_f1_agrees_with_scikit_learn():
    rng = np.random.default_rng(0)
    truth, guess = rng.integers(0, 3, 500), rng.integers(-1, 3, 500)
    expected = f1_score(truth, guess, labels=[0, 1, 2], average="macro", zero_division=0)
    assert macro_f1(truth, guess) == pytest.approx(expected)


def test_unknown_labels_are_rejected():
    with pytest.raises(ValueError, match="label"):
        score([0, 1], [0, 3])


def test_different_lengths_are_rejected():
    with pytest.raises(ValueError, match="length"):
        score([0, 1], [0])


def noisy(truth, wrong_rows):
    guess = truth.copy()
    guess[wrong_rows] = (guess[wrong_rows] + 1) % 3
    return guess


def test_bootstrap_interval_surrounds_the_score_and_is_repeatable():
    truth = np.arange(600) % 3
    guess = noisy(truth, np.arange(150))
    low, high = bootstrap_interval(truth, guess, resamples=500, seed=1)
    assert low < macro_f1(truth, guess) < high
    # Accuracy is 0.75, so the usual formula gives 1.96 * sqrt(0.75 * 0.25 / 600) = 0.035.
    assert (high - low) / 2 == pytest.approx(0.035, abs=0.006)
    assert (low, high) == bootstrap_interval(truth, guess, resamples=500, seed=1)


def test_a_model_compared_with_itself_has_no_difference():
    truth = np.arange(300) % 3
    guess = noisy(truth, np.arange(60))
    assert paired_difference(truth, guess, guess, resamples=200, seed=1) == (0, 0, 0)


def test_paired_difference_finds_a_gap_that_separate_intervals_hide():
    truth = np.arange(999) % 3
    worse = noisy(truth, np.arange(300))
    better = noisy(truth, np.arange(270))
    settings = {"resamples": 500, "seed": 1}
    assert (
        bootstrap_interval(truth, better, **settings)[0]
        < bootstrap_interval(truth, worse, **settings)[1]
    )
    difference, low, high = paired_difference(truth, better, worse, **settings)
    assert 0 < low < difference < high


# ---- Your piece: skipped until you write mean_and_spread(). ----


def test_mean_and_spread_matches_a_hand_calculation():
    # Mean 0.70. Distances from it: -0.02, 0, +0.02. Squares add up to 0.0008.
    # Divide by 3 - 1 = 2 to get 0.0004; the square root is 0.02.
    try:
        mean, spread = mean_and_spread([0.68, 0.70, 0.72])
    except NotImplementedError:
        pytest.skip("mean_and_spread() is not written yet")
    assert mean == pytest.approx(0.70)
    assert spread == pytest.approx(0.02)
