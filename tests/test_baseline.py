import pandas as pd
import pytest

from mizaaj.baseline import build_model, majority_label, top_words, try_settings
from mizaaj.data import load_config

TRAIN = pd.DataFrame(
    {
        "text": [
            "bahut acha 😍",
            "acha laga 😍",
            "bahut bura 😡",
            "bura laga 😡",
            "kal aana",
            "kal jana",
        ],
        "label": [2, 2, 0, 0, 1, 1],
    }
)


@pytest.fixture
def baseline_config():
    return load_config("configs/baseline.yaml") | {"min_tweets": 1}


@pytest.mark.parametrize("features", ["word", "char", "word+char"])
def test_model_learns_a_toy_example(baseline_config, features):
    model = build_model(baseline_config, features=features, C=3.0).fit(
        TRAIN["text"], TRAIN["label"]
    )
    assert model.predict(["acha hai", "bura hai", "kal milte"]).tolist() == [2, 0, 1]


def test_word_features_keep_emojis(baseline_config):
    model = build_model(baseline_config, features="word", C=3.0).fit(TRAIN["text"], TRAIN["label"])
    assert model.predict(["😍", "😡"]).tolist() == [2, 0]


def test_majority_label_is_the_most_common_one():
    assert majority_label(pd.DataFrame({"label": [0, 1, 1, 2]})) == 1


def test_a_failing_run_is_reported_and_does_not_crash(baseline_config):
    run, predictions = try_settings(
        baseline_config, {"features": "nonsense", "C": 1.0}, TRAIN, TRAIN
    )
    assert run["status"] == "failed"
    assert "nonsense" in run["error"]
    assert predictions is None


# ---- Your piece: skipped until you write top_words(). ----


def test_top_words_lists_the_strongest_words_first():
    names = ["acha", "bura", "hai", "kal"]
    weights = [[-2.0, 3.0, 0.1, 0.5], [0.0, 0.0, 0.2, 1.0], [4.0, -3.0, 0.3, 1.5]]
    try:
        result = top_words(names, weights, label=2, count=2)
    except NotImplementedError:
        pytest.skip("top_words() is not written yet")
    assert result == ["acha", "kal"]
