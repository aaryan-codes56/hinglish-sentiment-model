import pandas as pd
import pytest
from test_finetune import TWEETS, tiny  # noqa: F401 (tiny is a fixture)

from mizaaj.data import load_config
from mizaaj.final import check_same_answers, find_model, predict_once, predict_trained
from mizaaj.final_report import build_report, expected_files
from mizaaj.finetune import train_once
from mizaaj.score import load_predictions, save_predictions
from mizaaj.scoring import average_difference, macro_f1, paired_difference


def test_a_finished_test_prediction_is_never_made_again(tmp_path):
    frame, calls = pd.DataFrame({"text": ["a", "b"], "label": [0, 2]}), []

    def predict(tweets):
        calls.append(len(tweets))
        return [2, 0]

    for _ in range(2):
        predict_once(tmp_path / "model.csv", frame, predict)
    assert calls == [2]
    assert load_predictions(tmp_path / "model.csv", frame).tolist() == [2, 0]


def test_a_model_that_answers_differently_than_before_is_refused():
    assert check_same_answers("m", [0, 1, 2, 2], [0, 1, 2, 2], 0.99) == 1.0
    with pytest.raises(SystemExit, match="75.0%"):
        check_same_answers("m", [0, 1, 2, 2], [0, 1, 2, 0], 0.99)


def test_find_model_wants_exactly_one_folder(tmp_path):
    with pytest.raises(SystemExit, match="Found 0"):
        find_model(tmp_path, "m-seed1")
    (tmp_path / "a" / "outputs" / "m-seed1").mkdir(parents=True)
    assert find_model(tmp_path, "m-seed1").parent.name == "outputs"
    (tmp_path / "b" / "m-seed1").mkdir(parents=True)
    with pytest.raises(SystemExit, match="Found 2"):
        find_model(tmp_path, "m-seed1")


def test_a_saved_model_repeats_the_answers_it_gave_in_training(tiny, tmp_path):  # noqa: F811
    run, labels = train_once(tiny, {"learning_rate": 1e-2}, 1, TWEETS, TWEETS, tmp_path)
    assert run["status"] == "ok"
    assert predict_trained(tiny, find_model(tmp_path, "tiny-lr0.01-seed1"), TWEETS) == labels


def test_average_difference_matches_a_hand_calculation_and_the_simple_case():
    truth, right, wrong = [0, 1, 2] * 20, [0, 1, 2] * 20, [1, 2, 0] * 20
    settings = {"resamples": 50, "seed": 1}
    # One seed is always right (1.0) and one always wrong (0.0): the average is 0.5.
    assert average_difference(truth, [right, wrong], [wrong], **settings)[0] == pytest.approx(0.5)
    half = [0, 1, 0] * 20
    assert average_difference(truth, [half], [wrong], **settings) == paired_difference(
        truth, half, wrong, **settings
    )
    assert macro_f1(pd.array(truth).to_numpy(), pd.array(right).to_numpy()) == 1.0


@pytest.fixture
def pretend_predictions(splits, tmp_path):
    """Made-up answers for every model. They are not real results."""
    test, final = splits["test"], load_config("configs/final.yaml")
    for number, (split, name) in enumerate(expected_files(final)):
        labels = ((test["label"] + (test.index % (number + 3) == 0)) % 3).tolist()
        save_predictions(tmp_path / split / f"{name}.csv", test, labels)
    return final, load_config("configs/scoring.yaml") | {
        "resamples": 5,
        "predictions": str(tmp_path),
    }


def test_the_report_needs_every_model(splits, pretend_predictions, tmp_path):
    final, scoring = pretend_predictions
    (tmp_path / "test" / "gemini-few-shot-24.csv").unlink()
    with pytest.raises(SystemExit, match="test/gemini-few-shot-24"):
        build_report(splits, final, scoring)


def test_the_report_has_every_part(splits, pretend_predictions):
    report = build_report(splits, *pretend_predictions)
    for part in ["Main comparison", "Other comparisons", "Spelling test", "common Hindi word"]:
        assert part in report
    assert "2,970 tweets" in report
    for model in ["baseline", "hing-roberta-seed42", "qwen-lora-seed44", "gemini-zero-shot-short"]:
        assert f"| {model} |" in report
