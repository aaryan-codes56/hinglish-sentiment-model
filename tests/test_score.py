from pathlib import Path

import pandas as pd
import pytest

from mizaaj.data import load_config
from mizaaj.score import build_results, load_predictions, save_predictions


def test_predictions_survive_saving_and_loading(tmp_path):
    frame = pd.DataFrame({"text": ["a", "b"], "label": [0, 2]})
    save_predictions(tmp_path / "model.csv", frame, [2, 0])
    assert load_predictions(tmp_path / "model.csv", frame).tolist() == [2, 0]


def test_predictions_for_other_tweets_are_rejected(tmp_path):
    frame = pd.DataFrame({"text": ["a", "b", "c"], "label": [0, 1, 2]})
    save_predictions(tmp_path / "model.csv", frame.head(2), [0, 1])
    with pytest.raises(ValueError, match="does not cover"):
        load_predictions(tmp_path / "model.csv", frame)


def test_saved_validation_results_are_exactly_what_the_code_generates(splits):
    saved = Path("results/validation.md").read_text(encoding="utf-8")
    assert saved == build_results("validation", splits, load_config("configs/scoring.yaml"))
