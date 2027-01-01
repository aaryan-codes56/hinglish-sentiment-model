import pandas as pd
import pytest

from mizaaj.errors import label_mistakes, pick_mistakes, read_causes, summary

CAUSES = ["sarcasm", "other"]
TWEETS = pd.DataFrame({"text": list("abcdef"), "label": [0, 1, 2, 0, 1, 2]})
GUESSES = [0, 2, 1, 1, 1, 0]  # rows 1, 2, 3 and 5 are wrong


def test_only_mistakes_are_picked_and_the_pick_is_repeatable():
    picked = pick_mistakes(TWEETS, GUESSES, 3, seed=1)
    assert len(picked) == 3 and set(picked.index) <= {1, 2, 3, 5}
    assert picked.loc[picked.index[0], "guess"] == GUESSES[picked.index[0]]
    assert picked.index.equals(pick_mistakes(TWEETS, GUESSES, 3, seed=1).index)
    assert len(pick_mistakes(TWEETS, GUESSES, 100, seed=1)) == 4


def label(path, answers):
    typed = iter(answers)
    label_mistakes(pick_mistakes(TWEETS, GUESSES, 4, 1), CAUSES, path, lambda _: next(typed))
    return read_causes(path)


def test_labels_are_saved_at_once_and_continue_after_quitting(tmp_path):
    path, rows = tmp_path / "causes.csv", pick_mistakes(TWEETS, GUESSES, 4, 1).index.tolist()
    assert label(path, ["1", "q"]) == {rows[0]: "sarcasm"}
    assert label(path, ["2", "9", "", "1", "2"]) == dict(
        zip(rows, ["sarcasm", "other", "sarcasm", "other"], strict=True)
    )
    assert path.read_text(encoding="utf-8").splitlines()[0] == "row,cause"


def test_back_removes_the_last_label(tmp_path):
    path, rows = tmp_path / "causes.csv", pick_mistakes(TWEETS, GUESSES, 4, 1).index.tolist()
    assert label(path, ["1", "b", "2", "q"]) == {rows[0]: "other"}
    assert label(path, ["b", "b", "q"]) == {}


def test_summary_counts_the_causes_and_says_when_it_is_unfinished():
    mistakes = pick_mistakes(TWEETS, GUESSES, 4, 1)
    rows = mistakes.index.tolist()
    text = summary("m", 4, mistakes, dict.fromkeys(rows[:3], "sarcasm"), CAUSES)
    assert "3 of 4" in text and "| sarcasm | 3 | 100.0% |" in text
    with pytest.raises(ValueError, match="not in the sample"):
        summary("m", 4, mistakes, {0: "sarcasm"}, CAUSES)
