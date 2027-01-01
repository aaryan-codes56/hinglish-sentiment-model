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


def test_enter_accepts_the_suggestion_and_a_number_changes_it(tmp_path):
    path, mistakes = tmp_path / "causes.csv", pick_mistakes(TWEETS, GUESSES, 4, 1)
    rows, typed = mistakes.index.tolist(), iter(["", "2", "q"])
    suggested = dict.fromkeys(rows, "sarcasm")
    label_mistakes(mistakes, CAUSES, path, lambda _: next(typed), suggested)
    assert read_causes(path) == {rows[0]: "sarcasm", rows[1]: "other"}


def test_summary_uses_the_persons_choices_only_when_all_are_reviewed():
    mistakes = pick_mistakes(TWEETS, GUESSES, 4, 1)
    rows = mistakes.index.tolist()
    ai = dict(zip(rows, ["sarcasm", "sarcasm", "sarcasm", "other"], strict=True))
    partly = summary("m", 4, mistakes, ai, {rows[3]: "sarcasm"}, CAUSES)
    assert "suggested by an AI assistant" in partly and "A person has reviewed 1 of 4" in partly
    assert "| sarcasm | 3 | 75.0% |" in partly
    full = summary("m", 4, mistakes, ai, dict.fromkeys(rows, "sarcasm"), CAUSES)
    assert "suggested by an AI assistant" in full
    assert "A person reviewed all 4 and made the final choice, which differs for 1" in full
    assert "| sarcasm | 4 | 100.0% |" in full
    with pytest.raises(ValueError, match="not in the sample"):
        summary("m", 4, mistakes, {0: "sarcasm"}, {}, CAUSES)
