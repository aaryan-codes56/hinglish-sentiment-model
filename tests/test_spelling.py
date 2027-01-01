import pandas as pd
import pytest

from mizaaj.data import load_config
from mizaaj.spelling import has_word_from, respell, respell_all

GROUPS = [["acha", "accha", "achha"], ["hai", "h"]]


def test_only_listed_words_change_and_always_to_another_spelling_of_the_same_word():
    for seed in range(20):
        words = respell("yeh acha gaana hai", GROUPS, seed).split()
        assert (words[0], words[2], words[3]) == ("yeh", "gaana", "h")
        assert words[1] in ("accha", "achha")


def test_capitals_punctuation_and_spacing_are_kept():
    assert respell("Hai!  (HAI) hai.", [["hai", "hei"]], 1) == "Hei!  (HEI) hei."


@pytest.mark.parametrize("text", ["@hai", "#hai", "hai_ram", "chhai", "hai2", "हाइ"])
def test_names_hashtags_and_parts_of_words_are_left_alone(text):
    assert respell(text, GROUPS, 1) == text


def test_the_result_does_not_depend_on_the_other_tweets():
    frame = pd.DataFrame({"text": ["acha hai", "kuch aur", "acha"], "label": [2, 1, 2]})
    changed = respell_all(frame, GROUPS, 7)
    assert changed["label"].equals(frame["label"]) and changed.index.equals(frame.index)
    assert changed["text"][1] == "kuch aur"
    assert respell_all(frame.tail(1), GROUPS, 7)["text"].tolist() == [changed["text"][2]]


def test_the_real_list_has_no_repeats_and_every_spelling_is_common_in_training(splits):
    groups = load_config("configs/final.yaml")["spellings"]
    spellings = [word for group in groups for word in group]
    assert len(spellings) == len(set(spellings))
    tweets = [set(text.lower().split()) for text in splits["train"]["text"]]
    rare = [word for word in spellings if sum(word in tweet for tweet in tweets) < 20]
    assert rare == []


def test_has_word_from_ignores_capitals_and_looks_at_whole_words():
    assert has_word_from("Modi HAI hero", {"hai"})
    assert not has_word_from("chai time", {"hai"})
