from itertools import combinations

import pandas as pd
import pytest

from mizaaj.leakage import near_copies, shared_texts, without_near_copies
from mizaaj.text import normalize_text

PAIRS = list(combinations(["train", "validation", "test"], 2))


def frame(*texts):
    return pd.DataFrame({"text": texts, "label": [1] * len(texts)})


def test_shared_texts_finds_a_planted_duplicate():
    assert shared_texts(frame("acha hai", "bura hai"), frame("bura hai", "theek")) == {"bura hai"}


def test_shared_texts_compares_with_the_given_key():
    assert shared_texts(frame("ACHA"), frame("acha")) == set()
    assert shared_texts(frame("ACHA"), frame("acha"), key=str.lower) == {"acha"}


def test_near_copies_finds_a_small_edit_and_ignores_unrelated_text():
    source = frame(
        "aaj ka match bahut hi zabardast tha yaar maza aa gaya",
        "mujhe yeh nayi film bilkul pasand nahi aayi",
    )
    target = frame("kal office jaana hai", "aaj ka match bahut hi zabardast tha yaar maza aa gya")
    found = near_copies(source, target, ngram=5, threshold=0.8)
    assert found[["source", "target"]].values.tolist() == [[0, 1]]
    assert 0.8 <= found["similarity"].iloc[0] < 1


def test_near_copies_ignores_masks():
    source, target = (
        frame("@USER @USER @USER HTTPURL acha"),
        frame("@USER @USER @USER HTTPURL bura"),
    )
    assert near_copies(source, target, ngram=3, threshold=0.5).empty


def test_without_near_copies_drops_only_the_matching_training_row():
    copied = "aaj ka match bahut hi zabardast tha yaar maza aa gaya"
    train = frame("mujhe yeh nayi film pasand nahi aayi", copied)
    cleaned = without_near_copies(train, [frame("kal milte hain"), frame(copied)], 5, 0.8)
    assert cleaned["text"].tolist() == ["mujhe yeh nayi film pasand nahi aayi"]


@pytest.mark.parametrize(("a", "b"), PAIRS)
def test_no_exact_text_is_in_two_real_splits(splits, a, b):
    assert shared_texts(splits[a], splits[b]) == set()


@pytest.mark.parametrize(("a", "b"), PAIRS)
def test_no_normalized_text_is_in_two_real_splits(splits, a, b):
    try:
        shared = shared_texts(splits[a], splits[b], key=normalize_text)
    except NotImplementedError:
        pytest.skip("normalize_text() is not written yet")
    assert shared == set()


def test_cleaned_training_data_has_no_near_copy_of_validation_or_test(splits, config):
    settings = config["near_copies"]
    held_out = [splits["validation"], splits["test"]]
    cleaned = without_near_copies(splits["train"], held_out, **settings)
    assert 0 < len(splits["train"]) - len(cleaned) < 100
    for other in held_out:
        assert near_copies(cleaned, other, **settings).empty
