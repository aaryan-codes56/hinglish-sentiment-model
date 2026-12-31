import pytest

from mizaaj.text import normalize_text, strip_masks


def test_strip_masks_removes_placeholders_and_extra_spaces():
    assert strip_masks("@USER  kya baat hai HTTPURL") == "kya baat hai"


def test_strip_masks_keeps_ordinary_words_that_contain_a_placeholder():
    assert strip_masks("PHONENUMBERS do") == "PHONENUMBERS do"


# ---- Your piece: these are skipped until you write normalize_text(). ----


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Kya BAAT hai", "kyabaathai"),
        ("kya baat hai!!! 😂", "kyabaathai"),
        ("@USER kya baat hai HTTPURL", "kyabaathai"),
        ("RT @USER kya baat hai", "kyabaathai"),
        ("smart RT karo", "smartrtkaro"),  # only a leading RT is dropped
        ("rtyu theek hai", "rtyutheekhai"),  # RT must be a whole word
        ("2019 mein", "2019mein"),
        ("की", "की"),  # Hindi vowel signs matter: की is not का
        ("😂😂", ""),
    ],
)
def test_normalize_text(text, expected):
    try:
        result = normalize_text(text)
    except NotImplementedError:
        pytest.skip("normalize_text() is not written yet")
    assert result == expected
