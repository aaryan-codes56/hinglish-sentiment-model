"""Small text helpers used to compare tweets."""

import re
import unicodedata

# Placeholders the dataset authors put in place of names, links, addresses and numbers.
MASKS = re.compile(r"@USER\b|\b(?:HTTPURL|ADDRESS|NUMBER)\b")


def strip_masks(text: str) -> str:
    """Remove the placeholders and collapse repeated spaces."""
    return " ".join(MASKS.sub(" ", text).split())


def normalize_text(text: str) -> str:
    """Reduce a tweet to the form used to decide whether two tweets are the same.

    Tweets that differ only in capitals, spaces, punctuation, emojis, masks or a leading
    "RT" give the same result.
    """
    words = strip_masks(text).lower().split()
    if words[:1] == ["rt"]:
        words = words[1:]
    return "".join(ch for ch in "".join(words) if is_letter_or_digit(ch))


def is_letter_or_digit(ch: str) -> bool:
    """True for letters, digits and marks such as Hindi vowel signs (की is not का)."""
    # U+FE0F is an invisible mark that belongs to emojis, not to words.
    return unicodedata.category(ch)[0] in "LNM" and ch != "\ufe0f"
