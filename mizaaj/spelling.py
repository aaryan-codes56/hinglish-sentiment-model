"""Rewrite tweets with other common spellings of the same words, such as acha and accha."""

import random
import re
from collections.abc import Collection

import pandas as pd

# Whole words in English letters. Names (@user), hashtags and parts of words are left alone.
WORD = re.compile(r"(?<![\w@#])[A-Za-z]+(?!\w)")


def respell(text: str, groups: list[list[str]], seed: int) -> str:
    """Replace every word found in `groups` with a random other spelling from its group."""
    others = {word: [w for w in group if w != word] for group in groups for word in group}
    choose = random.Random(f"{seed} {text}")  # depends only on this tweet, not on its neighbours

    def swap(match: re.Match) -> str:
        word = match[0]
        if word.lower() not in others:
            return word
        new = choose.choice(others[word.lower()])
        if word.isupper() and len(word) > 1:
            return new.upper()
        return new.capitalize() if word[0].isupper() else new

    return WORD.sub(swap, text)


def respell_all(frame: pd.DataFrame, groups: list[list[str]], seed: int) -> pd.DataFrame:
    return frame.assign(text=[respell(text, groups, seed) for text in frame["text"]])


def has_word_from(text: str, words: Collection[str]) -> bool:
    return any(word in words for word in re.findall(r"[a-z]+", text.lower()))
