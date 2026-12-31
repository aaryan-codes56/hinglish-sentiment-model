"""Small text helpers used to compare tweets."""

import re

# Placeholders the dataset authors put in place of names, links, addresses and numbers.
MASKS = re.compile(r"@USER\b|\b(?:HTTPURL|ADDRESS|NUMBER)\b")


def strip_masks(text: str) -> str:
    """Remove the placeholders and collapse repeated spaces."""
    return " ".join(MASKS.sub(" ", text).split())


def normalize_text(text: str) -> str:
    """Reduce a tweet to the form used to decide whether two tweets are the same.

    YOUR PIECE FOR MILESTONE 1. Two tweets that differ only in capitals, spaces,
    punctuation, emojis, masks or a leading "RT" must give the same result.
    The examples in tests/test_text.py are the specification.

    Steps:
      1. remove the masks (strip_masks above)
      2. drop "RT" if it is the first word
      3. make it lower case
      4. keep only letters, digits and Hindi vowel signs

    Hint for step 4: unicodedata.category(ch) starts with "L" for letters, "N" for
    numbers and "M" for marks such as Hindi vowel signs. One emoji-related mark, the
    variation selector U+FE0F, is also an "M", so think about whether to keep it.
    """
    raise NotImplementedError
