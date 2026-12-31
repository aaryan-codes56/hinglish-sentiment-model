"""Find texts that appear, exactly or nearly, in more than one split."""

from collections.abc import Callable

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from mizaaj.text import strip_masks


def shared_texts(a: pd.DataFrame, b: pd.DataFrame, key: Callable[[str], str] = str) -> set[str]:
    """Texts found in both frames, compared after applying `key`."""
    return set(a["text"].map(key)) & set(b["text"].map(key))


def near_copies(
    source: pd.DataFrame, target: pd.DataFrame, ngram: int, threshold: float
) -> pd.DataFrame:
    """Pairs of rows whose texts share most of their character pieces.

    Each text becomes the set of its `ngram`-character pieces. Similarity is the cosine
    of two sets: shared pieces / sqrt(pieces in one * pieces in the other), from 0 to 1.
    """
    vectorizer = CountVectorizer(
        analyzer="char",
        ngram_range=(ngram, ngram),
        binary=True,
        preprocessor=lambda text: strip_masks(text).lower(),
    )
    vectorizer.fit(pd.concat([source["text"], target["text"]]))
    a, b = (normalize(vectorizer.transform(frame["text"])).tocsr() for frame in (source, target))
    similarity = (a @ b.T).tocoo()
    pairs = pd.DataFrame(
        {
            "source": source.index[similarity.row],
            "target": target.index[similarity.col],
            "similarity": similarity.data,
        }
    )
    pairs = pairs[pairs["similarity"] >= threshold]
    return pairs.sort_values(["source", "target"], ignore_index=True)


def without_near_copies(
    train: pd.DataFrame, held_out: list[pd.DataFrame], ngram: int, threshold: float
) -> pd.DataFrame:
    """Drop training rows that nearly match a held-out row. Held-out data is never changed."""
    matched = {
        row for other in held_out for row in near_copies(train, other, ngram, threshold)["source"]
    }
    return train.drop(index=list(matched))
