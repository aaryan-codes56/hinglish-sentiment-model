"""Model 1: TF-IDF with logistic regression. Run: uv run python -m mizaaj.baseline

TF-IDF turns a tweet into numbers: pieces that are frequent in the tweet but rare elsewhere
get a high value. Logistic regression then learns one weight per piece and label.
"""

import time
from itertools import product
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from mizaaj.data import load_config, load_splits
from mizaaj.leakage import without_near_copies
from mizaaj.runs import record_run
from mizaaj.score import save_predictions
from mizaaj.scoring import macro_f1


def build_model(config: dict, features: str, C: float) -> Pipeline:
    shared = {"min_df": config["min_tweets"], "sublinear_tf": True}
    vectorizers = {
        # The tweets are already split by spaces. The default pattern would drop emojis.
        "word": TfidfVectorizer(
            token_pattern=r"\S+", ngram_range=tuple(config["word_ngrams"]), **shared
        ),
        "char": TfidfVectorizer(
            analyzer="char_wb", ngram_range=tuple(config["char_ngrams"]), **shared
        ),
    }
    chosen = [(name, vectorizers[name]) for name in features.split("+")]
    # scikit-learn now calls this setting alpha, which is 1 / C.
    classifier = LogisticRegression(alpha=1 / C, max_iter=1000, random_state=config["seed"])
    return Pipeline([("features", FeatureUnion(chosen)), ("classifier", classifier)])


def majority_label(train: pd.DataFrame) -> int:
    return int(train["label"].mode()[0])


def top_words(names: list[str], weights: list[list[float]], label: int, count: int) -> list[str]:
    """The `count` words that push the model most strongly toward `label`, strongest first.

    YOUR PIECE FOR MILESTONE 2. `weights[label][i]` is the weight of the word `names[i]`
    for that label; a large positive weight pushes toward it. The example in
    tests/test_baseline.py is the specification.
    """
    raise NotImplementedError


def try_settings(
    config: dict, settings: dict, train: pd.DataFrame, validation: pd.DataFrame
) -> tuple[dict, list[int] | None]:
    """Train once. Returns a log entry and the validation predictions (None if it failed)."""
    run = {"model": config["name"], "settings": settings, "seed": config["seed"]}
    start = time.perf_counter()
    try:
        model = build_model(config, **settings).fit(train["text"], train["label"])
        predictions = model.predict(validation["text"])
    except Exception as error:  # a failed run is logged, not hidden
        return run | {"status": "failed", "error": repr(error)}, None
    result = {
        "status": "ok",
        "macro_f1": macro_f1(validation["label"].to_numpy(), predictions),
        "seconds": round(time.perf_counter() - start, 1),
    }
    return run | result, predictions.tolist()


def main() -> None:
    config, data_config = load_config("configs/baseline.yaml"), load_config("configs/data.yaml")
    scoring = load_config("configs/scoring.yaml")
    splits = load_splits(data_config)
    validation = splits["validation"]
    held_out = [validation, splits["test"]]
    train = without_near_copies(splits["train"], held_out, **data_config["near_copies"])

    search = config["search"]
    grid = [dict(zip(search, values, strict=True)) for values in product(*search.values())]
    outcomes = Parallel(n_jobs=config["parallel_runs"])(
        delayed(try_settings)(config, settings, train, validation) for settings in grid
    )
    for run, _ in outcomes:
        record_run(scoring["runs"], **run)
        print(run)

    finished = [outcome for outcome in outcomes if outcome[1] is not None]
    best, predictions = max(finished, key=lambda outcome: outcome[0]["macro_f1"])
    folder = Path(scoring["predictions"]) / "validation"
    save_predictions(folder / "baseline.csv", validation, predictions)
    always = [majority_label(train)] * len(validation)
    save_predictions(folder / "most-common-label.csv", validation, always)
    print("Best:", best)


if __name__ == "__main__":
    main()
