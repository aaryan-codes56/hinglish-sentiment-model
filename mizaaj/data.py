"""Load the settings and the dataset."""

from pathlib import Path

import pandas as pd
import yaml
from datasets import load_dataset

SPLITS = ["train", "validation", "test"]
LABELS = ["negative", "neutral", "positive"]  # position in the list = label number


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_splits(config: dict) -> dict[str, pd.DataFrame]:
    """Download the pinned dataset version. Each split has `text` and `label` columns."""
    dataset = load_dataset(config["dataset"], revision=config["revision"])
    return {name: dataset[name].to_pandas()[["text", "label"]] for name in SPLITS}
