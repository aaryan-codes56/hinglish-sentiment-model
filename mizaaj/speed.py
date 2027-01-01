"""Time the published model on this computer's CPU, one comment at a time.

uv run python -m mizaaj.speed path/to/hing-roberta-lr2e-05-seed42

Close other heavy programs first. The times include turning the text into tokens.
"""

import argparse
import json
import os
import platform
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from mizaaj.data import load_config, load_splits
from mizaaj.finetune import load_trained
from mizaaj.gemini import pick_sample
from mizaaj.onnx_model import OnnxModel, torch_scores


def time_each(answer: Callable[[str], object], texts: list[str], warm_up: int) -> list[float]:
    """Seconds for each text. The first `warm_up` texts are answered once before the clock runs."""
    for text in texts[:warm_up]:
        answer(text)
    seconds = []
    for text in texts:
        start = time.perf_counter()
        answer(text)
        seconds.append(round(time.perf_counter() - start, 6))
    return seconds


def single_tweets(validation: pd.DataFrame, gemini: dict) -> pd.DataFrame:
    """The validation tweets that Gemini answered one at a time."""
    sample = pick_sample(validation, gemini["sample_tweets"], gemini["seed"])
    return pick_sample(sample, gemini["single_tweets"], gemini["seed"])


def computer() -> str:
    if platform.system() == "Darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(command, capture_output=True, text=True).stdout.strip()
    return platform.processor() or platform.machine()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trained", help="the folder of the trained model")
    options = parser.parse_args()

    ship, gemini = load_config("configs/ship.yaml"), load_config("configs/gemini.yaml")
    config, results = load_config(ship["trained"]), Path(ship["results"])
    chosen = json.loads((results / "version.json").read_text())["chosen"]
    validation = load_splits(load_config("configs/data.yaml"))["validation"]
    texts = single_tweets(validation, gemini)["text"].tolist()

    model, tokenizer = load_trained(config, options.trained)
    length = config["max_length"]
    seconds = {
        "original": time_each(torch_scores(model, tokenizer, length), texts, ship["warm_up"])
    }
    del model
    small = OnnxModel(Path(ship["folder"]) / f"{chosen}.onnx", tokenizer, length)
    seconds["small"] = time_each(small.scores, texts, ship["warm_up"])
    entry = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "computer": computer(),
        "cores": os.cpu_count(),
        "seconds": seconds,
    }
    (results / "speed.json").write_text(json.dumps(entry) + "\n", encoding="utf-8")
    print(f"Wrote {results / 'speed.json'}. Next: python -m mizaaj.ship_report")


if __name__ == "__main__":
    main()
