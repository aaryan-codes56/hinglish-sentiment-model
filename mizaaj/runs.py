"""A log with one line per training run, including failed ones."""

import json
from datetime import UTC, datetime
from pathlib import Path


def record_run(path: str | Path, **fields) -> None:
    entry = {"time": datetime.now(UTC).isoformat(timespec="seconds"), **fields}
    with open(path, "a", encoding="utf-8") as log:
        log.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_runs(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def best_run(runs: list[dict], model: str) -> dict:
    """The successful run of `model` with the highest validation macro F1."""
    finished = [run for run in runs if run["model"] == model and run["status"] == "ok"]
    return max(finished, key=lambda run: run["macro_f1"])
