"""The final test. Each model answers the test tweets once, and the answers are saved.

uv run python -m mizaaj.final baseline                     # on a laptop
python -m mizaaj.final trained --models /kaggle/input      # needs a GPU and the trained models
uv run --env-file .env python -m mizaaj.final gemini       # can be stopped and started again

Scores are only calculated at the end, by mizaaj.final_report.
"""

import argparse
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from mizaaj.baseline import build_model, majority_label
from mizaaj.data import load_config, load_splits
from mizaaj.gemini import StopForNow, build_system, classify, open_gemini, pick_examples
from mizaaj.leakage import without_near_copies
from mizaaj.runs import best_run, read_runs, record_run
from mizaaj.score import load_predictions, save_predictions
from mizaaj.spelling import respell_all


def predict_once(
    path: str | Path, frame: pd.DataFrame, predict: Callable[[pd.DataFrame], list[int]]
) -> None:
    """Save a model's answers, unless it has already answered."""
    if Path(path).exists():
        print(f"Already finished: {path}")
        return
    save_predictions(path, frame, predict(frame))
    print(f"Saved {path}")


def check_same_answers(name: str, before, now, minimum: float) -> float:
    """Stop if a loaded model does not repeat the validation answers it gave after training."""
    same = float(np.mean(np.asarray(before) == np.asarray(now)))
    if same < minimum:
        raise SystemExit(f"{name}: only {same:.1%} of its validation answers are the same.")
    return same


def find_model(folder: str | Path, name: str) -> Path:
    found = [path for path in Path(folder).rglob(name) if path.is_dir()]
    if len(found) != 1:
        raise SystemExit(f"Found {len(found)} folders called {name} in {folder}. Expected 1.")
    return found[0]


def predict_trained(config: dict, folder: Path, frame: pd.DataFrame) -> list[int]:
    """Answers from a saved model, calculated the same way as during training."""
    from transformers import Trainer

    from mizaaj.finetune import load_trained, tokenize, training_arguments

    model, tokenizer = load_trained(config, folder)
    tweets = tokenize(frame, tokenizer, config["max_length"])
    with tempfile.TemporaryDirectory() as scratch:
        arguments = training_arguments(config, {"learning_rate": 0.0}, 0, Path(scratch))
        trainer = Trainer(model, arguments, eval_dataset=tweets, processing_class=tokenizer)
        return trainer.predict(tweets).predictions.argmax(axis=1).tolist()


def run_baseline(splits: dict, train: pd.DataFrame, sets: dict, final: dict, scoring: dict) -> None:
    config, folder = load_config("configs/baseline.yaml"), Path(scoring["predictions"])
    settings = best_run(read_runs(scoring["runs"]), config["name"])["settings"]
    model = build_model(config, **settings).fit(train["text"], train["label"])
    saved = load_predictions(folder / "validation" / "baseline.csv", splits["validation"])
    again = model.predict(splits["validation"]["text"])
    same = check_same_answers("baseline", saved, again, final["same_validation_answers"])
    record_run(final["checks"], model="baseline", same_validation_answers=same)
    for name, frame in sets.items():
        predict_once(folder / name / "baseline.csv", frame, lambda f: model.predict(f["text"]))
    always = majority_label(train)
    predict_once(
        folder / "test" / "most-common-label.csv", sets["test"], lambda f: [always] * len(f)
    )


def run_trained(splits: dict, sets: dict, final: dict, scoring: dict, models: str) -> None:
    from mizaaj.finetune import device_name, run_name

    folder, found = Path(scoring["predictions"]), []
    for file in final["trained"]:
        config = load_config(file)
        settings = best_run(read_runs(scoring["runs"]), config["name"])["settings"]
        for seed in config["seeds"]:
            path = find_model(models, run_name(config["name"], settings, seed))
            found.append((config, f"{config['name']}-seed{seed}", path))
    for config, name, path in found:  # all models were found, so the work can start
        start = time.perf_counter()
        saved = load_predictions(folder / "validation" / f"{name}.csv", splits["validation"])
        again = predict_trained(config, path, splits["validation"])
        same = check_same_answers(name, saved, again, final["same_validation_answers"])
        for split, frame in sets.items():
            predict_once(
                folder / split / f"{name}.csv",
                frame,
                lambda f, c=config, p=path: predict_trained(c, p, f),
            )
        seconds = round(time.perf_counter() - start, 1)
        check = {"same_validation_answers": same, "device": device_name(), "seconds": seconds}
        record_run(final["checks"], model=name, **check)
        print(f"{name}: {check}")


def run_gemini(train: pd.DataFrame, sets: dict, final: dict, scoring: dict) -> None:
    config = load_config("configs/gemini.yaml")
    gemini, folder = open_gemini(config), Path(scoring["predictions"])
    try:
        for split, prompts in final["gemini"].items():
            for name in prompts:
                prompt = config["prompts"][name]
                examples = pick_examples(train, prompt["examples_per_label"], config["seed"])
                system = build_system(config["instructions"][prompt["instruction"]], examples)
                predict_once(
                    folder / split / f"gemini-{name}.csv",
                    sets[split],
                    lambda f, s=system: classify(gemini, s, f, config["tweets_per_request"]),
                )
    except StopForNow as reason:
        print(f"{reason}\nEvery reply so far is saved. Run the same command later.")
    print(f"Requests used today: {gemini.used_today()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["baseline", "trained", "gemini"])
    parser.add_argument("--models", default="outputs/models", help="where the trained models are")
    options = parser.parse_args()

    final, scoring = load_config("configs/final.yaml"), load_config("configs/scoring.yaml")
    data_config = load_config("configs/data.yaml")
    splits = load_splits(data_config)
    held_out = [splits["validation"], splits["test"]]
    train = without_near_copies(splits["train"], held_out, **data_config["near_copies"])
    respelled = respell_all(splits["test"], final["spellings"], final["seed"])
    sets = {"test": splits["test"], "test-respelled": respelled}
    if options.model == "baseline":
        run_baseline(splits, train, sets, final, scoring)
    elif options.model == "trained":
        run_trained(splits, sets, final, scoring, options.models)
    else:
        run_gemini(train, sets, final, scoring)


if __name__ == "__main__":
    main()
