"""Prepare the model and the demo for Hugging Face, and upload them.

uv run python -m mizaaj.publish path/to/trained-model --user your-name            # only prepares
uv run python -m mizaaj.publish path/to/trained-model --user your-name --local    # to try the demo
uv run python -m mizaaj.publish path/to/trained-model --user your-name --upload   # makes it public
"""

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from mizaaj.data import LABELS, load_config, load_splits
from mizaaj.onnx_model import OnnxModel
from mizaaj.runs import best_run, read_runs
from mizaaj.score import load_predictions
from mizaaj.scoring import macro_f1, score
from mizaaj.spelling import respell_all

GITHUB = "https://github.com/aaryan-codes56/hinglish-sentiment-model"
MODEL_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json"]


def fill(text: str, values: dict) -> str:
    """Replace {name} by its value. Other braces, as in CSS or JavaScript, stay as they are."""
    return re.sub(r"\{(\w+)\}", lambda m: str(values.get(m[1], m[0])), text)


def facts(ship: dict, final: dict, scoring: dict, user: str, local: bool) -> dict:
    """Every number shown in the model card and the demo, from saved files."""
    config = load_config(ship["trained"])
    test = load_splits(load_config("configs/data.yaml"))["test"]
    folder, results = Path(scoring["predictions"]) / "test", Path(ship["results"])
    version = json.loads((results / "version.json").read_text())
    gemini = f"gemini-{final['gemini']['test-respelled'][0]}"
    files = {
        "full": folder / f"{final['published']}.csv",
        "small": results / f"test-{version['chosen']}.csv",
        "gemini": folder / f"{gemini}.csv",
        "baseline": folder / "baseline.csv",
        "common": folder / "most-common-label.csv",
    }
    scores = {name: score(test["label"], load_predictions(f, test)) for name, f in files.items()}
    qwen = [
        macro_f1(test["label"].to_numpy(), load_predictions(file, test))
        for file in sorted(folder.glob("qwen-lora-seed*.csv"))
    ]
    summary = json.loads((results / "summary.json").read_text())
    causes = pd.read_csv(final["errors"]["labels"])["cause"].value_counts()

    # How often another spelling changed the published model's answer.
    other = respell_all(test, final["spellings"], final["seed"])
    changed = (other["text"] != test["text"]).to_numpy()
    respelled = load_predictions(folder.parent / "test-respelled" / files["full"].name, test)
    flips = (respelled != load_predictions(files["full"], test))[changed].mean()

    name = f"{user}/{ship['repo_name']}"
    return {
        **{f"{model}_f1": f"{result['macro_f1']:.3f}" for model, result in scores.items()},
        "accuracy": f"{scores['small']['accuracy']:.0%}",
        "tweets": f"{len(test):,}",
        "qwen_f1": f"{np.mean(qwen):.3f}",
        "small_mb": round(version["small_bytes"] / 1e6),
        "full_mb": f"{version['original_bytes'] / 1e6:,.0f}",
        "small_share": f"{version['small_bytes'] / version['original_bytes']:.3f}",
        "small_ms": f"{summary['small_ms']:.0f}",
        "gemini_ms": f"{summary['gemini_ms']:,.0f}",
        "cost_single": f"{summary['gemini_cost_single']:.2f}",
        "cost_grouped": f"{summary['gemini_cost_grouped']:.2f}",
        "price_date": ship["price"]["checked"],
        "respelled": f"{changed.sum():,}",
        "flips": f"{flips:.1%}",
        **{re.sub(r"\W+", "_", f"cause {cause}"): count for cause, count in causes.items()},
        "chosen": version["chosen"],
        "model_id": "mizaaj" if local else name,
        "local": str(local).lower(),
        "space_url": f"https://huggingface.co/spaces/{name}",
        "github": GITHUB,
        "learning_rate": best_run(read_runs(scoring["runs"]), config["name"])["settings"][
            "learning_rate"
        ],
        "batch_size": config["batch_size"],
        "seed": ship["seed"],
    }


def saved_answers(model: OnnxModel, texts: list[str]) -> str:
    """The small version's answers to the example sentences, as JSON for the demo."""
    answers = []
    for text in texts:
        shares = torch.softmax(torch.from_numpy(model.scores(text)), dim=0).tolist()
        scores = {label: round(share, 4) for label, share in zip(LABELS, shares, strict=True)}
        answers.append({"text": text, "scores": scores})
    return json.dumps(answers, indent=2)


def prepare(trained: Path, small: Path, values: dict, target: Path) -> tuple[Path, Path]:
    """Build the two folders exactly as they will be uploaded."""
    shutil.rmtree(target, ignore_errors=True)
    model, space = target / "model", target / "space"
    (model / "onnx").mkdir(parents=True)
    for name in [*MODEL_FILES, "model.safetensors"]:
        (model / name).hardlink_to(trained / name)  # no second copy of 1 GB
    (model / "onnx" / "model_quantized.onnx").hardlink_to(small)
    card = Path("docs/model_card.md").read_text(encoding="utf-8")
    (model / "README.md").write_text(fill(card, values), encoding="utf-8")

    space.mkdir()
    for file in Path("space").iterdir():
        if file.suffix in {".html", ".js", ".md", ".css"}:
            page = fill(file.read_text(encoding="utf-8"), values | {"size": values["small_mb"]})
            (space / file.name).write_text(page, encoding="utf-8")
        else:
            shutil.copy(file, space)
    return model, space


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trained", type=Path, help="the folder of the trained model")
    parser.add_argument("--user", required=True, help="your Hugging Face user name")
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--local", action="store_true", help="the demo uses the model on this disk")
    what.add_argument("--upload", action="store_true", help="publish both on Hugging Face")
    options = parser.parse_args()

    ship, final = load_config("configs/ship.yaml"), load_config("configs/final.yaml")
    values = facts(ship, final, load_config("configs/scoring.yaml"), options.user, options.local)
    small = (Path(ship["folder"]) / f"{values['chosen']}.onnx").resolve()
    length = load_config(ship["trained"])["max_length"]
    reader = OnnxModel(small, AutoTokenizer.from_pretrained(options.trained), length)
    values["examples"] = saved_answers(reader, ship["examples"])
    target = Path("outputs/publish-local" if options.local else "outputs/publish")
    model, space = prepare(options.trained.resolve(), small, values, target)
    if options.local:
        (space / "models").mkdir()
        (space / "models" / values["model_id"]).symlink_to(model.resolve())
        print(f"Run: python3 -m http.server 8000 --directory {space}")
    print(f"Prepared {model} and {space}")
    if options.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        for folder, kind, extra in [
            (model, "model", {}),
            (space, "space", {"space_sdk": "static"}),
        ]:
            name = f"{options.user}/{ship['repo_name']}"
            url = api.create_repo(name, repo_type=kind, exist_ok=True, **extra)
            api.upload_folder(repo_id=name, repo_type=kind, folder_path=folder)
            print(f"Published {url}")


if __name__ == "__main__":
    main()
