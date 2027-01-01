"""Draw the README's charts and fill in its tables, all from saved results.

uv run python -m mizaaj.readme
"""

import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from mizaaj.data import LABELS, load_config, load_splits
from mizaaj.report import markdown_table
from mizaaj.runs import best_run, read_runs
from mizaaj.score import load_predictions
from mizaaj.scoring import average_interval, score

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

PICTURES = Path("assets/readme")
INK, QUIET, GREY, OURS, OTHER = "#221c3e", "#5d567c", "#b9b4d3", "#008c7a", "#d1483a"
SHADES = LinearSegmentedColormap.from_list("teal", ["#f1f8f7", OURS])

matplotlib.rcParams.update(
    {
        "font.family": "DejaVu Sans",  # comes with matplotlib, so it looks the same everywhere
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": QUIET,
        "axes.edgecolor": GREY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": QUIET,
        "ytick.color": INK,
        "svg.hashsalt": "mizaaj",  # the same data always gives the same file
    }
)


def save(figure, name: str) -> None:
    PICTURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        PICTURES / f"{name}.svg", bbox_inches="tight", pad_inches=0.2, metadata={"Date": None}
    )
    plt.close(figure)


def load_models(test: pd.DataFrame, scoring: dict, ship: dict) -> dict[str, list[np.ndarray]]:
    """Test answers of each model, best known name first. Several seeds stay together."""
    folder, small = Path(scoring["predictions"]) / "test", Path(ship["results"])
    chosen = json.loads((small / "version.json").read_text())["chosen"]
    files = {
        "hing-roberta, average of 3 runs": sorted(folder.glob("hing-roberta-seed*.csv")),
        "hing-roberta, published run": [folder / f"hing-roberta-seed{ship['seed']}.csv"],
        "hing-roberta, small version": [small / f"test-{chosen}.csv"],
        "Gemini, 24 examples": [folder / "gemini-few-shot-24.csv"],
        "Gemini, short prompt": [folder / "gemini-zero-shot-short.csv"],
        "Qwen with LoRA, average of 3 runs": sorted(folder.glob("qwen-lora-seed*.csv")),
        "Simple baseline": [folder / "baseline.csv"],
    }
    return {name: [load_predictions(f, test) for f in found] for name, found in files.items()}


def measure(truth: np.ndarray, models: dict, settings: dict) -> pd.DataFrame:
    rows = {}
    for name, group in models.items():
        scores = [score(truth, guess) for guess in group]
        low, high = average_interval(truth, group, **settings)
        per_label = np.mean([result["f1"] for result in scores], axis=0)
        f1 = np.mean([result["macro_f1"] for result in scores])
        rows[name] = [f1, low, high, *per_label]
    return pd.DataFrame.from_dict(rows, orient="index", columns=["f1", "low", "high", *LABELS])


def draw_results(table: pd.DataFrame) -> None:
    figure, axes = plt.subplots(figsize=(9, 3.9))
    for place, (name, row) in enumerate(table.iloc[::-1].iterrows()):
        colour = OURS if name.startswith("hing") else QUIET
        axes.plot([row["low"], row["high"]], [place] * 2, color=colour, lw=2, alpha=0.55)
        axes.plot(row["f1"], place, "o", color=colour, ms=9, mec="white", mew=1.5)
        axes.text(0.768, place, f"{row['f1']:.3f}", va="center", fontweight="bold")
    axes.set_yticks(range(len(table)), table.index[::-1])
    axes.set_xlim(0.66, 0.765)
    axes.set_xlabel(
        "Macro F1 on the test tweets. Lines show 95% intervals. The axis starts at 0.66."
    )
    axes.grid(axis="x", color="#ececf4")
    axes.set_axisbelow(True)
    axes.tick_params(length=0)
    axes.spines["left"].set_visible(False)
    save(figure, "results")


def draw_confusion(truth: np.ndarray, models: dict) -> None:
    names = ["hing-roberta, published run", "Gemini, 24 examples"]
    figure, panels = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
    for axes, name in zip(panels, names, strict=True):
        counts = np.array(score(truth, models[name][0])["confusion"])[:, :3]
        shares = counts / np.bincount(truth)[:, None]
        axes.imshow(shares, cmap=SHADES, vmin=0, vmax=1)
        for (i, j), share in np.ndenumerate(shares):
            colour = "white" if share > 0.7 else INK
            axes.text(j, i, f"{share:.0%}", ha="center", va="center", color=colour, fontsize=13)
        axes.set_xticks(range(3), LABELS)
        axes.set_yticks(range(3), LABELS)
        axes.set_xticks(np.arange(0.5, 2), minor=True)
        axes.set_yticks(np.arange(0.5, 2), minor=True)
        axes.grid(which="minor", color="white", lw=3)
        axes.tick_params(which="both", length=0)
        axes.spines[:].set_visible(False)
        axes.set_title(name, fontsize=12, pad=10)
        axes.set_xlabel("The model said")
    panels[0].set_ylabel("The true label")
    save(figure, "confusion")


def draw_training(runs: list[dict]) -> None:
    """Validation score after each pass over the training tweets, for the chosen settings."""
    figure, axes = plt.subplots(figsize=(9, 3.6))
    labels = {"hing-roberta": OURS, "qwen-lora": OTHER}
    names = {"hing-roberta": "hing-roberta", "qwen-lora": "Qwen with LoRA"}
    for model, colour in labels.items():
        settings = best_run(runs, model)["settings"]
        chosen = [
            run
            for run in runs
            if run["model"] == model and run["status"] == "ok" and run["settings"] == settings
        ]
        for run in chosen:
            history = run["macro_f1_by_epoch"]
            axes.plot(range(1, len(history) + 1), history, color=colour, lw=2, marker="o", ms=6)
        ends = np.mean([run["macro_f1_by_epoch"][-1] for run in chosen])
        axes.text(4.1, ends, names[model], va="center", fontweight="bold")
    axes.set_xticks(range(1, 5))
    axes.set_xlim(0.85, 4.95)
    axes.set_xlabel("Passes over the training tweets. One line for each of 3 runs.")
    axes.set_ylabel("Validation macro F1")
    axes.grid(axis="y", color="#ececf4")
    axes.tick_params(length=0)
    save(figure, "training")


def draw_causes(causes: pd.Series) -> None:
    figure, axes = plt.subplots(figsize=(9, 3))
    causes = causes[::-1]
    bars = axes.barh(causes.index, causes, color=OURS, height=0.55)
    axes.bar_label(bars, padding=6, fontweight="bold", color=INK)
    axes.set_xticks([])
    axes.tick_params(length=0)
    axes.spines["bottom"].set_visible(False)
    save(figure, "mistakes")


def replace_part(text: str, name: str, new: str) -> str:
    """Put `new` between <!-- name --> and <!-- /name -->."""
    pattern = rf"(<!-- {name} -->).*?(<!-- /{name} -->)"
    text, found = re.subn(pattern, lambda m: f"{m[1]}\n{new}\n{m[2]}", text, flags=re.S)
    if found != 1:
        raise ValueError(f"Expected one part called {name}, found {found}")
    return text


def main() -> None:
    scoring, ship = load_config("configs/scoring.yaml"), load_config("configs/ship.yaml")
    final, results = load_config("configs/final.yaml"), Path(ship["results"])
    test = load_splits(load_config("configs/data.yaml"))["test"]
    truth = test["label"].to_numpy()
    models = load_models(test, scoring, ship)
    table = measure(truth, models, {"resamples": scoring["resamples"], "seed": scoring["seed"]})

    draw_results(table)
    draw_confusion(truth, models)
    draw_training(read_runs(scoring["runs"]))
    draw_causes(pd.read_csv(final["errors"]["labels"])["cause"].value_counts())

    header = ["Model", "Macro F1", "95% interval", *(f"F1 {label}" for label in LABELS)]
    rows = [
        [name, f"**{r['f1']:.3f}**", f"{r['low']:.3f} to {r['high']:.3f}"]
        + [f"{r[label]:.3f}" for label in LABELS]
        for name, r in table.iterrows()
    ]
    version = json.loads((results / "version.json").read_text())
    summary = json.loads((results / "summary.json").read_text())
    full, small = (f"{version[f'{x}_bytes'] / 1e6:,.0f} MB" for x in ("original", "small"))
    fee = f"${summary['gemini_cost_grouped']:.2f} to ${summary['gemini_cost_single']:.2f}"
    speed = [
        ["Size", full, f"**{small}**", "runs at Google"],
        ["Typical time for one comment"]
        + [f"{summary['original_ms']:.1f} ms", f"**{summary['small_ms']:.1f} ms**"]
        + [f"{summary['gemini_ms']:,.0f} ms"],
        ["Fee for 1,000 comments", "none", "none", fee],
    ]
    page = Path("README.md").read_text(encoding="utf-8")
    page = replace_part(page, "results", markdown_table(header, rows))
    titles = ["", "hing-roberta", "Small version", "Gemini, 24 examples"]
    page = replace_part(page, "speed", markdown_table(titles, speed))
    Path("README.md").write_text(page, encoding="utf-8")
    print(f"Updated README.md and the charts in {PICTURES}")


if __name__ == "__main__":
    main()
