"""Size, score, speed and cost of the published model. Run: uv run python -m mizaaj.ship_report"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mizaaj.data import LABELS, load_config, load_splits
from mizaaj.gemini import Gemini, build_system, pick_examples, requests_for
from mizaaj.leakage import without_near_copies
from mizaaj.report import markdown_table
from mizaaj.score import load_predictions
from mizaaj.scoring import macro_f1, paired_difference
from mizaaj.speed import single_tweets


def softmax(scores: np.ndarray) -> np.ndarray:
    """Turn raw scores into confidences between 0 and 1 that add up to 1 in each row.

    YOUR PIECE FOR MILESTONE 7. `scores` has one row per tweet and one column per label.
    Raise e to the power of every score, then divide each row by its own sum. Very large
    scores must not overflow: what happens if you first subtract the largest score of each
    row? The hand calculation is in tests/test_ship.py.
    """
    raise NotImplementedError


def middle_and_slow(seconds: list[float]) -> tuple[float, float]:
    """The median, and the time that 95% of the answers stay under, in milliseconds."""
    median, slow = np.percentile(seconds, [50, 95])
    return float(median) * 1000, float(slow) * 1000


def cost_per_1000(replies: list[dict], comments: int, price: dict) -> float:
    """US dollars for 1,000 comments. `replies` are the saved replies about `comments` comments."""
    tokens_in = sum(reply["input_tokens"] for reply in replies)
    tokens_out = sum(reply["output_tokens"] + reply["thought_tokens"] for reply in replies)
    dollars = (tokens_in * price["input"] + tokens_out * price["output"]) / 1_000_000
    return dollars / comments * 1000


def saved_replies(gemini: Gemini, system: str, frame: pd.DataFrame, per_request: int) -> list[dict]:
    """The replies Gemini already gave for these tweets. Nothing is sent."""
    texts = requests_for(frame, per_request)
    return [gemini.saved[gemini.key(system, text, 0)] for text in texts]


def confidence_section(path: Path, truth: np.ndarray) -> str:
    saved = pd.read_csv(path)
    right = saved["prediction"].to_numpy() == truth
    try:
        confidence = softmax(saved[LABELS].to_numpy()).max(axis=1)
    except NotImplementedError:
        return "Not written yet."
    return (
        f"On the test tweets, the average confidence is {confidence[right].mean():.0%} when the "
        f"answer is right and {confidence[~right].mean():.0%} when it is wrong."
    )


def browser_section(path: Path, validation: pd.DataFrame, small: np.ndarray, settings: dict) -> str:
    """How close the demo's answers are to those of the same model in Python."""
    saved = pd.read_csv(path)
    rows = validation.index.get_indexer(saved["row"])
    truth, here = validation["label"].to_numpy()[rows], saved["prediction"].to_numpy()
    gap, low, high = paired_difference(truth, here, small[rows], **settings)
    return (
        f"The demo runs the small version in the visitor's browser, which rounds some numbers\n"
        f"differently. We ran {len(saved)} random validation tweets through it once, in Chrome. "
        f"{np.mean(here == small[rows]):.1%} of\nthe answers were the same as in Python. Macro F1 "
        f"changed by {gap:+.3f} (95% interval {low:+.3f} to {high:+.3f})."
    )


def build_report(
    splits: dict, ship: dict, final: dict, scoring: dict, gemini_config: dict
) -> tuple[str, dict]:
    """The report, and the few numbers from it that the demo page shows."""
    results, predictions = Path(ship["results"]), Path(scoring["predictions"])
    facts = json.loads((results / "version.json").read_text())
    speed = json.loads((results / "speed.json").read_text())
    settings = {"resamples": scoring["resamples"], "seed": scoring["seed"]}

    rows = []
    for split in ("validation", "test"):
        frame = splits[split]
        truth = frame["label"].to_numpy()
        full = load_predictions(predictions / split / f"{final['published']}.csv", frame)
        small = load_predictions(results / f"{split}-{facts['chosen']}.csv", frame)
        gap, low, high = paired_difference(truth, small, full, **settings)
        scores = [f"{macro_f1(truth, answers):.3f}" for answers in (full, small)]
        change = [f"{gap:+.3f}", f"{low:+.3f} to {high:+.3f}", f"{np.mean(full == small):.1%}"]
        rows.append([split, *scores, *change])
    header = ["Tweets", "Original", "Small", "Change", "95% interval", "Same answer"]

    validation = splits["validation"]
    answers = load_predictions(results / f"validation-{facts['chosen']}.csv", validation)
    browser = browser_section(results / "browser-validation.csv", validation, answers, settings)

    # Gemini's prompt with the best validation score, on single tweets and in groups.
    name = final["gemini"]["test-respelled"][0]
    prompt, batch = gemini_config["prompts"][name], gemini_config["tweets_per_request"]
    examples = pick_examples(splits["train"], prompt["examples_per_label"], gemini_config["seed"])
    system = build_system(gemini_config["instructions"][prompt["instruction"]], examples)
    asked = f"{gemini_config['model']}|{gemini_config['thinking_level']}"
    gemini = Gemini(None, gemini_config["replies"], asked, 0, 1)  # reads saved replies only
    one_by_one = single_tweets(splits["validation"], gemini_config)
    alone = saved_replies(gemini, system, one_by_one, 1)
    together = saved_replies(gemini, system, splits["test"], batch)

    computer = f"{speed['computer']} CPU"
    times = [
        ["Original (PyTorch)", computer, speed["seconds"]["original"]],
        [f"Small ({facts['chosen']}, ONNX)", computer, speed["seconds"]["small"]],
        [f"Gemini ({name})", "Google's API", [reply["seconds"] for reply in alone]],
    ]
    speed_rows = [
        [model, where, *(f"{value:.1f} ms" for value in middle_and_slow(seconds))]
        for model, where, seconds in times
    ]
    price = ship["price"]
    single = cost_per_1000(alone, len(one_by_one), price)
    grouped = cost_per_1000(together, len(splits["test"]), price)
    costs = [
        [f"Gemini ({name}), 1 per request", f"${single:.3f}"],
        [f"Gemini ({name}), {batch} per request", f"${grouped:.3f}"],
        ["Ours", "No price per comment: it runs on your own computer"],
    ]
    summary = {
        "original_ms": middle_and_slow(speed["seconds"]["original"])[0],
        "small_ms": middle_and_slow(speed["seconds"]["small"])[0],
        "gemini_ms": middle_and_slow([reply["seconds"] for reply in alone])[0],
        "gemini_cost_single": single,
        "gemini_cost_grouped": grouped,
    }
    original, small = facts["original_bytes"] / 1e6, facts["small_bytes"] / 1e6
    report = f"""# Size, speed and cost

Generated by `uv run python -m mizaaj.ship_report`. Do not edit by hand.

## Size and score

The small version stores the weights as 8-bit numbers. It was chosen on validation tweets, then
answered the test tweets once.

- Original: {original:,.0f} MB
- Small: {small:,.0f} MB ({1 - small / original:.0%} smaller)

Macro F1:

{markdown_table(header, rows)}

## In the browser

{browser}

## Speed

One comment at a time, {len(alone)} validation tweets, the same ones for every model.

{markdown_table(["Model", "Where", "Median", "95% are faster than"], speed_rows)}

Gemini's time includes the trip over the internet, from India on the free tier. It counts only
requests that got an answer. Our times do not include any internet trip. They were
measured while the computer was in normal use, so they can vary a little from run to run.

## Cost of 1,000 comments

{markdown_table(["Model", "US dollars"], costs)}

Calculated from the tokens Gemini counted and its paid prices on {price["checked"]}:
${price["input"]:.2f} per million input tokens and ${price["output"]:.2f} per million output tokens.
We used the free tier, so we paid nothing.

## Confidence

{confidence_section(results / f"test-{facts['chosen']}.csv", splits["test"]["label"].to_numpy())}
"""
    return report, summary


def main() -> None:
    ship, final = load_config("configs/ship.yaml"), load_config("configs/final.yaml")
    scoring, data_config = load_config("configs/scoring.yaml"), load_config("configs/data.yaml")
    splits = load_splits(data_config)
    held_out = [splits["validation"], splits["test"]]
    splits["train"] = without_near_copies(splits["train"], held_out, **data_config["near_copies"])
    report, summary = build_report(splits, ship, final, scoring, load_config("configs/gemini.yaml"))
    path = Path(ship["results"]) / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    Path(ship["output"]).write_text(report, encoding="utf-8")
    print(f"Wrote {ship['output']}")


if __name__ == "__main__":
    main()
