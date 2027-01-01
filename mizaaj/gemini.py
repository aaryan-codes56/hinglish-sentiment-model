"""Model 4: Gemini, asked to label tweets. Only validation tweets are used here.

See how many requests are needed (no key): uv run python -m mizaaj.gemini --plan
Run:                                       uv run --env-file .env python -m mizaaj.gemini

Every reply is saved, so the command can be stopped and started again at any time.
"""

import argparse
import hashlib
import json
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from sklearn.model_selection import train_test_split

from mizaaj.data import LABELS, load_config, load_splits
from mizaaj.leakage import without_near_copies
from mizaaj.report import markdown_table
from mizaaj.runs import read_runs, record_run
from mizaaj.score import load_predictions
from mizaaj.scoring import INVALID, bootstrap_interval, paired_difference, score

# The only shape of reply Gemini is allowed to give.
SCHEMA = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "label": {"type": "string", "enum": LABELS},
                },
                "required": ["id", "label"],
            },
        }
    },
    "required": ["labels"],
}
WAITS = [5, 20, 60]  # seconds before the 2nd, 3rd and 4th attempt
PACIFIC = ZoneInfo("America/Los_Angeles")  # Google's daily limits restart at midnight there


class TemporaryError(Exception):
    """Gemini was busy or a limit was reached. Trying again later can help."""


class StopForNow(Exception):
    """No more requests should be sent today. Everything so far is saved."""


class Gemini:
    """Sends requests, saves every reply, and keeps to the daily and per-minute limits."""

    def __init__(
        self,
        send: Callable[[str, str], dict],
        replies: str | Path,
        settings: str,
        per_day: int,
        per_minute: int,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        wait: Callable[[float], None] = time.sleep,
    ):
        self.send, self.replies, self.settings = send, Path(replies), settings
        self.per_day, self.pause = per_day, 60 / per_minute
        self.now, self.wait = now, wait
        self.log = read_runs(self.replies) if self.replies.exists() else []
        self.saved = {entry["key"]: entry for entry in self.log if entry["status"] == "ok"}
        self.used: set[str] = set()  # the replies this run needed, new or saved

    def key(self, system: str, text: str, repeat: int) -> str:
        parts = [self.settings, json.dumps(SCHEMA), system, text, repeat]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    def used_today(self) -> int:
        """Attempts since midnight in California, including failed ones."""
        today = self.now().astimezone(PACIFIC).date()
        dates = (datetime.fromisoformat(e["time"]).astimezone(PACIFIC).date() for e in self.log)
        return sum(date == today for date in dates)

    def dates_used(self) -> tuple[str, str]:
        """The first and last day (UTC) of the replies this run needed."""
        days = [self.saved[key]["time"][:10] for key in self.used]
        return min(days), max(days)

    def _record(self, **entry) -> dict:
        entry = {"time": self.now().isoformat(timespec="seconds"), **entry}
        self.replies.parent.mkdir(parents=True, exist_ok=True)
        record_run(self.replies, **entry)
        self.log.append(entry)
        return entry

    def ask(self, system: str, text: str, repeat: int = 0) -> dict:
        key = self.key(system, text, repeat)
        self.used.add(key)
        if key in self.saved:
            return self.saved[key]
        for seconds in [*WAITS, None]:
            if self.used_today() >= self.per_day:
                raise StopForNow(f"Reached our limit of {self.per_day} requests for today.")
            try:
                reply = self.send(system, text)
            except TemporaryError as error:
                self._record(key=key, status="failed", error=str(error))
                if seconds is not None:
                    self.wait(seconds)
                continue
            self.saved[key] = self._record(key=key, status="ok", **reply)
            self.wait(self.pause)
            return self.saved[key]
        raise StopForNow("Gemini refused the same request 4 times. Try again later.")


def connect(config: dict) -> Callable[[str, str], dict]:
    """The function that really calls Gemini. It reads the key from GEMINI_API_KEY."""
    from google import genai
    from google.genai import _interactions_errors as errors
    from google.genai import types

    # The library would silently send a failed request up to 5 times. We count attempts ourselves.
    once = types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1), timeout=120_000)
    client = genai.Client(http_options=once)

    def send(system: str, text: str) -> dict:
        start = time.perf_counter()
        try:
            reply = client.interactions.create(
                model=config["model"],
                system_instruction=system,
                input=text,
                response_format={"type": "text", "mime_type": "application/json", "schema": SCHEMA},
                generation_config={"thinking_level": config["thinking_level"]},
                store=False,  # do not keep the request on Google's side for later use
            )
        except errors.APIConnectionError as error:
            raise TemporaryError(repr(error)) from error
        except errors.APIStatusError as error:
            if error.status_code == 429 or error.status_code >= 500:
                raise TemporaryError(f"{error.status_code}: {error}") from error
            raise
        return {
            "text": reply.output_text,
            "finish": reply.status,
            "model": reply.model,
            "seconds": round(time.perf_counter() - start, 3),
            "input_tokens": reply.usage.total_input_tokens,
            "output_tokens": reply.usage.total_output_tokens,
            "thought_tokens": reply.usage.total_thought_tokens,
        }

    return send


def open_gemini(config: dict) -> Gemini:
    """Connect with the key from the environment, and load the replies saved so far."""
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("No GEMINI_API_KEY found. See 'Gemini' in README.md.")
    settings = f"{config['model']}|{config['thinking_level']}"
    limits = config["requests_per_day"], config["requests_per_minute"]
    return Gemini(connect(config), config["replies"], settings, *limits)


def pick_sample(frame: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    """A random sample with the same share of each label as the full split."""
    sample, _ = train_test_split(
        frame, train_size=count, stratify=frame["label"], random_state=seed
    )
    return sample.sort_index()


def pick_examples(train: pd.DataFrame, per_label: int, seed: int) -> pd.DataFrame:
    """Random training tweets, the same number for each label, in mixed order."""
    if per_label == 0:
        return train.head(0)
    return (
        train.groupby("label")
        .sample(per_label, random_state=seed)
        .sample(frac=1, random_state=seed)
    )


def build_system(instruction: str, examples: pd.DataFrame) -> str:
    if examples.empty:
        return instruction
    lines = [
        json.dumps({"text": text, "label": LABELS[label]}, ensure_ascii=False)
        for text, label in zip(examples["text"], examples["label"], strict=True)
    ]
    return "\n".join([instruction, "", "Examples:", *lines])


def requests_for(frame: pd.DataFrame, per_request: int) -> list[str]:
    """The text of each request: numbered tweets, never their true labels."""
    texts = frame["text"].tolist()
    groups = [texts[i : i + per_request] for i in range(0, len(texts), per_request)]
    return [
        json.dumps([{"id": n, "text": t} for n, t in enumerate(group, 1)], ensure_ascii=False)
        for group in groups
    ]


def read_labels(text: str | None, count: int) -> list[int]:
    """Labels for tweets 1 to `count`. A missing, unknown or double answer is INVALID."""
    answers: dict[int, list[str]] = {}
    try:
        for item in json.loads(text or "")["labels"]:
            answers.setdefault(item["id"], []).append(item["label"])
    except (ValueError, KeyError, TypeError):
        return [INVALID] * count
    found = [answers.get(number, []) for number in range(1, count + 1)]
    return [
        LABELS.index(labels[0]) if len(labels) == 1 and labels[0] in LABELS else INVALID
        for labels in found
    ]


def classify(
    gemini: Gemini, system: str, frame: pd.DataFrame, per_request: int, repeat: int = 0
) -> list[int]:
    labels = []
    for text in requests_for(frame, per_request):
        reply = gemini.ask(system, text, repeat)
        labels += read_labels(reply["text"], len(json.loads(text)))
    return labels


def agreement(a: list[int], b: list[int]) -> float:
    """The share of tweets that got the same label in both lists, from 0 to 1.

    YOUR PIECE FOR MILESTONE 5. Raise ValueError if the lists have different lengths.
    The example is in tests/test_gemini.py.
    """
    raise NotImplementedError


def show_agreement(a: list[int], b: list[int]) -> str:
    try:
        return f"{agreement(a, b):.1%}"
    except NotImplementedError:
        return "not written yet"


def run(gemini: Gemini, config: dict, splits: dict[str, pd.DataFrame], scoring: dict) -> str:
    """Try the prompts, check batching and repeatability, and return the report."""
    sample = pick_sample(splits["validation"], config["sample_tweets"], config["seed"])
    truth = sample["label"].to_numpy()
    settings = {"resamples": scoring["resamples"], "seed": scoring["seed"]}
    batch = config["tweets_per_request"]

    systems, answers = {}, {}
    for name, prompt in config["prompts"].items():
        examples = pick_examples(splits["train"], prompt["examples_per_label"], config["seed"])
        systems[name] = build_system(config["instructions"][prompt["instruction"]], examples)
        answers[name] = classify(gemini, systems[name], sample, batch)
    scores = {name: score(truth, labels) for name, labels in answers.items()}
    ranking = sorted(scores, key=lambda name: -scores[name]["macro_f1"])
    best = ranking[0]

    # The same tweets, sent one at a time and 20 at a time.
    part = pick_sample(sample, config["single_tweets"], config["seed"])
    alone = classify(gemini, systems[best], part, per_request=1)
    together = pd.Series(answers[best], index=sample.index)[part.index].tolist()
    part_truth = part["label"].to_numpy()
    gap, low, high = paired_difference(part_truth, together, alone, **settings)
    changed = low > 0 or high < 0

    repeats = [answers[best]] + [
        classify(gemini, systems[best], sample, batch, repeat=number)
        for number in range(1, config["repeats"])
    ]

    def row(name: str, labels) -> list:
        result = score(truth, labels)
        start, end = bootstrap_interval(truth, labels, **settings)
        numbers = [f"{value:.3f}" for value in (result["macro_f1"], *result["f1"])]
        return [name, numbers[0], f"{start:.3f} to {end:.3f}", *numbers[1:], result["invalid"]]

    header = ["Prompt", "Macro F1", "95% interval", *(f"F1 {x}" for x in LABELS), "Invalid"]
    others = []
    for file in sorted(Path(scoring["predictions"], "validation").glob("*.csv")):
        full = pd.Series(
            load_predictions(file, splits["validation"]), index=splits["validation"].index
        )
        others.append(row(file.stem, full[sample.index].to_numpy()))
    others.sort(key=lambda cells: cells[1], reverse=True)

    first, last = gemini.dates_used()
    zero_shot = next(n for n in ranking if config["prompts"][n]["examples_per_label"] == 0)
    few_shot = next(n for n in ranking if config["prompts"][n]["examples_per_label"] > 0)
    verdict = (
        "The interval does not include 0, so batching changes the results. We must not use it."
        if changed
        else "The interval includes 0, so we found no sign that batching changes the score."
    )
    repeat_rows = [
        [f"1 and {n + 1}", show_agreement(repeats[0], labels)]
        for n, labels in enumerate(repeats[1:], 1)
    ]
    return f"""# Choosing Gemini's prompt

Generated by `uv run python -m mizaaj.gemini` from the saved replies. Do not edit by hand.

Model `{config["model"]}`, thinking level `{config["thinking_level"]}`, asked between {first} and
{last} (UTC). {len(sample)} validation tweets with the original class mix, {batch} per request.
Invalid replies count as wrong. The test split was not used.

## Prompts

{markdown_table(header, [row(name, answers[name]) for name in ranking])}

For the final test we use the best prompt of each kind: **{zero_shot}** and **{few_shot}**.

## Our other models on the same {len(sample)} tweets

{markdown_table(["Model", *header[1:]], others)}

## Does sending {batch} tweets at once change the answers?

{len(part)} of these tweets were also sent one at a time, with the best prompt ({best}).

- Macro F1: {score(part_truth, together)["macro_f1"]:.3f} together,
  {score(part_truth, alone)["macro_f1"]:.3f} alone
- Difference: {gap:+.3f} (95% interval {low:+.3f} to {high:+.3f})
- Same answer both ways: {show_agreement(together, alone)}

{verdict}

## Does Gemini repeat its own answers?

The best prompt was asked {config["repeats"]} times, with the same tweets in the same groups.

{markdown_table(["Rounds", "Same answer"], repeat_rows)}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", action="store_true", help="only count the requests needed")
    options = parser.parse_args()

    config, data_config = load_config("configs/gemini.yaml"), load_config("configs/data.yaml")
    if options.plan:
        batches = -(-config["sample_tweets"] // config["tweets_per_request"])
        steps = [len(config["prompts"]) * batches, config["single_tweets"]]
        steps.append((config["repeats"] - 1) * batches)
        print(f"Prompts {steps[0]} + one at a time {steps[1]} + repeats {steps[2]} = {sum(steps)}")
        print(
            f"At most {config['requests_per_day']} a day, {config['requests_per_minute']} a minute."
        )
        return

    gemini = open_gemini(config)
    splits = load_splits(data_config)
    held_out = [splits["validation"], splits["test"]]
    splits["train"] = without_near_copies(splits["train"], held_out, **data_config["near_copies"])
    try:
        report = run(gemini, config, splits, load_config("configs/scoring.yaml"))
    except StopForNow as reason:
        print(f"{reason}\n{len(gemini.saved)} replies are saved. Run the same command later.")
        return
    Path(config["output"]).write_text(report, encoding="utf-8")
    print(f"Wrote {config['output']}. Requests used today: {gemini.used_today()}")


if __name__ == "__main__":
    main()
