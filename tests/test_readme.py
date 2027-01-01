"""The README is filled in from saved results."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from mizaaj.readme import replace_part
from mizaaj.scoring import average_interval, bootstrap_interval


def test_only_the_marked_part_is_replaced():
    page = "a <!-- x -->old\nold<!-- /x --> b"
    once = replace_part(page, "x", "new")
    assert once == "a <!-- x -->\nnew\n<!-- /x --> b"
    assert replace_part(once, "x", "new") == once
    with pytest.raises(ValueError):
        replace_part(page, "y", "new")


def test_every_picture_and_local_link_in_the_readme_exists():

    page = Path("README.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)#]+)\)|(?:src|srcset|href)=\"([^\"]+)\"", page)
    local = [a or b for a, b in links if not (a or b).startswith("http")]
    assert len(local) > 10
    assert [link for link in local if not Path(link).exists()] == []


def test_the_interval_of_one_run_is_the_usual_interval():
    rng = np.random.default_rng(0)
    truth, guess = rng.integers(0, 3, 60), rng.integers(0, 3, 60)
    settings = {"resamples": 50, "seed": 1}
    assert average_interval(truth, [guess], **settings) == bootstrap_interval(
        truth, guess, **settings
    )


def cells(report: str, start: str) -> list[str]:
    """The cells of the first table row in a report that begins with `start`."""
    lines = Path(report).read_text(encoding="utf-8").splitlines()
    row = next(line for line in lines if line.startswith(f"| {start} |"))
    return [cell.strip() for cell in row.strip("|").split("|")]


def test_numbers_in_the_text_match_the_saved_results():
    page = Path("README.md").read_text(encoding="utf-8")
    table = {line.split(" | ")[0][2:]: line for line in page.splitlines() if "**0." in line}
    f1 = {name: re.search(r"\*\*(0\.\d+)", line)[1] for name, line in table.items()}
    ours, large = f1["hing-roberta, average of 3 runs"], f1["Gemini, 24 examples"]
    short = f1["Gemini, short prompt"]
    _, _, gap, interval, verdict = cells("results/test.md", "hing-roberta | gemini-few-shot-24")
    drop = cells("results/ship.md", "test")
    weighted = float(cells("results/test.md", "hing-roberta-seed42")[4])
    size = json.loads(Path("results/ship/version.json").read_text())["small_bytes"] / 1e6
    assert verdict == "no clear difference"
    for claim in [
        f"{ours} against {large} macro F1",
        f"the difference is {gap}, with a 95% interval from {interval}",
        f"it scored {large} with longer instructions and 24 example tweets, and {short}",
        f"Our published model has {weighted:.1%} here",
        f"Shrunk to {size:.0f} MB",
        f"It cost {drop[3].lstrip('-')} macro F1 on the test tweets (95% interval {drop[4]})",
    ]:
        assert claim in page, claim
