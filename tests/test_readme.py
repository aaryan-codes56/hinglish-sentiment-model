"""The README is filled in from saved results."""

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
    import re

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
