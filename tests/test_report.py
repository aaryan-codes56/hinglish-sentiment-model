import pandas as pd
import pytest

from mizaaj.report import build_report, language_table, wilson_interval


@pytest.fixture(scope="module")
def report(splits, config):
    return build_report(splits, config)


def test_wilson_interval_matches_a_hand_calculation():
    # 10 of 100: centre 0.11480, half-width 0.05957 with z = 1.96
    low, high = wilson_interval(10, 100)
    assert low == pytest.approx(0.0552, abs=1e-4)
    assert high == pytest.approx(0.1744, abs=1e-4)


def test_language_table_counts_each_category():
    sample = pd.DataFrame({"row": [1, 2, 3, 4], "language": ["hinglish"] * 3 + ["english"]})
    table = language_table(sample)
    assert "| hinglish | 3 | 75.0% |" in table
    assert "| english | 1 | 25.0% |" in table


def test_saved_report_is_exactly_what_the_code_generates(report, config):
    with open(config["report"]["output"], encoding="utf-8") as saved:
        assert saved.read() == report


def test_report_shows_no_examples_from_validation_or_test(splits, report):
    for name in ("validation", "test"):
        assert not [text for text in splits[name]["text"] if text in report]
