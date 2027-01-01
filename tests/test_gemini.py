"""No network and no API key: a pretend Gemini answers every request."""

import json
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from mizaaj.data import load_config
from mizaaj.gemini import (
    Gemini,
    StopForNow,
    TemporaryError,
    agreement,
    build_system,
    classify,
    pick_examples,
    pick_sample,
    read_labels,
    run,
)
from mizaaj.scoring import INVALID

TWEETS = pd.DataFrame(
    {"text": [f"tweet {i}" for i in range(5)], "label": [0, 1, 2, 0, 1]}, index=[10, 11, 12, 13, 14]
)


def reply(labels):
    return json.dumps({"labels": [{"id": i + 1, "label": x} for i, x in enumerate(labels)]})


class Pretend:
    """Says every tweet is positive, and remembers what it was asked."""

    def __init__(self, errors=0):
        self.asked, self.errors = [], errors

    def __call__(self, system, text):
        self.asked.append((system, text))
        if len(self.asked) <= self.errors:
            raise TemporaryError("busy")
        return {"text": reply(["positive"] * len(json.loads(text)))}


@pytest.fixture
def gemini_config():
    return load_config("configs/gemini.yaml")


def gemini(tmp_path, send, per_day=100, now=None):
    clock = now or (lambda: datetime(2027, 1, 1, 12, tzinfo=UTC))
    return Gemini(
        send, tmp_path / "replies.jsonl", "model|minimal", per_day, 1000, clock, lambda _: None
    )


def test_labels_are_read_by_id_and_not_by_order():
    text = '{"labels": [{"id": 2, "label": "positive"}, {"id": 1, "label": "negative"}]}'
    assert read_labels(text, 2) == [0, 2]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("sorry, I cannot do that", [INVALID, INVALID]),
        ("", [INVALID, INVALID]),
        (None, [INVALID, INVALID]),
        ('{"labels": [{"id": 1, "label": "negative"}]}', [0, INVALID]),  # one is missing
        ('{"labels": [{"id": 1, "label": "angry"}, {"id": 2, "label": "neutral"}]}', [INVALID, 1]),
        (  # two answers for tweet 1: we cannot know which one is meant
            '{"labels": [{"id": 1, "label": "negative"}, {"id": 1, "label": "neutral"}]}',
            [INVALID, INVALID],
        ),
        ('{"labels": [{"id": 9, "label": "negative"}]}', [INVALID, INVALID]),
        ('["negative", "neutral"]', [INVALID, INVALID]),
    ],
)
def test_bad_replies_become_invalid_and_never_crash(text, expected):
    assert read_labels(text, 2) == expected


def test_classify_splits_tweets_into_requests(tmp_path):
    send = Pretend()
    labels = classify(gemini(tmp_path, send), "system", TWEETS, per_request=2)
    assert labels == [2] * 5
    assert [len(json.loads(text)) for _, text in send.asked] == [2, 2, 1]
    assert json.loads(send.asked[0][1])[0] == {"id": 1, "text": "tweet 0"}


def test_true_labels_are_never_sent(tmp_path):
    send = Pretend()
    classify(gemini(tmp_path, send), "system", TWEETS, per_request=5)
    assert "label" not in send.asked[0][1]


def test_a_saved_reply_is_not_asked_again_even_after_a_restart(tmp_path):
    first, second = Pretend(), Pretend()
    classify(gemini(tmp_path, first), "system", TWEETS, per_request=5)
    classify(gemini(tmp_path, second), "system", TWEETS, per_request=5)
    assert (len(first.asked), len(second.asked)) == (1, 0)
    classify(gemini(tmp_path, second), "another prompt", TWEETS, per_request=5)
    classify(gemini(tmp_path, second), "system", TWEETS, per_request=5, repeat=1)
    assert len(second.asked) == 2


def test_the_daily_limit_stops_before_sending(tmp_path):
    send = Pretend()
    with pytest.raises(StopForNow):
        classify(gemini(tmp_path, send, per_day=2), "system", TWEETS, per_request=1)
    assert len(send.asked) == 2


def test_the_daily_limit_starts_again_at_midnight_pacific_time(tmp_path):
    send = Pretend()
    day_one = datetime(2027, 1, 2, 7, 59, tzinfo=UTC)  # 23:59 on 1 January in California
    with pytest.raises(StopForNow):
        classify(gemini(tmp_path, send, 1, lambda: day_one), "system", TWEETS, per_request=3)
    day_two = day_one + timedelta(minutes=2)
    classify(gemini(tmp_path, send, 1, lambda: day_two), "system", TWEETS, per_request=3)
    assert len(send.asked) == 2


def test_failed_attempts_are_retried_and_count_toward_the_limit(tmp_path):
    send = Pretend(errors=2)
    client = gemini(tmp_path, send, per_day=3)
    assert classify(client, "system", TWEETS, per_request=5) == [2] * 5
    assert client.used_today() == 3


def test_it_gives_up_after_repeated_failures_and_does_not_save_an_answer(tmp_path):
    send = Pretend(errors=99)
    client = gemini(tmp_path, send)
    with pytest.raises(StopForNow):
        classify(client, "system", TWEETS, per_request=5)
    assert client.used_today() == len(send.asked) == 4
    assert classify(gemini(tmp_path, Pretend()), "system", TWEETS, per_request=5) == [2] * 5


def test_sample_keeps_the_class_mix_and_is_repeatable(splits, gemini_config):
    sample = pick_sample(splits["validation"], 500, gemini_config["seed"])
    assert sample["label"].value_counts().sort_index().tolist() == [150, 188, 162]
    assert sample.index.equals(pick_sample(splits["validation"], 500, gemini_config["seed"]).index)


def test_examples_are_balanced_training_tweets(splits, gemini_config):
    examples = pick_examples(splits["train"], 3, gemini_config["seed"])
    assert examples["label"].value_counts().to_dict() == {0: 3, 1: 3, 2: 3}
    assert set(examples["text"]) <= set(splits["train"]["text"])
    system = build_system("Do this.", examples)
    assert system.startswith("Do this.")
    assert all(json.dumps(text, ensure_ascii=False) in system for text in examples["text"])


def test_a_prompt_without_examples_is_only_the_instruction():
    assert build_system("Do this.", TWEETS.head(0)) == "Do this."


def test_the_whole_run_uses_only_validation_tweets_and_can_be_rebuilt(
    tmp_path, splits, gemini_config
):
    small = gemini_config | {"sample_tweets": 60, "single_tweets": 9, "tweets_per_request": 20}
    scoring = load_config("configs/scoring.yaml") | {"resamples": 20}
    send = Pretend()
    report = run(gemini(tmp_path, send), small, splits, scoring)
    assert len(send.asked) == 4 * 3 + 9 + 2 * 3  # prompts + one at a time + repeats
    sent = {item["text"] for _, text in send.asked for item in json.loads(text)}
    assert len(sent) == 60
    assert sent <= set(splits["validation"]["text"])
    test_texts = set(splits["test"]["text"])
    assert not [text for text in test_texts if any(text in system for system, _ in send.asked[::3])]

    nobody = Pretend()
    assert run(gemini(tmp_path, nobody), small, splits, scoring) == report
    assert nobody.asked == []
    saved = (tmp_path / "replies.jsonl").read_text(encoding="utf-8")
    assert not [text for text in sent if text in saved]  # tweets are not copied into the log


def test_only_replies_used_in_this_run_count_towards_its_dates(tmp_path):
    path = tmp_path / "replies.jsonl"
    days = iter([datetime(2026, 12, 31, 12, tzinfo=UTC), datetime(2027, 1, 1, 12, tzinfo=UTC)])
    reply = {"text": "{}", "input_tokens": 1, "output_tokens": 1, "thought_tokens": 0}
    day = [next(days)]
    options = {"per_day": 9, "per_minute": 60, "now": lambda: day[0], "wait": lambda s: None}
    first = Gemini(lambda system, text: reply, path, "m", **options)
    first.ask("s", "validation")
    day[0] = next(days)
    first.ask("s", "final test")
    again = Gemini(lambda system, text: pytest.fail("asked again"), path, "m", **options)
    again.ask("s", "validation")
    assert again.dates_used() == ("2026-12-31", "2026-12-31")


# ---- Your piece: skipped until you write agreement(). ----


def test_agreement_is_the_share_of_equal_answers():
    try:
        assert agreement([0, 1, 2, 2], [0, 1, 2, 0]) == pytest.approx(0.75)
    except NotImplementedError:
        pytest.skip("agreement() is not written yet")
    with pytest.raises(ValueError):
        agreement([0, 1], [0])
