"""The small ONNX version, its speed and its cost, on a tiny random model."""

import json
import re

import numpy as np
import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    XLMRobertaConfig,
    XLMRobertaForSequenceClassification,
)

from mizaaj.data import load_config
from mizaaj.onnx_model import OnnxModel, answer_once, choose, export, shrink, torch_scores
from mizaaj.publish import MODEL_FILES, facts, fill, prepare, saved_answers
from mizaaj.ship_report import cost_per_1000, middle_and_slow, softmax
from mizaaj.speed import time_each

TEXTS = ["bura", "theek hai", "bahut hi acha yaar", "acha " * 40]


@pytest.fixture(scope="module")
def tiny():
    words = ["<s>", "<pad>", "</s>", "<unk>", "bura", "theek", "acha", "hai", "yaar"]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", unk_token="<unk>", cls_token="<s>"
    )
    torch.manual_seed(0)
    shape = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2}
    config = XLMRobertaConfig(
        vocab_size=len(words), intermediate_size=32, pad_token_id=1, num_labels=3, **shape
    )
    return XLMRobertaForSequenceClassification(config).eval(), tokenizer


@pytest.fixture(scope="module")
def files(tiny, tmp_path_factory):
    folder = tmp_path_factory.mktemp("onnx")
    export(*tiny, folder / "full.onnx")
    shrink(folder / "full.onnx", folder / "int8.onnx", per_channel=False)
    return folder


def test_the_exported_model_gives_the_same_scores_for_any_length(tiny, files):
    original = torch_scores(*tiny, max_length=16)
    exported = OnnxModel(files / "full.onnx", tiny[1], max_length=16)
    for text in TEXTS:
        np.testing.assert_allclose(exported.scores(text), original(text), atol=1e-4)


def test_the_small_version_is_close_but_not_identical(tiny, files):
    original = torch_scores(*tiny, max_length=16)
    small = OnnxModel(files / "int8.onnx", tiny[1], max_length=16)
    gaps = [np.abs(small.scores(text) - original(text)).max() for text in TEXTS]
    assert 0 < max(gaps) < 0.1


def test_answers_are_saved_once_with_their_scores(tmp_path):
    frame = pd.DataFrame({"text": ["a", "b"], "label": [0, 2]}, index=[5, 9])
    path = tmp_path / "answers.csv"
    first = answer_once(path, frame, lambda text: np.array([0.5, -1.0, 2.0 if text == "b" else 0]))
    assert first.tolist() == [0, 2]
    again = answer_once(path, frame, lambda text: pytest.fail("the model was asked twice"))
    assert again.tolist() == [0, 2]
    saved = pd.read_csv(path)
    assert saved["row"].tolist() == [5, 9] and saved["positive"].tolist() == [0.0, 2.0]


def test_the_first_version_that_is_close_enough_is_chosen():
    assert choose(0.70, {"a": 0.695, "b": 0.70}, largest_drop=0.01) == "a"
    assert choose(0.70, {"a": 0.68, "b": 0.695}, largest_drop=0.01) == "b"
    with pytest.raises(SystemExit):
        choose(0.70, {"a": 0.68}, largest_drop=0.01)


def test_every_text_is_timed_and_warm_up_is_not_counted():
    asked = []
    seconds = time_each(asked.append, ["a", "b", "c"], warm_up=2)
    assert asked == ["a", "b", "a", "b", "c"]
    assert len(seconds) == 3 and all(value >= 0 for value in seconds)


def test_median_and_p95_by_hand():
    # 101 times from 0 to 100 ms: half are below 50, and 95% are below 95
    assert middle_and_slow([n / 1000 for n in range(101)]) == pytest.approx((50, 95))


def test_cost_by_hand():
    reply = {"input_tokens": 1000, "output_tokens": 90, "thought_tokens": 10}
    # 2 replies for 40 comments: 2000 x $0.30 + 200 x $2.50 per million = $0.0011
    # $0.0011 / 40 comments x 1000 = $0.0275
    price = {"input": 0.30, "output": 2.50}
    assert cost_per_1000([reply, reply], 40, price) == pytest.approx(0.0275)


# ---- Your piece: skipped until you write softmax(). ----


def confidences(rows):
    try:
        return softmax(np.array(rows))
    except NotImplementedError:
        pytest.skip("softmax() is not written yet")


def test_softmax_by_hand():
    # e^0 = 1 and e^ln(2) = 2, so the row [0, 0, ln 2] becomes [1, 1, 2] / 4
    result = confidences([[0, 0, np.log(2)], [5, 5, 5]])
    np.testing.assert_allclose(result, [[0.25, 0.25, 0.5], [1 / 3, 1 / 3, 1 / 3]])


def test_softmax_survives_very_large_scores():
    np.testing.assert_allclose(confidences([[1000, 1000, -1000]]), [[0.5, 0.5, 0]])


# ---- Publishing ----


def test_only_known_names_are_filled_in():
    assert fill("{size} MB, a {color: red}", {"size": 280}) == "280 MB, a {color: red}"


def test_example_answers_are_the_models_own_and_add_up_to_one(tiny, files):
    small = OnnxModel(files / "int8.onnx", tiny[1], max_length=16)
    answers = json.loads(saved_answers(small, TEXTS[:2]))
    assert [answer["text"] for answer in answers] == TEXTS[:2]
    for answer in answers:
        best = ["negative", "neutral", "positive"][small.scores(answer["text"]).argmax()]
        assert max(answer["scores"], key=answer["scores"].get) == best
        assert sum(answer["scores"].values()) == pytest.approx(1, abs=1e-3)


def facts_for_the_page():
    """Every number the page and the model card need, from the saved results."""
    configs = [load_config(f"configs/{name}.yaml") for name in ("ship", "final", "scoring")]
    return facts(*configs, user="someone", local=False) | {"examples": "[]"}


def test_the_upload_holds_the_right_files_and_no_gaps(tmp_path):
    trained, small = tmp_path / "trained", tmp_path / "int8.onnx"
    trained.mkdir()
    for name in [*MODEL_FILES, "model.safetensors", "training_args.bin"]:
        (trained / name).write_text("x")
    small.write_text("small")
    values = {name: "VALUE" for name in facts_for_the_page()}
    model, space = prepare(trained, small, values, tmp_path / "out")
    files = {str(file.relative_to(model)) for file in model.rglob("*") if file.is_file()}
    assert files == {*MODEL_FILES, "model.safetensors", "README.md", "onnx/model_quantized.onnx"}
    for page in [model / "README.md", space / "README.md", space / "index.html"]:
        assert not re.findall(r"\{\w+\}", page.read_text()), page
    assert 'MODEL = "VALUE"' in (space / "config.js").read_text()
