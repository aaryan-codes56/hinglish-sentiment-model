"""Real training runs on a tiny, randomly initialised model. Nothing is downloaded."""

import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    TrainerCallback,
    XLMRobertaConfig,
    XLMRobertaForMaskedLM,
)

from mizaaj.finetune import run_name, train_all, train_once
from mizaaj.runs import read_runs

TWEETS = pd.DataFrame({"text": ["bura", "theek", "acha"] * 8, "label": [0, 1, 2] * 8})


@pytest.fixture
def tiny(tmp_path):
    folder = str(tmp_path / "tiny-model")
    words = ["<s>", "<pad>", "</s>", "<unk>", "bura", "theek", "acha"]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", unk_token="<unk>", cls_token="<s>"
    ).save_pretrained(folder)
    torch.manual_seed(0)  # the same starting weights every time
    shape = {"hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2}
    XLMRobertaForMaskedLM(
        XLMRobertaConfig(vocab_size=len(words), intermediate_size=16, pad_token_id=1, **shape)
    ).save_pretrained(folder)
    return {
        "name": "tiny",
        "model": folder,
        "revision": None,
        "learning_rates": [1e-6, 1e-2],
        "seeds": [1, 2, 3],
        "epochs": 3,
        "batch_size": 8,
        "warmup": 0.1,
        "weight_decay": 0.0,
        "max_length": 16,
    }


def paths(tmp_path):
    return {
        "log": tmp_path / "runs.jsonl",
        "predictions": tmp_path / "predictions",
        "output": tmp_path / "outputs",
    }


def test_all_runs_are_logged_and_only_the_best_setting_is_kept(tiny, tmp_path):
    where = paths(tmp_path)
    train_all(tiny, TWEETS, TWEETS, **where)
    runs = read_runs(where["log"])
    assert [(run["settings"]["learning_rate"], run["seed"]) for run in runs] == [
        (1e-6, 1),
        (1e-2, 1),
        (1e-2, 2),
        (1e-2, 3),
    ]
    assert all(run["status"] == "ok" and len(run["macro_f1_by_epoch"]) == 3 for run in runs)
    assert runs[1]["macro_f1"] == max(runs[1]["macro_f1_by_epoch"])
    saved = sorted(file.name for file in where["predictions"].iterdir())
    assert saved == ["tiny-seed1.csv", "tiny-seed2.csv", "tiny-seed3.csv"]
    kept = sorted(folder.name for folder in (where["output"] / "models").iterdir())
    assert kept == [run_name("tiny", {"learning_rate": 1e-2}, seed) for seed in (1, 2, 3)]
    assert not list(where["output"].glob("checkpoints/*"))


def test_finished_runs_are_not_repeated(tiny, tmp_path):
    where = paths(tmp_path)
    tiny |= {"learning_rates": [1e-2], "seeds": [1], "epochs": 1}
    train_all(tiny, TWEETS, TWEETS, **where)
    train_all(tiny, TWEETS, TWEETS, **where)
    assert len(read_runs(where["log"])) == 1


def test_a_failed_run_is_logged_and_the_problem_is_clear(tiny, tmp_path):
    where = paths(tmp_path)
    tiny |= {"model": str(tmp_path / "missing"), "learning_rates": [1e-2]}
    with pytest.raises(RuntimeError, match="every tuning run failed(.|\n)*missing"):
        train_all(tiny, TWEETS, TWEETS, **where)
    assert [run["status"] for run in read_runs(where["log"])] == ["failed"]


class StopAfterFirstEpoch(TrainerCallback):
    """Imitates a Kaggle session ending just after the first checkpoint is saved."""

    def on_save(self, args, state, control, **kwargs):
        raise KeyboardInterrupt


class RememberStart(TrainerCallback):
    step = None

    def on_epoch_begin(self, args, state, control, **kwargs):
        if self.step is None:
            self.step = state.global_step


def test_an_interrupted_run_continues_from_its_checkpoint(tiny, tmp_path):
    arguments = (tiny, {"learning_rate": 1e-2}, 1, TWEETS, TWEETS, tmp_path / "outputs")
    with pytest.raises(KeyboardInterrupt):
        train_once(*arguments, callbacks=[StopAfterFirstEpoch()])
    start = RememberStart()
    run, _ = train_once(*arguments, callbacks=[start])
    assert start.step == 3  # 24 tweets / batches of 8 = 3 steps in the first epoch
    assert run["status"] == "ok"
    assert len(run["macro_f1_by_epoch"]) == 3


def test_the_same_seed_gives_the_same_predictions(tiny, tmp_path):
    settings = {"learning_rate": 1e-2}
    first, second = (
        train_once(tiny, settings, 1, TWEETS, TWEETS, tmp_path / folder)[0] for folder in ("a", "b")
    )
    assert first["macro_f1_by_epoch"] == second["macro_f1_by_epoch"]
