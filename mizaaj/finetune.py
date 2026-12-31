"""Fine-tune a pretrained model to label tweets.

Full run (needs a GPU):  python -m mizaaj.finetune configs/hing_roberta.yaml
Tiny trial (any laptop): python -m mizaaj.finetune configs/hing_roberta.yaml --trial

If a run is interrupted, start the same command again: finished runs are skipped and an
unfinished one continues from its last checkpoint.
"""

import argparse
import gc
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from mizaaj.data import LABELS, load_config, load_splits
from mizaaj.leakage import without_near_copies
from mizaaj.runs import best_run, read_runs, record_run
from mizaaj.score import save_predictions
from mizaaj.scoring import macro_f1


def run_name(model: str, settings: dict, seed: int) -> str:
    return f"{model}-lr{settings['learning_rate']:g}-seed{seed}"


def device_name() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(config: dict, tokenizer):
    """The pretrained model with a new, untrained layer on top that outputs three scores.

    With a `lora` section in the settings, the pretrained weights are frozen and small
    trainable pieces are added beside the listed layers.
    """
    # Some models also read images. This keeps only the part that reads text.
    shape = AutoConfig.from_pretrained(
        config["model"], revision=config["revision"]
    ).get_text_config()
    shape.id2label = dict(enumerate(LABELS))
    shape.label2id = {label: number for number, label in enumerate(LABELS)}
    shape.pad_token_id = tokenizer.pad_token_id
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model"],
        revision=config["revision"],
        config=shape,
        dtype=getattr(torch, config.get("dtype", "float32")),
    )
    if config.get("freeze_embeddings"):
        model.get_input_embeddings().requires_grad_(False)
    if "lora" in config:
        model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", **config["lora"]))
    return model


def load_trained(config: dict, folder: str | Path):
    """Load a model saved by train_once, ready to make predictions, and its tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(folder)
    if "lora" in config:  # only the small pieces were saved; add them to the original model
        plain = {key: value for key, value in config.items() if key != "lora"}
        model = PeftModel.from_pretrained(load_model(plain, tokenizer), str(folder))
    else:
        model = AutoModelForSequenceClassification.from_pretrained(folder)
    return model.eval(), tokenizer


def trainable_share(model: torch.nn.Module) -> float:
    """The share of the model's weights that training can change, from 0 to 1.

    YOUR PIECE FOR MILESTONE 4. model.parameters() gives every block of weights.
    block.numel() is how many numbers are in it, and block.requires_grad says whether
    training can change it. The hand calculation is in tests/test_lora.py.
    """
    raise NotImplementedError


def tokenize(frame: pd.DataFrame, tokenizer, max_length: int) -> Dataset:
    tokens = tokenizer(frame["text"].tolist(), truncation=True, max_length=max_length)
    return Dataset.from_dict({**tokens, "labels": frame["label"].tolist()})


def training_arguments(config: dict, settings: dict, seed: int, folder: Path):
    gpu = torch.cuda.is_available()
    return TrainingArguments(
        output_dir=str(folder),
        learning_rate=settings["learning_rate"],
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=64,
        warmup_steps=config["warmup"],  # below 1 means a share of all steps
        weight_decay=config["weight_decay"],
        # Recalculate values on the way back instead of storing them all: slower, far less memory.
        activation_checkpointing=config.get("save_memory", False),
        activation_checkpointing_kwargs={"use_reentrant": False},
        fp16=gpu,  # half-size numbers: faster, and enough precision for training
        dataloader_pin_memory=gpu,
        # On a laptop, hand unused memory back after every step so it does not pile up.
        torch_empty_cache_steps=None if gpu else 1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_strategy="epoch",
        report_to="none",
        seed=seed,
    )


def train_once(
    config: dict,
    settings: dict,
    seed: int,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    output: Path,
    callbacks: list | None = None,
) -> tuple[dict, list[int] | None]:
    """One training run. Returns a log entry and the validation predictions (None if it failed)."""
    name = run_name(config["name"], settings, seed)
    checkpoints = Path(output) / "checkpoints" / name
    run = {
        "model": config["name"],
        "settings": settings,
        "seed": seed,
        "device": device_name(),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }
    start = time.perf_counter()
    gc.collect()  # let go of the previous run's model before loading the next one
    torch.cuda.empty_cache()
    try:
        set_seed(seed)  # also decides the starting weights of the new layer
        tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"])
        model = load_model(config, tokenizer)
        run["trainable_weights"] = model.num_parameters(only_trainable=True)
        run["all_weights"] = model.num_parameters()
        trainer = Trainer(
            model=model,
            args=training_arguments(config, settings, seed, checkpoints),
            train_dataset=tokenize(train, tokenizer, config["max_length"]),
            eval_dataset=tokenize(validation, tokenizer, config["max_length"]),
            processing_class=tokenizer,
            compute_metrics=lambda result: {
                "macro_f1": macro_f1(result.label_ids, result.predictions.argmax(axis=1))
            },
            callbacks=callbacks,
        )
        last = get_last_checkpoint(str(checkpoints)) if checkpoints.exists() else None
        trainer.train(resume_from_checkpoint=last)
        history = [e["eval_macro_f1"] for e in trainer.state.log_history if "eval_macro_f1" in e]
        losses = [e["loss"] for e in trainer.state.log_history if "loss" in e]
        logits = trainer.predict(trainer.eval_dataset).predictions
        trainer.save_model(str(Path(output) / "models" / name))
    except Exception as error:  # a failed run is logged, not hidden
        return run | {"status": "failed", "error": repr(error)}, None
    shutil.rmtree(checkpoints)
    predictions = np.argmax(logits, axis=1)
    result = {
        "status": "ok",
        "macro_f1": macro_f1(validation["label"].to_numpy(), predictions),
        "macro_f1_by_epoch": history,
        "loss_by_epoch": losses,
        "seconds": round(time.perf_counter() - start, 1),
    }
    return run | result, predictions.tolist()


def train_all(
    config: dict,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    log: Path,
    predictions: Path,
    output: Path,
) -> None:
    """Tune the learning rate with the first seed, then train the best one with every seed."""
    name = config["name"]

    def saved(settings: dict, seed: int) -> Path:
        return Path(output) / "predictions" / f"{run_name(name, settings, seed)}.csv"

    def train_if_needed(settings: dict, seed: int) -> None:
        if saved(settings, seed).exists():
            print(f"Already finished: {run_name(name, settings, seed)}")
            return
        run, labels = train_once(config, settings, seed, train, validation, output)
        if labels is not None:
            save_predictions(saved(settings, seed), validation, labels)
        record_run(log, **run)
        print(run)

    first_seed = config["seeds"][0]
    for learning_rate in config["learning_rates"]:
        train_if_needed({"learning_rate": learning_rate}, first_seed)
    runs = [run for run in read_runs(log) if run["model"] == name]
    if not any(run["status"] == "ok" for run in runs):
        raise RuntimeError(f"{name}: every tuning run failed. Last error:\n{runs[-1]['error']}")
    best = best_run(read_runs(log), name)["settings"]
    for learning_rate in config["learning_rates"]:
        if learning_rate != best["learning_rate"]:  # free the disk space, about 1 GB each
            unused = run_name(name, {"learning_rate": learning_rate}, first_seed)
            shutil.rmtree(Path(output) / "models" / unused, ignore_errors=True)
    Path(predictions).mkdir(parents=True, exist_ok=True)
    for seed in config["seeds"]:
        train_if_needed(best, seed)
        if saved(best, seed).exists():
            shutil.copy(saved(best, seed), Path(predictions) / f"{name}-seed{seed}.csv")


def longest(frame: pd.DataFrame, tokenizer, count: int) -> pd.DataFrame:
    """The `count` tweets with the most tokens."""
    lengths = [len(tokens) for tokens in tokenizer(frame["text"].tolist())["input_ids"]]
    return frame.iloc[np.argsort(lengths)[-count:]]


def run_trial(
    config: dict, train: pd.DataFrame, validation: pd.DataFrame, check_largest_batch: bool
) -> None:
    """Quick checks before a long run: does training work, and does the largest batch fit?"""
    trial, seed = config["trial"], config["seeds"][0]
    settings = {"learning_rate": trial["learning_rate"]}

    # Train and test on the same few tweets. A working setup should learn them by heart.
    few = train.sample(trial["tweets"], random_state=seed)
    with tempfile.TemporaryDirectory() as folder:
        run, _ = train_once(config | trial, settings, seed, few, few, Path(folder))
    print(run)
    if run["status"] != "ok":
        raise SystemExit(f"Trial failed: {run['error']}")
    if run["macro_f1"] < 0.9:
        raise SystemExit("Trial failed: the model could not memorise a few tweets.")
    print(
        f"Memorised {len(few)} tweets: macro F1 {run['macro_f1']:.2f} on the tweets it trained on."
    )

    if check_largest_batch:  # one step with the longest tweets, at the real batch size
        tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"])
        big = longest(train, tokenizer, config["batch_size"])
        big_validation = longest(validation, tokenizer, 64)
        with tempfile.TemporaryDirectory() as folder:
            run, _ = train_once(
                config | {"epochs": 1}, settings, seed, big, big_validation, Path(folder)
            )
        if run["status"] != "ok":
            raise SystemExit(f"Trial failed on the largest batch: {run['error']}")
        if torch.cuda.is_available():
            print(f"Most GPU memory used: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
        print("The largest batch fits.")
    print("Trial passed.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--trial", action="store_true", help="a quick check on a few tweets")
    parser.add_argument("--output", default="outputs", help="folder for models and checkpoints")
    options = parser.parse_args()

    config = load_config(options.config)
    data_config, scoring = load_config("configs/data.yaml"), load_config("configs/scoring.yaml")
    splits = load_splits(data_config)
    validation = splits["validation"]
    held_out = [validation, splits["test"]]
    train = without_near_copies(splits["train"], held_out, **data_config["near_copies"])
    if options.trial:
        run_trial(config, train, validation, check_largest_batch=torch.cuda.is_available())
        return
    if not torch.cuda.is_available():
        raise SystemExit("The full run needs an NVIDIA GPU. Use --trial on a laptop.")
    folder = Path(scoring["predictions"]) / "validation"
    train_all(config, train, validation, Path(scoring["runs"]), folder, Path(options.output))


if __name__ == "__main__":
    main()
