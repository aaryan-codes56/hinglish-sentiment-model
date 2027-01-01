"""A smaller, faster version of the published model, in the ONNX format.

uv run python -m mizaaj.onnx_model path/to/hing-roberta-lr2e-05-seed42

It checks the trained model, exports it, stores its weights as 8-bit numbers, and lets the small
version answer the validation tweets and then, once, the test tweets. Finished steps are skipped.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from mizaaj.data import LABELS, load_config, load_splits
from mizaaj.final import check_same_answers
from mizaaj.finetune import load_trained
from mizaaj.score import load_predictions
from mizaaj.scoring import macro_f1

INPUTS = ["input_ids", "attention_mask"]


def export(model: torch.nn.Module, tokenizer, path: str | Path) -> None:
    """Write the model as an ONNX graph that accepts any number of tweets of any length."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    example = tokenizer(["acha", "bahut acha yaar"], padding=True, return_tensors="pt")
    sizes = {0: torch.export.Dim.DYNAMIC, 1: torch.export.Dim.DYNAMIC}
    torch.onnx.export(
        model,
        kwargs={name: example[name] for name in INPUTS},
        f=str(path),
        input_names=INPUTS,
        output_names=["logits"],
        dynamic_shapes={name: sizes for name in INPUTS},
        dynamo=True,
        external_data=False,
        verbose=False,
    )


def shrink(source: str | Path, target: str | Path, per_channel: bool) -> None:
    """Store the weights as 8-bit whole numbers instead of 32-bit decimals."""
    quantize_dynamic(
        source,
        target,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],  # Gather holds the word embeddings
    )


class OnnxModel:
    """Answers one tweet at a time, like the demo does."""

    def __init__(self, path: str | Path, tokenizer, max_length: int):
        self.session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.tokenizer, self.max_length = tokenizer, max_length

    def scores(self, text: str) -> np.ndarray:
        """Three raw scores, one for each label."""
        tokens = self.tokenizer(
            [text], truncation=True, max_length=self.max_length, return_tensors="np"
        )
        inputs = {name: tokens[name].astype(np.int64) for name in INPUTS}
        return self.session.run(None, inputs)[0][0]


def torch_scores(model, tokenizer, max_length: int):
    """The same as OnnxModel.scores, for the original model."""

    def scores(text: str) -> np.ndarray:
        tokens = tokenizer([text], truncation=True, max_length=max_length, return_tensors="pt")
        with torch.inference_mode():
            return model(**{name: tokens[name] for name in INPUTS}).logits[0].numpy()

    return scores


def answer_once(path: str | Path, frame: pd.DataFrame, scores) -> np.ndarray:
    """Save the raw scores and the answer for every tweet, unless that was already done."""
    if not Path(path).exists():
        table = np.array([scores(text) for text in frame["text"]])
        saved = pd.DataFrame({"row": frame.index, "prediction": table.argmax(axis=1)})
        for number, label in enumerate(LABELS):
            saved[label] = table[:, number].round(5)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        saved.to_csv(path, index=False)
    return load_predictions(path, frame)


def choose(original: float, versions: dict[str, float], largest_drop: float) -> str:
    """The first version that is close enough to the original model on validation."""
    for name, value in versions.items():
        if original - value <= largest_drop:
            return name
    raise SystemExit(f"Every small version loses more than {largest_drop} macro F1: {versions}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trained", help="the folder of the trained model")
    options = parser.parse_args()

    ship, final = load_config("configs/ship.yaml"), load_config("configs/final.yaml")
    config, scoring = load_config(ship["trained"]), load_config("configs/scoring.yaml")
    folder, results = Path(ship["folder"]), Path(ship["results"])
    splits = load_splits(load_config("configs/data.yaml"))
    validation, truth = splits["validation"], splits["validation"]["label"].to_numpy()
    saved = Path(scoring["predictions"]) / "validation" / f"{final['published']}.csv"
    before = load_predictions(saved, validation)

    model, tokenizer = load_trained(config, options.trained)
    length, full = config["max_length"], folder / "full.onnx"
    if not full.exists():
        export(model, tokenizer, full)
    del model  # frees about 1 GB before the next large step

    # The right model was downloaded, and nothing was lost in the export.
    answers = answer_once(
        results / "validation-full.csv", validation, OnnxModel(full, tokenizer, length).scores
    )
    same = check_same_answers("full.onnx", before, answers, final["same_validation_answers"])
    print(f"Exported. {same:.2%} of the validation answers are the same as after training.")

    f1 = {}
    for version in ship["versions"]:
        name = version["name"]
        small = folder / f"{name}.onnx"
        if not small.exists():
            shrink(full, small, version["per_channel"])
        scores = OnnxModel(small, tokenizer, length).scores
        f1[name] = macro_f1(
            truth, answer_once(results / f"validation-{name}.csv", validation, scores)
        )
        print(f"{name}: {small.stat().st_size / 1e6:.0f} MB, validation macro F1 {f1[name]:.4f}")
        if macro_f1(truth, before) - f1[name] <= ship["largest_drop"]:
            break
    chosen = choose(macro_f1(truth, before), f1, ship["largest_drop"])
    small = folder / f"{chosen}.onnx"
    answer_once(
        results / f"test-{chosen}.csv", splits["test"], OnnxModel(small, tokenizer, length).scores
    )
    facts = {
        "chosen": chosen,
        "same_validation_answers_after_export": same,
        "original_bytes": (Path(options.trained) / "model.safetensors").stat().st_size,
        "small_bytes": small.stat().st_size,
    }
    (results / "version.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    print(f"Chosen: {chosen}. It has answered the test tweets. Next: python -m mizaaj.speed")


if __name__ == "__main__":
    main()
