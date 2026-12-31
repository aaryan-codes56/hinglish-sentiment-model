"""LoRA on a tiny, random copy of the Qwen3.5 design. Nothing is downloaded."""

import pandas as pd
import pytest
import torch
from transformers import (
    AutoTokenizer,
    Qwen2Tokenizer,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
)

from mizaaj.data import load_config
from mizaaj.finetune import load_model, load_trained, train_once, trainable_share

TWEETS = pd.DataFrame(
    {"text": ["bura", "yaar theek", "bahut hi acha yaar"] * 8, "label": [0, 1, 2] * 8}
)
PIECES = ["<|endoftext|>", "Ġ", *"abcdefghijklmnopqrstuvwxyz"]


@pytest.fixture
def config(tmp_path):
    folder = str(tmp_path / "tiny-qwen")
    # Qwen folders always load Qwen's own tokenizer type. This one knows single letters only.
    Qwen2Tokenizer(vocab={piece: i for i, piece in enumerate(PIECES)}, merges=[]).save_pretrained(
        folder
    )
    text = {
        "vocab_size": len(PIECES),
        "hidden_size": 32,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
        },
    }
    vision = {"depth": 1, "hidden_size": 16, "intermediate_size": 16, "num_heads": 2}
    torch.manual_seed(0)
    # The published model reads images too, so the tiny copy has the same two parts.
    full = Qwen3_5ForConditionalGeneration(
        Qwen3_5Config(text_config=text, vision_config=vision | {"out_hidden_size": 32})
    )
    full.save_pretrained(folder)
    real = load_config("configs/qwen_lora.yaml")
    small = {"model": folder, "revision": None, "epochs": 5, "batch_size": 8, "max_length": 32}
    return real | small


def load(config):
    return load_model(config, AutoTokenizer.from_pretrained(config["model"]))


def test_the_text_part_is_loaded_with_its_pretrained_weights(config):
    full = Qwen3_5ForConditionalGeneration.from_pretrained(config["model"], dtype=torch.float32)
    expected = full.model.language_model.state_dict()
    plain = load({key: value for key, value in config.items() if key != "lora"})
    loaded = plain.model.state_dict()
    assert loaded.keys() == expected.keys()
    assert all(torch.equal(loaded[name], expected[name]) for name in expected)
    assert not [name for name, _ in plain.named_modules() if "visual" in name]


def test_only_the_lora_pieces_and_the_new_layer_can_learn(config):
    learning = {name for name, weight in load(config).named_parameters() if weight.requires_grad}
    assert learning
    assert all("lora_" in name or "score" in name for name in learning)
    assert any("score" in name for name in learning)


def test_every_listed_layer_gets_a_lora_piece(config):
    names = [name for name, _ in load(config).named_parameters() if "lora_A" in name]
    for target in config["lora"]["target_modules"]:
        assert any(f".{target}." in name for name in names), target


def test_padding_does_not_change_a_prediction(config):
    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    model = load(config).eval()
    alone = tokenizer(["bura"], return_tensors="pt")
    padded = tokenizer(["bura", "bahut hi acha yaar"], padding=True, return_tensors="pt")
    assert 0 < alone["input_ids"].shape[1] < padded["input_ids"].shape[1]
    with torch.no_grad():
        first, second = model(**alone).logits[0], model(**padded).logits[0]
    assert torch.allclose(first, second, atol=1e-5)


def test_training_learns_and_the_saved_model_gives_the_same_answers(config, tmp_path):
    run, predictions = train_once(
        config, {"learning_rate": 1e-2}, 1, TWEETS, TWEETS, tmp_path / "outputs"
    )
    assert run["status"] == "ok", run
    assert run["macro_f1"] > 0.9
    assert 0 < run["trainable_weights"] < run["all_weights"]
    (folder,) = (tmp_path / "outputs" / "models").iterdir()
    model, tokenizer = load_trained(config, folder)
    with torch.no_grad():
        logits = model(
            **tokenizer(TWEETS["text"].tolist(), padding=True, return_tensors="pt")
        ).logits
    assert logits.argmax(dim=1).tolist() == predictions


# ---- Your piece: skipped until you write trainable_share(). ----


def test_trainable_share_matches_a_hand_calculation():
    # First layer: 4 x 2 weights + 2 biases = 10, frozen. Second: 2 x 1 + 1 = 3, trainable.
    model = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.Linear(2, 1))
    model[0].requires_grad_(False)
    try:
        share = trainable_share(model)
    except NotImplementedError:
        pytest.skip("trainable_share() is not written yet")
    assert share == pytest.approx(3 / 13)
