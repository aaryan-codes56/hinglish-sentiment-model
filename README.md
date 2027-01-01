<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo/mizaaj-wordmark-dark.svg">
  <img src="assets/logo/mizaaj-wordmark.svg" alt="Mizaaj" width="360">
</picture>

**Can a small model we train ourselves match a large general model at reading the mood of Hinglish, and at what speed and cost?**

*Mizaaj* (मिज़ाज) means mood or temperament. The project labels Hinglish (Hindi in English letters, mixed with English) as negative, neutral or positive.

**Status:** the final test is done. On 2,970 unseen tweets we found no clear difference between our fine-tuned hing-roberta and Gemini with 24 examples. hing-roberta scored clearly higher than our small Qwen model and the simple baseline. A 4 times smaller version answers in a few milliseconds on a laptop. Next: the final write-up.

See the [final test](results/test.md), [size, speed and cost](results/ship.md), [why the model makes mistakes](results/errors.md), the [validation results](results/validation.md) and [how Gemini's prompt was chosen](results/gemini_validation.md).

## Run it

You need [uv](https://docs.astral.sh/uv/). The dataset is a 1.5 MB download.

```bash
uv sync
uv run pytest                    # tests, including the checks for data leakage
uv run python -m mizaaj.report   # rebuilds reports/data_report.md
uv run python -m mizaaj.baseline # trains the simple baseline (under a minute on a laptop)
uv run python -m mizaaj.score    # rebuilds results/validation.md

# fine-tuning: a quick check on a laptop; the full runs are the notebooks in notebooks/
uv run python -m mizaaj.finetune configs/hing_roberta.yaml --trial
uv run python -m mizaaj.finetune configs/qwen_lora.yaml --trial
```

### Gemini

1. Create a free key at [Google AI Studio](https://aistudio.google.com/apikey).
2. Make a file called `.env` in this folder with one line: `GEMINI_API_KEY=your-key`. Git ignores this file. Never share it.
3. Check [your limits](https://aistudio.google.com/rate-limit) and set them in `configs/gemini.yaml`.

```bash
uv run python -m mizaaj.gemini --plan             # how many requests it needs
uv run --env-file .env python -m mizaaj.gemini    # can be stopped and started again
```

Every reply is saved in `results/gemini/`, without the tweets. On the free tier, Google may use what you send to improve its products.

### Final test

Each model answers the test tweets once. The rules are in `configs/final.yaml`. Scores are only calculated when every model has answered.

```bash
uv run python -m mizaaj.final baseline
uv run --env-file .env python -m mizaaj.final gemini   # 447 requests
# the trained models need a GPU: notebooks/kaggle_final_test.ipynb
uv run python -m mizaaj.final_report                   # builds results/test.md
uv run python -m mizaaj.errors                         # label the causes of 100 mistakes
```

### Small version, speed and demo

These need the folder of the trained model, from the training notebook's output on Kaggle.

```bash
MODEL=outputs/models/hing-roberta-lr2e-05-seed42
uv run python -m mizaaj.onnx_model $MODEL    # makes the small version and scores it
uv run python -m mizaaj.speed $MODEL         # times both versions on your CPU
uv run python -m mizaaj.ship_report          # builds results/ship.md
uv run python -m mizaaj.publish $MODEL --user your-name --local   # try the demo on your computer
```

## Read more

- [Data report](reports/data_report.md): what is in the dataset and what to watch out for
- [Decisions](docs/decisions.md): what we chose, why, and what we rejected

## Data credit

[SentiMixHinglishClassification](https://huggingface.co/datasets/sameerchoudhary67/SentiMixHinglishClassification) (CC BY 4.0), a cleaned copy of the Hinglish data from [SemEval-2020 Task 9](https://aclanthology.org/2020.semeval-1.100/) (Patwa et al., 2020).
