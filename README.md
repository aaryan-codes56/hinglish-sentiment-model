<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo/mizaaj-wordmark-dark.svg">
  <img src="assets/logo/mizaaj-wordmark.svg" alt="Mizaaj" width="360">
</picture>

**Can a small model we train ourselves match a large general model at reading the mood of Hinglish, and at what speed and cost?**

*Mizaaj* (मिज़ाज) means mood or temperament. The project labels Hinglish (Hindi in English letters, mixed with English) as negative, neutral or positive.

**Status:** all four models are ready: a simple baseline, hing-roberta, a small Qwen model with LoRA, and Gemini with its prompts chosen. The final test comes next. Scores so far are on validation data only: see the [validation results](results/validation.md) and [Gemini's prompts](results/gemini_validation.md).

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

## Read more

- [Data report](reports/data_report.md): what is in the dataset and what to watch out for
- [Decisions](docs/decisions.md): what we chose, why, and what we rejected

## Data credit

[SentiMixHinglishClassification](https://huggingface.co/datasets/sameerchoudhary67/SentiMixHinglishClassification) (CC BY 4.0), a cleaned copy of the Hinglish data from [SemEval-2020 Task 9](https://aclanthology.org/2020.semeval-1.100/) (Patwa et al., 2020).
