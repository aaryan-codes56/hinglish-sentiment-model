<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/mizaaj-wordmark-dark.svg">
    <img src="assets/logo/mizaaj-wordmark.svg" alt="Mizaaj" width="360">
  </picture>
</p>

**A small model fine-tuned on Hinglish tweets scored about the same as Gemini 3.5 Flash-Lite: 0.740 against 0.735 macro F1 on 2,970 unseen tweets, a gap too small to call.**
**Shrunk to 280 MB, it runs inside a web browser, with no server and no fee.**

<p align="center">
  <a href="https://huggingface.co/spaces/aaryan090606/hinglish-sentiment"><b>Try the live demo</b></a> &nbsp;|&nbsp;
  <a href="https://huggingface.co/aaryan090606/hinglish-sentiment"><b>Get the model</b></a> &nbsp;|&nbsp;
  <a href="results/test.md"><b>Full test results</b></a>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/aaryan090606/hinglish-sentiment"><img src="assets/readme/demo.gif" alt="The demo reads four Hinglish sentences and shows the mood of each" width="800"></a>
  <br><sub>The last sentence is sarcastic, and the model gets it wrong. Sarcasm is still hard for it.</sub>
</p>

*Mizaaj* (मिज़ाज) means mood. The project reads Hinglish, which is Hindi in English letters mixed with English, and labels it negative, neutral or positive. The question: **can a small model we train ourselves match a large general one, and at what speed and cost?**

## Results

<!-- results -->
| Model | Macro F1 | 95% interval | F1 negative | F1 neutral | F1 positive |
| --- | --- | --- | --- | --- | --- |
| hing-roberta, average of 3 runs | **0.740** | 0.726 to 0.754 | 0.775 | 0.657 | 0.790 |
| hing-roberta, published run | **0.739** | 0.723 to 0.754 | 0.774 | 0.649 | 0.794 |
| hing-roberta, small version | **0.732** | 0.717 to 0.747 | 0.770 | 0.637 | 0.789 |
| Gemini, 24 examples | **0.735** | 0.719 to 0.750 | 0.784 | 0.611 | 0.809 |
| Gemini, short prompt | **0.707** | 0.691 to 0.724 | 0.772 | 0.546 | 0.803 |
| Qwen with LoRA, average of 3 runs | **0.706** | 0.693 to 0.720 | 0.734 | 0.611 | 0.773 |
| Simple baseline | **0.686** | 0.670 to 0.702 | 0.710 | 0.615 | 0.732 |
<!-- /results -->

![Macro F1 of every model with its 95% interval](assets/readme/results.svg)

- **hing-roberta and Gemini:** the difference is +0.006, with a 95% interval from -0.010 to +0.022. That is no clear difference, in either direction.
- **hing-roberta beat the rest clearly:** the small Qwen model, the baseline, and Gemini with a short prompt.
- **Gemini depends on its prompt:** it scored 0.735 with longer instructions and 24 example tweets, and 0.707 with a short prompt. We changed both things at once, so we cannot say which one helped.
- **Next to the original competition:** the best system there reached 75.0% weighted F1. Our published model has 73.5% here, but on a cleaned copy with fewer tweets, so the two are not directly comparable.

The comparison was fixed [before any test score existed](configs/final.yaml), and each model answered the test tweets once.

### They fail in different ways

![Share of each true label that hing-roberta and Gemini gave each answer](assets/readme/confusion.svg)

Gemini finds more of the negative and positive tweets, but it often calls neutral tweets negative. hing-roberta is better at leaving neutral tweets neutral.

## Size, speed and cost

<!-- speed -->
|  | hing-roberta | Small version | Gemini, 24 examples |
| --- | --- | --- | --- |
| Size | 1,112 MB | **280 MB** | runs at Google |
| Typical time for one comment | 19.9 ms | **7.8 ms** | 1,140 ms |
| Fee for 1,000 comments | none | none | $0.08 to $0.43 |
<!-- /speed -->

Our times are from an Apple M3 laptop processor, one comment at a time. Gemini's time includes the trip over the internet from India. Its fee uses the paid prices of 1 January 2027, with 20 comments in a request or one. In a browser the small version is slower, at roughly 55 to 95 ms on the same laptop.

Shrinking stores the weights as 8-bit numbers. It cost 0.007 macro F1 on the test tweets (95% interval -0.016 to +0.002). [More about size, speed and cost](results/ship.md).

## What we learned

**The newer model did not win.** Qwen3.5-0.8B is newer, but hing-roberta had already read a lot of Hinglish, which is probably why it did better. Qwen was best after two passes over the tweets, then got worse on new ones.

![Validation macro F1 after each pass over the training tweets](assets/readme/training.svg)

**Some "mistakes" may not be the model's fault.** We sorted 100 random mistakes of the published model by cause. Almost a third looked like wrong labels in the dataset.

![Causes of 100 mistakes](assets/readme/mistakes.svg)

<sub>An AI assistant suggested the causes, and a person reviewed all 100 and made the final choice. Seeing a suggestion can sway a person, so the shares are rough. <a href="results/errors.md">Details</a>.</sub>

**Other spellings made no clear difference.** Hinglish has no fixed spelling (*nahi*, *nahin*, *nhi*). Changing common words to other usual spellings in 1,844 test tweets had no clear effect on the score of any model we tested.

## How it works

```mermaid
flowchart LR
    A[18,920 tweets] --> B[Check for copies<br>between splits]
    B --> C[Train and tune<br>on validation tweets]
    C --> D[One final test<br>for every model]
    D --> E[Shrink to 280 MB]
    E --> F[Demo in<br>the browser]
```

| Model | What it is | How it was set up |
| --- | --- | --- |
| Simple baseline | Word and letter statistics with logistic regression | Settings chosen on validation tweets |
| hing-roberta | A language model already trained on Hinglish | All weights trained, 3 learning rates, 3 seeds |
| Qwen3.5-0.8B | A newer general language model | LoRA: only small added parts trained, 3 learning rates, 3 seeds |
| Gemini 3.5 Flash-Lite | A large general model from Google | 4 prompts compared on validation tweets |

## Limits

- The dataset kept only tweets where both annotators agreed, so real comments are probably harder.
- About a quarter of a small sample was not Hinglish. We kept such tweets in the test and [report them separately](results/test.md).
- Gemini may have seen this public dataset in its own training.
- We sent Gemini 20 tweets in each request, to stay inside the free limit. On 300 validation tweets we found no sign that this changes its score.
- Both trained models got the same small number of tuning runs. Qwen was best at the lowest learning rate we tried, so a lower one might help it.
- All models scored higher on the test tweets than on the validation tweets, so the test tweets are probably easier.
- The model often misses sarcasm and mixed feelings. Do not use it to make decisions about people.

## Run it yourself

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

### Charts and tables on this page

```bash
uv run python -m mizaaj.readme
```

## What is where

| Folder | What it holds |
| --- | --- |
| [`mizaaj/`](mizaaj) | All the code |
| [`configs/`](configs) | Every setting and rule |
| [`results/`](results) | Saved answers of every model, and the reports built from them |
| [`notebooks/`](notebooks) | Start the training on a free Kaggle GPU |
| [`space/`](space) | The demo page |
| [`tests/`](tests) | Tests, including the checks for copies between splits |
| [`docs/decisions.md`](docs/decisions.md) | What we chose, why, and what we rejected |
| [`reports/data_report.md`](reports/data_report.md) | What is in the dataset |

## Credit

Data: [SentiMixHinglishClassification](https://huggingface.co/datasets/sameerchoudhary67/SentiMixHinglishClassification) (CC BY 4.0), a cleaned copy of the Hinglish data from [SemEval-2020 Task 9](https://aclanthology.org/2020.semeval-1.100/) (Patwa et al., 2020). Base model: [hing-roberta](https://huggingface.co/l3cube-pune/hing-roberta) (CC BY 4.0) by L3Cube Pune.
