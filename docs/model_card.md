---
license: cc-by-4.0
language:
  - hi
  - en
base_model: l3cube-pune/hing-roberta
datasets:
  - sameerchoudhary67/SentiMixHinglishClassification
library_name: transformers
pipeline_tag: text-classification
metrics:
  - f1
tags:
  - hinglish
  - code-mixed
  - sentiment-analysis
  - onnx
widget:
  - text: kya mast gaana hai yaar, dil khush ho gaya
---

# Hinglish sentiment

This model reads Hinglish (Hindi in English letters, mixed with English) and labels it
**negative**, **neutral** or **positive**. It is
[hing-roberta](https://huggingface.co/l3cube-pune/hing-roberta), fine-tuned on Hinglish tweets.

[Try it in your browser]({space_url}), or see the [code, tests and full results]({github}).

## Results

On {tweets} test tweets that were not used for training or tuning:

| Model | Macro F1 |
| --- | --- |
| This model | {full_f1} |
| This model, small version ({small_mb} MB) | {small_f1} |
| Gemini 3.5 Flash-Lite with 24 examples | {gemini_f1} |
| Simple baseline (TF-IDF and logistic regression) | {baseline_f1} |

The gap to Gemini is too small to say which one is better. The
[full results]({github}/blob/main/results/test.md) include 95% intervals and every other comparison.

## Use

```python
from transformers import pipeline

classify = pipeline("text-classification", "{model_id}")
classify("yaar aaj ka din bahut acha tha")
```

The small version for browsers and CPUs is `onnx/model_quantized.onnx` (8-bit weights). In the
training tweets, names were replaced by `@USER` and links by `HTTPURL`. Do the same with your text.

## Limits

- It learned from tweets, many about politics. Other kinds of text may give worse results.
- The dataset only kept tweets where both annotators agreed, so real comments are probably harder.
- In a review of 100 of its mistakes, sarcasm and mixed feelings were two of the causes.
- About a quarter of a sample of the tweets was not Hinglish at all.
- Confidence is not the chance of being right.
- The small version was tested on an Apple M3. Scores on other processors can differ slightly.
- Do not use it to judge, rank or monitor individual people.

## Training

About 13,000 tweets, 4 epochs, learning rate {learning_rate}, batch size {batch_size}, seed {seed},
on one free Kaggle GPU. The learning rate and the epoch were chosen on validation tweets.

## Credit

- Data: [SentiMixHinglishClassification](https://huggingface.co/datasets/sameerchoudhary67/SentiMixHinglishClassification)
  (CC BY 4.0), from [SemEval-2020 Task 9](https://aclanthology.org/2020.semeval-1.100/)
  (Patwa et al., 2020)
- Base model: [hing-roberta](https://huggingface.co/l3cube-pune/hing-roberta) (CC BY 4.0) by L3Cube Pune
