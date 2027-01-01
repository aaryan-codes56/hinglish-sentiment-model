# Decisions

What we chose, why, and what we rejected. Newest milestone last.

## Before Milestone 1: changes to the original plan (2027-01-01)

| Choice | Why | Rejected |
|---|---|---|
| Name the project Mizaaj | It means "mood", and its spelling varies, like the text we study | Bhaav: already the name of a Hindi emotion dataset |
| Gemini: send about 20 tweets per request on the full test set | About 300 requests cover two prompts, instead of about 6,000 | One tweet per request: about 12 days at 500 requests a day |
| Check on validation data that batching does not change Gemini's answers. If it does, score every model on the same 500-tweet subset, keeping the original class mix | Batching could make Gemini look better or worse than it is | Assuming batching is harmless |
| Time single-tweet Gemini requests separately | A batched request does not give a fair time per comment | Dividing batch time by 20 |
| Do not rely on temperature 0 for Gemini. Repeat a validation sample three times and report how often answers change | Google's documentation says Gemini 3.5 Flash-Lite ignores the temperature setting | Setting it and assuming the answers are repeatable |
| Compare models with the 95% interval of the paired difference | Two separate intervals can overlap even when the difference is real | "Overlapping intervals means no win" |
| Choose the model to publish on validation scores | Choosing on test scores would be tuning on the test set | Choosing on test scores |
| Report macro F1 and weighted F1 | The original competition ranked systems by weighted F1 | Macro F1 alone |

## Milestone 1: data (2027-01-01)

| Choice | Why | Rejected |
|---|---|---|
| Pin the dataset to one exact version | The numbers stay the same if the authors update it | Always using the latest version |
| Call two tweets near-copies at a similarity of 0.8 or more | We read training/validation pairs. Above 0.8 most were real copies; just below, many only shared a slogan or greeting | 0.7: removes more tweets that are merely similar |
| Compare sets of 5-character pieces | Simple to explain, copes with small spelling edits, and a pair's score does not depend on other tweets | TF-IDF weights: scores shift whenever rows are removed |
| Remove near-copies from training only | Validation and test must stay as published | Removing them from the test set |
| Estimate the share of non-Hinglish tweets from a labelled random sample of 200 | Gives an unbiased estimate with an interval | A rule based on rare words: it also flagged real Hinglish with unusual spelling |

## Milestone 2: baseline and scoring (2027-01-01)

| Choice | Why | Rejected |
|---|---|---|
| Write F1 ourselves and test it against hand calculations and scikit-learn | Short enough to explain, and fast enough to repeat thousands of times | Calling scikit-learn without checking it |
| Refuse prediction files that do not cover exactly the same tweets | Models scored on different tweets cannot be compared | Trusting the file |
| Try 12 settings for the baseline, including `C = 0.1` | After the first 9 runs the best was at the edge of the range (`C = 0.3`), so we looked one step further | Stopping at the edge, which could leave the baseline too weak |
| Split words on spaces only | The tweets are already split, and scikit-learn's default pattern drops emojis | The default pattern |
| Show an "always the most common label" row | It shows what a score with no understanding looks like | Only comparing trained models |
| Keep the test split out of every command so far | It is used once per final model, in Milestone 6 | Checking test scores along the way |
| Keep the code in `mizaaj/` at the top level and do not install it as a package | On a Mac with iCloud Desktop syncing, files in `.venv` get marked hidden and Python then ignores the installed link to the code | The `src/` layout from Milestone 1 |

## Milestone 3: hing-roberta (2027-01-01)

| Choice | Why | Rejected |
|---|---|---|
| Tune only the learning rate, with 3 values | It usually matters most, and it keeps GPU use small | A larger search over batch size, dropout and more |
| Keep the epoch with the best validation macro F1 | More training eventually fits noise in the training tweets | Always keeping the last epoch |
| Tune with one seed, then train the best setting with 3 seeds | 5 runs instead of 9, and still shows how much luck matters | 3 seeds for every learning rate |
| Cut tweets at 96 tokens | No training or validation tweet is longer, so nothing is lost and training is faster | 512, the model's maximum |
| Before the full run, check that the model can memorise 48 tweets | If it cannot, something is broken, and we find out in minutes | Finding out after hours of GPU time |
| Freeze the word embeddings in that check only | They hold most of the weights, and the laptop has 8 GB of memory | Freezing them in the full run |
| Use one GPU on Kaggle | Splitting batches over two GPUs changes the training slightly | Using both T4s for one run |

## Milestone 4: Qwen with LoRA (2027-01-01)

| Choice | Why | Rejected |
|---|---|---|
| Qwen3.5-0.8B-Base | Its text part supports classification in `transformers` 5.27.1, and its licence is Apache 2.0 | Qwen3-0.6B: older, kept as a fallback |
| Load only the part that reads text | The published model also reads images, which we do not need | Loading all of it |
| Put LoRA pieces on both kinds of attention and on the feed-forward layers | 18 of the 24 layers use the newer linear attention, with different layer names. The usual list (`q_proj`, `v_proj`) would miss them | Only the usual attention layers |
| Higher learning rates than hing-roberta (1e-4 to 4e-4) | Only the small new pieces learn, and they start with no effect | The same rates |
| The same number of runs, seeds, epochs and tweets as hing-roberta | Keeps the comparison fair | A larger search for one of them |
| Test that padding never changes a prediction | Models that read left to right can be confused by padding | Assuming it works |
| Use 24 tweets in batches of 4 for the quick check, and clear unused memory after each step on a laptop | With 48 tweets in batches of 8, Qwen filled 8 GB of memory and each step took about a minute | Skipping the laptop check |
| Recalculate values during training instead of storing them (`save_memory`) | The first Kaggle run failed. Measured on the real model, a batch of 32 with the longest tweets would need about 19 GB in half precision, and the GPU has 16 GB | Smaller batches: would differ from hing-roberta |
| The quick check on a GPU also tries the largest real batch | The first version used only small batches, so it passed and the full run then failed | Checking small batches only |

After the run: Qwen's best learning rate was the lowest of the three we tried, so a lower one might
score a little higher. We kept to the planned three, the same number as hing-roberta. This is a
limitation of the comparison. The numbers are in [results/validation.md](../results/validation.md).

## Milestone 5: Gemini (2027-01-01)

These rules were written before any request was sent.

| Choice | Why | Rejected |
|---|---|---|
| Compare 4 prompts (2 without examples, 2 with) on the same 500 validation tweets | A small budget, like the other models | Rewriting the prompt until the score looks good |
| Take the best prompt with examples and the best one without to the final test | The plan compares zero-shot and few-shot | Only the best one |
| Choose examples at random from training, equally per label | Picking them by hand could favour Gemini or hurt it | Hand-picked examples |
| Batching is allowed only if the 95% interval of the paired difference includes 0, on 300 tweets sent both ways | Decided in advance, so we cannot bend it later. With 300 tweets only a fairly large change would show, so we also report how often the answers agree | Assuming it is harmless |
| Fixed reply format, with a number for each tweet | A skipped tweet cannot shift the other answers | Reading a list in order |
| Missing, unknown or double answers count as wrong, and are not asked again | Asking again until it works would flatter Gemini | Retrying bad answers |
| Turn off the library's hidden retries and count every attempt | By default it sends a failed request up to 5 times, which can use up the daily quota | The default |
| Thinking level "minimal" | It is the model's default, and Google suggests it for classification | Higher levels: slower, and they cost more |

After the run: the batching rule was met, so the final test sends 20 tweets per request. The
prompts that go to the final test are `few-shot-24` and `zero-shot-short`. The numbers are in
[results/gemini_validation.md](../results/gemini_validation.md).

## Milestone 6: final test (2027-01-01)

These rules were written before any test score existed. The settings are in `configs/final.yaml`.

| Choice | Why | Rejected |
|---|---|---|
| Main comparison: hing-roberta, averaged over its 3 seeds, against Gemini with 24 examples | One question, fixed in advance. An average does not depend on a lucky seed | Picking the comparison after seeing the scores |
| Publish hing-roberta seed 42 | It has the best validation score | Choosing by test score |
| Save all answers first and score them together at the end | Nobody can react to early scores | Looking at each model as it finishes |
| A loaded model must repeat at least 99% of its saved validation answers | Catches a wrong or damaged model before it sees the test tweets | Assuming the files are right |
| Spelling test: a fixed list of 43 words, each spelling used in at least 20 training tweets | These are spellings people really use, so the meaning stays the same | Random typos, or rules that can create a different word |
| Score the spelling test only on tweets that changed | Unchanged tweets would hide the effect | All tweets |
| Spelling test for Gemini with one prompt only | 447 requests fit in one day of the free tier | Both prompts: two days |
| Show scores for tweets with and without a common Hindi word | About a quarter of the sampled tweets are not Hinglish. On those 200 tweets, 45 of the 56 that the rule marked as having no Hindi word were English | Removing tweets from the test set |
| Error analysis on 100 random mistakes of the published model, one main cause each | A random sample lets us estimate the share of each cause | Picking interesting mistakes |
| An AI assistant suggests the cause of each mistake, and a person reviews it and makes the final choice | Faster than starting from nothing. Seeing a suggestion can sway the person, so the report says how the labels were made | The first plan: a person labels all 100 without help |

After the review: the first 10 mistakes were labelled by a person before any suggestion was shown, and 6
of those 10 matched the AI's choice. With suggestions shown, 87 of the other 90 matched. So the suggestions
probably swayed the choices, and the shares of each cause are rough.

During the run: Gemini's servers were busy and 43 requests failed. Each was sent again until it got an
answer, and no answer was asked for twice. Failed requests count towards our own daily cap, so the run
stopped 10 requests early. We raised the cap from 480 to 500, which is Google's own limit, and finished
the same day. The prompts and the model did not change.

All models score higher on the test tweets than on the validation tweets, the simple baseline included.
So the test tweets are probably easier, and scores from the two sets should not be compared directly.

## Milestone 7: small version and demo (2027-01-01)

These rules were written before the small version had any score. The settings are in `configs/ship.yaml`.

| Choice | Why | Rejected |
|---|---|---|
| Store weights as 8-bit numbers and use the first version that loses at most 0.01 macro F1 on validation | One simple rule, fixed in advance. Only the chosen version answers the test tweets, once | Trying many versions and keeping the best test score |
| Export with PyTorch's own ONNX exporter | It works with `transformers` 5.27.1 | `optimum-onnx` 0.1.0: needs `transformers` below 4.58 |
| The exported model must repeat at least 99% of the saved validation answers | Catches a wrong download or a broken export | Assuming it worked |
| The demo runs in the visitor's browser, on a static page | Hugging Face now needs a paid plan for demos that run on its servers. Static pages are free. What people type never leaves their device | A Gradio app on a server |
| Ask before downloading the model in the demo | It is about 280 MB, which matters on mobile data | Starting the download when the page opens |
| Save the small version's answers to four example sentences in the page | Visitors can see how it works without the download. The page says that these answers were saved | An empty page until the model is loaded |
| Replace names and links in the demo, like in the training tweets | The model never saw real names or links | Sending the text as typed |
| Time the same 300 validation tweets that Gemini answered one at a time | The same work for every model | New tweets |

After the run: the plain `int8` version lost just under 0.01 on validation, so the rule chose it and the
finer version was not tried. On validation the small drop is real: its interval does not include 0. The
speed test was run again because the computer was very busy the first time. The numbers are in
[results/ship.md](../results/ship.md).

## Milestone 8: write-up (2027-01-01)

| Choice | Why | Rejected |
|---|---|---|
| The README's tables and charts are built by `mizaaj/readme.py`, and a test compares the main numbers in its text with the saved results | A number cannot change in one place only | Typing numbers by hand |
| Rebuild every report from a fresh copy of the public repo | It shows that the commands work for someone else | Trusting the copy on one laptop |
| Say that Gemini depends on its prompt, not that examples help | The better prompt also had longer instructions, so we cannot separate the two | A stronger claim |

The fresh copy rebuilt every report. One line was different: Gemini's validation report showed the wrong
last day, because it also counted the replies from the final test. That is fixed and tested.
