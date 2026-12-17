# Final Pipeline: key results

Aggregates only: nothing here is class text. Intervals are 95%, from resampling whole classes.
The files behind each table are in [`results/`](results/).

## 1. Brady-GPT against Watson-GPT (run of 14-15 December 2026)

Watson-GPT is trained by Brady-GPT's recipe on the professor's class turns. Both models are
scored on turns neither trained on: 675 of my spoken answers in 85 classes and 807 of the
professor's turns in 10 classes. "Own turns only" is variant A; "with classmates" is variant B,
my final configuration from Pipeline 2 and its mirror.

### 1.1 Loss on held-out turns (lower is better)

| Model | On my answers | On the professor's turns |
|---|---|---|
| Pretrained (OLMo 3 7B) | 3.055 | 2.842 |
| Brady-GPT, own turns only | 2.646 | 2.738 |
| Watson-GPT, own turns only | 2.866 | 2.487 |
| Brady-GPT, final (with classmates) | 2.613 | 2.622 |
| Watson-GPT, with classmates | 2.655 | 2.482 |

Each model is best on its own person. The gap is large for the own-turns versions and small for
the with-classmates versions, which share most of their training text.
File: `results/head_to_head_loss.csv`.

### 1.2 Who said it?

A held-out turn is given to both models; the difference in how likely each finds it is the score.
AUC, where 0.5 is chance:

| Test | AUC |
|---|---|
| Own-turns models, likelihood difference | 0.962 (0.945 to 0.976) |
| With-classmates models, likelihood difference | 0.855 (0.817 to 0.884) |
| Naive Bayes on words | 0.957 (0.942 to 0.972) |
| Logistic regression on character n-grams | 0.950 (0.930 to 0.969) |

The language models do not beat a bag-of-words classifier at telling the two of us apart.
File: `results/who_said_it.csv`.

### 1.3 Is it just utterance length?

| Test | AUC |
|---|---|
| Length alone (log words) | 0.593 (0.541 to 0.647) |
| Length and seven surface features | 0.753 (0.705 to 0.794) |
| Own-turns models, on turns matched for length | 0.957 (0.934 to 0.976) |
| With-classmates models, on turns matched for length | 0.841 (0.786 to 0.876) |

The surface features are mean word length, questions per sentence, first person singular and
plural per word, fillers, hedges and "like" per word. Length carries little of the separation;
within turns of matched length the models separate us almost as well as on all turns.
Files: `results/who_said_it.csv`, `results/who_said_it_by_length.csv`.

### 1.4 Speech patterns, real and generated

| Text | Median words | "like" per 1,000 words | Hedges per 1,000 | Fillers per 1,000 | Questions per 100 words |
|---|---|---|---|---|---|
| Me, real test answers | 59 | 47.5 | 11.1 | 5.4 | 1.1 |
| Brady-GPT on my prompts | 66 | 49.7 | 11.9 | 4.9 | 1.2 |
| The professor, real test turns | 93 | 20.3 | 5.8 | 9.1 | 2.1 |
| Watson-GPT on his prompts | 98 | 22.8 | 5.1 | 9.3 | 2.0 |
| Watson-GPT on my prompts | 61 | 20.2 | 5.5 | 8.8 | 2.1 |

Each model reproduces its person's rates. Watson-GPT answering my prompts keeps his rates, so the
style comes from the model and not from the prompt. (Brady-GPT rows are the final model; Watson-GPT
rows are the own-turns model.)
File: `results/speech_patterns.csv`.

### 1.5 Can generated turns be told from real ones?

A classifier trained to separate each model's answers from the real turns on the same prompts
reaches AUC 0.638 (0.607 to 0.671) for Brady-GPT and 0.649 (0.621 to 0.676) for Watson-GPT with
classmates; 0.668 and 0.684 for the own-turns versions. Length alone gives 0.49 to 0.52.
File: `results/head_to_head.json` (`generations`).
