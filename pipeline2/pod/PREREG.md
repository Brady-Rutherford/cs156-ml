# Pipeline 2 pod run: what was fixed before any result

Written 3 Dec 2026, while the pod was being set up and before any test answer was scored.
The code that applies these rules is in this folder (`build_jobs.py`, `run_jobs.py`, `analyze.py`).

## 3 Dec, short run (what is run today)

**The test set is opened once.** Brady-GPT's test split (1,025 of my answers in 94 classes, 675 of
them spoken) has never been scored. `build_jobs.py test` refuses to build once a test output
exists, and `run_jobs.py test` refuses a second, different test run.

**Final configuration, declared from earlier evidence, not from today's run:**

| Setting | Value | Evidence |
|---|---|---|
| Model | DPO-B (`dpobest-B`: variant B, SFT then SPIN DPO) | chosen 3 Nov on validation and my blind picks |
| Prompt | `full`: the whole class before the ask | context test, 3-4 Nov: loss -0.095 against the trained window on 618 validation answers |
| Temperature | 1.0 | the 40-question test on the Mac's 8-bit copy: closest vocabulary, fewest loops |
| "like" penalty | none (bias 0) | not tuned today; the penalty grid is Final Pipeline work |

As a file: `{"prompt": "full", "temperature": 1.0, "like_bias": 0}`.

**Systems, all on the same test asks:**

| System | Model | Prompt | Scored (loss on my real answer) | Generates (spoken asks) |
|---|---|---|---|---|
| Pretrained only | base OLMo 3 7B | `window` (as trained) | all 1,025 rows | yes |
| Pretrained + 8 examples | base OLMo 3 7B | `fewshot8`: my 8 most relevant train answers as earlier chat turns | all 1,025 rows | yes |
| SFT only | SFT-B | `window` | all 1,025 rows | yes |
| Variant A | DPO-A | `window` | all 1,025 rows | yes |
| Brady-GPT, as trained | DPO-B | `window` | all 1,025 rows | yes |
| **Brady-GPT, final** | DPO-B | `full` | the 675 spoken rows | yes |

The 8 examples are picked by `retrieve.py`'s own score (BM25, `bge-small` similarity, a shared
LO/HC, a grade bonus), from train rows of other classes. `bge-small` and not `bge-large`: it is
the encoder `retrieve.py` was built with and the one on the Mac; the manifest records it.

Sampling for every system: temperature 1.0, top-p 0.95, up to 256 new tokens, one answer per ask,
one seed per ask shared by all systems. Generation stops at the end-of-text token, at another
speaker's line (`Professor:`, `Student N:`, `Speaker:`, `Brady:`) or at a chat marker.

**Metrics.**
- **Loss:** mean -ln p per token of my real answer. Every comparison is paired answer by answer,
  with a 95% interval from resampling whole classes (2,000 resamples).
- **Loss is reported twice:** with and without the final end-of-text token. The base model was
  never trained to end an answer, so the second number is the fair one for it; both are shown.
- **Headline comparisons:**
  - pretrained only vs Brady-GPT as trained (what fine-tuning bought);
  - pretrained + 8 examples vs Brady-GPT as trained (prompting vs fine-tuning);
  - SFT-B and DPO-A vs Brady-GPT as trained;
  - `full` vs `window` for Brady-GPT on the spoken rows.
- **Generated answers:** my habits per 1,000 words ("like", "I think", "So" at sentence start,
  "yeah / yep") against my rate on the same asks; median length against mine; share cut off at 256
  tokens; share stuck in a loop; share ended by a stop rule; content-word overlap with my real
  answer and with an unrelated answer of mine; share closer in meaning to my real answer than to an
  unrelated one (bge-small, and bge-large if it is on the Mac).
- **Voice AUC (test), added 3 Dec 02:15 CET, before any test answer was scored.** My 675 spoken
  test answers against an equal draw of classmates' test answers (seed 0). For the B models the
  score is ln p(answer | "Answer as: Brady") minus ln p(answer | "Answer as: a classmate"), per
  token; for variant A it is ln p under DPO-A minus ln p under the base model, prompt as stored.
  AUC with a 95% interval from resampling whole classes. On validation (3 Nov) it was 0.839 on
  300 against 300, with a pass mark of 0.80.
- **Detector AUC**, per generating system: character n-grams (2-4) into a logistic regression,
  5 folds grouped by class, telling that system's answers from my real answers to the same asks.
  0.5 means it cannot tell them apart; near 1 means the system is easy to spot.
- **"Sounds like me"**: the same kind of classifier, trained on train-split real answers (mine
  against a seeded draw of three classmates' answers per one of mine), checked by its AUC on real
  test answers, then applied to each system's answers: mean P(me) and the share it calls mine.
- **Perplexity** (e to the loss) beside each loss, and the share of my answers each model
  predicts better than the model it is compared with.
- **Eye test**: 30 spoken test asks drawn with seed 0, shown for all six systems next to my real
  answer. An ask is replaced by the next one in the seeded order only if the name scan or the
  12-word copying check fails on the text shown. Nothing is picked by hand.
- **The "like" check** (validation split, the four models, teacher forcing on the `window` prompt):
  expected "like" tokens under my real words against the actual count. Expected / actual near 1
  means the model is calibrated on my words and the overuse builds up in free generation; well
  above 1 means training inflated it. No decision in today's run depends on it.

**Not run today (Final Pipeline):** the "like" penalty grid, retrieval of my past answers into the
prompt, pre-class work on / off, the "my turn" pass against Pipeline 1, any retraining.

## The validation stage (built, not run today)

`build_jobs.py val` and `analyze.py val` stay in the repo for the Final Pipeline. Their rules,
also fixed in advance:

1. **Prompt:** `full`. `full_retr2` (my 2 most relevant past answers added) replaces it only if its
   paired loss difference against `full` has a 95% interval entirely below 0.
2. **Temperature:** 1.0, unless on the chosen prompt at bias 0 it gives more looping answers or
   more cut-off answers than 0.8 by more than 2 points of answers.
3. **"like" bias:** the grid value (0, -0.25, -0.5, -0.75, -1.0, -1.5) whose "like" rate per 1,000
   words is closest to mine on the same asks, at the chosen prompt and temperature. A tie goes to
   the value nearer 0. If a bias of -100 on the first 40 asks does not remove every "like", the
   bias is not being applied and the choice is 0.
4. **Pre-class work:** reported, not chosen: loss with and without the `My pre-class work` line,
   on the rows that have one.
