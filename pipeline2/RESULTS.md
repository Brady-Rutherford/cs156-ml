# Pipeline 2: key results of the 3 December 2026 run

The test split (1,025 of my answers in 93 classes; 675 of them spoken, in 85 classes) was scored
once, at 02:27-03:48 CET on 3 Dec (the "like" check followed, to 03:52), after the plan in [`pod/PREREG.md`](pod/PREREG.md) was written
down. Every difference is paired answer by answer; intervals are 95%, from resampling whole
classes. Aggregates only: nothing here is class text.

**Final configuration, declared before the test:** Brady-GPT = DPO-B (variant B, LoRA fine-tuning
then SPIN DPO), the whole class so far in the prompt, temperature 1.0, no "like" penalty.

## 1. How well each model predicts what I actually said (loss; lower is better)

| System | Loss | Perplexity | Against Brady-GPT as trained |
|---|---|---|---|
| Pretrained only (base OLMo 3 7B) | 2.996 | 20.0 | +0.364 (+0.338 to +0.391) |
| Pretrained + 8 of my past answers in the prompt | 2.867 | 17.6 | +0.235 (+0.208 to +0.259) |
| Variant A, my data only (DPO-A) | 2.649 | 14.1 | +0.017 (+0.012 to +0.022) |
| **Brady-GPT as trained (DPO-B)** | **2.632** | **13.9** | |
| Before DPO (SFT-B) | 2.619 | 13.7 | -0.014 (-0.014 to -0.013) |

- **Fine-tuning is the large effect.** The pretrained model predicts my answer better than
  Brady-GPT on 2% of the 1,025 answers.
- **Prompting gets about a third of the way.** Eight of my most relevant past answers in the
  prompt lower the pretrained model's loss by 0.129 (0.114 to 0.148), and it is still 0.235 behind.
- **Classmates' answers help predict me.** Variant B beats variant A by 0.017 overall and by 0.033
  (0.027 to 0.040) on spoken answers.
- **DPO costs a little exact-word accuracy,** as on validation: SFT-B is better on 90% of answers,
  by 0.014.
- **The whole class in the prompt helps without retraining.** On the 675 spoken answers the loss
  falls from 2.613 to 2.503, a difference of -0.110 (-0.130 to -0.091), better on 80% of them.
  On validation the same change gave -0.095.
- **By kind of answer** (Brady-GPT as trained): spoken 2.613, pre-class work 2.262, polls 3.067.
- **Against validation** (2.586 overall): spoken 2.613 on test against 2.609, polls 3.067 against 3.084,
  pre-class work 2.262 against 2.054. The 0.046 gap is the pre-class work answers; the spoken and
  poll answers are predicted as well on test as on validation.

## 2. Does it sound like me? (generated answers, 675 spoken asks, one answer each)

| System | "like" per 1,000 words | Median length vs mine | Cut off at 256 tokens | Detector AUC | Called "me" by the voice classifier |
|---|---|---|---|---|---|
| Me (real answers) | 47.4 | 1.00x (60 words) | | | 72% |
| Classmates (real answers) | | | | | 19% |
| Pretrained only | 4.9 | 2.02x | 38% | 0.980 | 15% |
| Pretrained + 8 examples | 15.9 | 2.63x | 40% | 0.937 | 31% |
| DPO-A | 49.1 | 1.10x | 9% | 0.671 | 80% |
| SFT-B | 49.7 | 1.12x | 10% | 0.638 | 74% |
| Brady-GPT as trained | 49.3 | 1.05x | 7% | 0.620 | 74% |
| Brady-GPT, final (whole class in the prompt) | 47.2 | 1.18x | 11% | 0.666 | 66% |

- **Detector AUC**: a classifier trying to tell a system's answers from my real answers to the same
  asks. 0.5 means it cannot; the pretrained model is spotted almost every time (0.98), Brady-GPT
  much less often (0.62).
- **Voice classifier** (trained on train-split real answers, mine against classmates'; AUC 0.836
  on real test answers): it calls 72% of my real answers mine and 74% of Brady-GPT's.
- **Meaning**: Brady-GPT's final answers are closer to my real answer than to an unrelated answer
  of mine 80% of the time (pretrained only: 68%). They share 8.4% of content words with my real
  answer (3.6% with an unrelated one): it gets the topic and the voice more often than my point.
- **Loops**: 6.5-8% of the fine-tuned models' answers repeat a word three or more times in a row
  at temperature 1.0 (pretrained: under 2%).

## 3. Voice score on test

The same answer scored under "Answer as: Brady" and under "Answer as: a classmate". AUC, my 675
spoken test answers against 675 classmates' test answers: **DPO-B 0.832 (0.807 to 0.856)**, SFT-B
0.836 (0.811 to 0.860). On validation it was 0.839. Variant A has no classmate tag; its score
(fine-tuned minus base) gives 0.610 (0.575 to 0.642).

## 4. The "like" check

With my real words as the prefix, how many "like" tokens does each model expect, against how many
I really said (618 validation spoken answers)?

| Model | Expected / actual |
|---|---|
| DPO-B | 0.99 (0.95 to 1.02) |
| SFT-B | 0.99 (0.95 to 1.02) |
| DPO-A | 1.00 (0.97 to 1.04) |
| Pretrained only | 0.89 (0.86 to 0.92) |

**Training did not inflate "like".** The fine-tuned models are calibrated on my words. At
temperature 1.0 on the test asks, Brady-GPT's generated answers say "like" 47.2 times per 1,000
words against my 47.4, so the overuse seen earlier at temperature 0.8 is not there. No penalty and
no retraining is needed for it.

## 5. The hand-raise models of Pipeline 1, cross-validated and on larger embeddings

Five folds by whole class, settings frozen to Pipeline 1's, 446 classes, 2,674 raises. Every
embedding was rebuilt on the pod from the same masked tables, with the same folds, code and
hardware. Final model = MLP + TCN; the score is AP within a session (random: 0.024).

| Embedding | Trained on my data? | AP within session (95%) | Raises warned | Warnings right |
|---|---|---|---|---|
| `bge-small` (Pipeline 1's) | no | 0.069 (0.062 to 0.076) | 136 | 6.4% |
| `bge-large` | no | 0.076 (0.069 to 0.085) | 154 | 6.8% |
| `bge-large` adapted to my class text, one encoder per fold | yes, no labels | 0.078 (0.070 to 0.086) | 182 | 7.3% |
| the same, one encoder adapted on all classes (transductive) | yes, no labels | 0.079 (0.070 to 0.088) | 183 | 7.6% |

Paired differences on the same classes (2,000 session resamples):
- **bge-large minus bge-small: +0.007 (+0.003 to +0.011)**, above zero in every resample and in
  every fold. The gain comes through the content MLP (0.055 to 0.066); the trees do not change.
- adapted (per fold) minus bge-large: +0.001 (-0.003 to +0.006). Not established.
- adapted (per fold) minus bge-small: +0.008 (+0.004 to +0.013).

Against Pipeline 1's own number: its single test split gave 0.076 (0.059 to 0.096) on 86 classes;
cross-validation with the same embedding gives 0.069 on 446. More training classes per model did
not raise the score; a larger pre-trained embedding did.

**The adapted encoder**: `bge-large` fine-tuned for one pass on about 276,000 pairs of consecutive
fragments of my classes (each fold's encoder on that fold's training classes only), with no
hand-raise label. On classes it never read, it finds the true next fragment among 1,000
candidates 19.0% of the time, against 12.1% before (top-10: 40.8% against
26.2%). So it did learn my classes' text; that did not turn into a hand-raise gain that can be
separated from noise. The encoder adapted on all classes at once scores about the same, so reading
the test classes' text did not inflate the result. Details:
[`results/encoder_adaptation.json`](results/encoder_adaptation.json). The six encoders are in a
private Hugging Face repo.

## Checks before the test set was opened

- Privacy gate: 9 data files, 0 definite name hits.
- vLLM against plain Transformers on 30 prompts: mean difference 0.0023 (limit 0.01), signed
  +0.0006 (limit 0.005), the same on prompts over 8,192 tokens.
- The pod scripts' self-test: 91 of 91 checks.
- One incident: vLLM aborted while shutting down after the first scoring job had written all
  4,750 scores. The scores were complete and valid and were kept; nothing was rescored.
