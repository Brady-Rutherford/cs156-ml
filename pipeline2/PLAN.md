# Pipeline 2 plan: Brady-GPT, compared against On Cue

*3 Dec 2026, last updated 01:30 CET. CS156 Second Pipeline (Forum assignment 2490701): due 30 Nov, **closes
Thu 3 Dec 23:00 UTC (midnight CET)**, 15%, scored on #cs156-MLFlexibility. Nothing submitted yet,
so it will carry a late flag either way: submit as early as the work allows. The assignment text,
Pipeline 1 feedback and Session 20 readings are in `pipeline2/private/` (gitignored).*

**Scope (Brady, 3 Dec):** the assignment *is* Brady-GPT, with all the LoRA fine-tuning work. The
hand-raise model is not rebuilt: Brady-GPT is used once, as a comparison against Pipeline 1's model.

## 0. The fine-tuning session: Session 20

**CS156 Session 20, "Networks 2: Transfer Learning", Tue 17 Nov 2026** (Forum class 105096). Not
21-23: Session 21 (19 Nov) was "Review 2: Unit 2 Synthesis and Assignment 2 Prep", Session 22
(1 Dec) was Hidden Markov models (Forum marks me absent), and Sessions 23 (Attention) and 24
(Transformer LLMs) haven't happened yet. Unit 2 = Sessions 11-21.

Its readings, downloaded to `pipeline2/private/readings/session20/`:

| # | Reading | What the professor asked us to take from it |
|---|---|---|
| 1 | Ruder (2017), *Transfer Learning: Machine Learning's Next Frontier* | why deep nets are suited to being fine-tuned |
| 2 | Olah (2015), *Visualizing Representations* | are learned representations general-purpose? |
| 3 | Ruder (2019), *The State of Transfer Learning in NLP* | the shift from training from scratch to pretrain-then-fine-tune |
| 4 | Howard & Ruder (2018), *ULMFiT* (skim) | the language-modelling objective learns general representations |
| 5 | Brown et al. (2020), *GPT-3* (skim) | very large nets learn representations useful for many tasks |
| 6 | Radford et al. (2018), GPT-1 (optional) | ULMFiT's recipe with a Transformer |
| 7 | Radford et al. (2019), GPT-2 (optional) | |

Brady-GPT is this session's recipe at 7B scale: a pretrained LM (OLMo 3 7B), then fine-tuning on
a small personal dataset (2,950 of my answers). LoRA, DPO and SPIN were not covered in class, so
they get equations (§2, item 5).

## 1. Does Brady-GPT, as it stands, meet the brief?

On substance, yes: it is transfer learning (Session 20) with real preprocessing and many
comparisons. As a submission, not yet. These gaps are all fixable today:

| Requirement | Today | Fix |
|---|---|---|
| Unit-2 method | Yes: fine-tuning a pretrained 7B (Session 20) | Say so, cite the readings |
| Extension of Pipeline 1 | Partly: built on On Cue's transcripts and split, never compared with it | §3: one comparison against P1's model |
| ≥ 3 comparison conditions | Yes (1B/7B, A/B, SFT/DPO, prompt variants) | Add pretrained-only vs fine-tuned (§2, item 9) |
| Pipeline diagram (1 image) | ASCII only | Draw it |
| Equations for models not in class | LoRA only | DPO, length-normalized DPO + SFT term, SPIN |
| Equations for novel metrics | In words | Voice score + AUC, word-mix distance, the gates |
| Learning figures | 3 loss numbers per run | Per-step loss is in `runs/pod-2026103*.log`, `pod-2026110*.log` (890 logged loss entries): plot it |
| Final-performance figures | In a private Claude doc | Re-plot in the notebook |
| Notebook with all outputs, public repo | **No**: notebooks are saved without outputs (privacy) | New notebook that loads only aggregate results and keeps its outputs |
| Held-out test | 1,025 test answers never scored | Score once |
| Discussion, references | Partial | §2, items 10-11 |

Also: the write-up doc still says `experiments/minerva-gpt/`; the folder is now `brady-gpt`.

## 1b. Where Pipeline 1's feedback is answered

The grader's note (score 4): "re-run your classifiers on a pre-trained embedding ... a much better
representation of the content of the conversations. This can also be combined with ... your
knowledge evidence from other sources (e.g., assignments, or PCW)."

| The note | Where it is answered | When |
|---|---|---|
| Pre-trained embedding for the classifiers | Pipeline 1's models on `bge-large` instead of `bge-small`, 5-fold (§3d) | today |
| | Brady-GPT's "my turn" score: a pretrained 7B, fine-tuned on me, reading the whole class (§3) | today |
| | The 7B's internal state as the classifier's input | Final Pipeline |
| Knowledge evidence: PCW | Hand-raise: my PCW re-embedded with `bge-large`, then the same model with the PCW inputs removed (§3d) | today |
| | Brady-GPT: my answers scored with and without my PCW in the prompt (§3g) | today |
| Knowledge evidence: assignments | **Intentionally not used** (Brady, 31 Oct and 3 Dec): an assignment says nothing about what happens in a class. One sentence in the write-up. | not planned |

PCW is already an input of both models. Brady-GPT: a "My pre-class work" line is in 333 of the 618
validation prompts for spoken answers (323 of 675 on test). Hand-raise model: my pre-class answers
are one of the MLP's five vectors. Today only adds the measurement of what it contributes.

Pipeline 1 did use a pretrained embedding (`bge-small`), fed to a 25,473-parameter model. The
write-up says so in one sentence, then shows the larger one. The brief asks to "fix any elements
you got feedback on", so this table goes near the top of the write-up.

## 2. Section by section (the assignment's Suggested Format)

Reused vs new, flagged in the write-up as the brief asks:
- **Reused from Pipeline 1:** On Cue ingest, transcripts, name masking, class split, and P1's final model and metrics.
- **New for Pipeline 2:** Brady-GPT (built 28 Oct-4 Nov, never graded) and today's added measurements.

1. **The clever thing** (2 paragraphs, 1 image).
   - Pipeline 1 asked *when* I speak. Pipeline 2 builds a model of *what* I say, by transferring a 7B language model onto three years of my class answers.
   - Then it asks Pipeline 1's question back: does a model that learned what I say also know when it's my turn?
   - Image: one held-out moment, synthetic or fully masked, showing the base model's answer vs Brady-GPT's vs mine. Aggregate-safe or written by hand.
2. **Pipeline diagram** (1 image).
   - On Cue (grey, reused) → masked class transcripts + PCW + polls → ask→answer pairs.
   - OLMo 3 7B base (pretrained) → LoRA SFT (variants A/B) → SPIN DPO → Brady-GPT.
   - Branches: (a) evaluation gates and test score; (b) the "who speaks next" score → comparison with P1.
3. **Data** (1-2 paragraphs).
   - On Cue's 477 Deepgram transcripts (reused), now 493 usable classes, with 9 added today (§4).
   - Brady-GPT's examples: 2,950 of my answers (1,886 spoken, 548 PCW, 516 polls) in 286 train classes, plus 15,588 tagged classmates' turns for variant B.
   - Masking with two passes, the privacy gate (0 definite hits), and the prompt format.
   - The shared class split: validation and test are classes Brady-GPT never saw.
4. **Repository.**
   - `cs156-ml/pipeline2/`: the new notebook with outputs, the comparison code, this plan.
   - Links to `ai_lab/experiments/brady-gpt` at a pinned commit for the training code, and to `pipeline1/` for the reused part.
   - The fine-tuned weights are private on Hugging Face; say so. The base model is public.
5. **Equations for models not covered in class.** All the LoRA work goes here and in section 3.
   - **LoRA:** h = W x + (α/r) B A x with r = 16, α = 32, B initialised at 0. That is 224 adapters on all 7 linear layers of all 32 blocks: 39,976,960 trainable numbers, 0.55% of 7.3B. Attention (q, k, v, o) holds 42% of them and the MLP (gate, up, down) 58%.
   - **DPO**, then the length-normalized form with the SFT term (β = 0.1, LR 2.5e-5).
   - **SPIN's pairs:** chosen = my real answer, rejected = the SFT model's own answer.
   - Context: OLMo 3's sliding-window attention (24 of 32 layers see 4,096 tokens), which is why the context test mattered.
6. **Novel metrics.**
   - Voice score V(y) = log p(y | Brady) − log p(y | classmate), and its AUC (0.839, pass mark 0.80).
   - Word-mix distance.
   - The drift gate (median length 0.5-1.5x mine, ≤ 25% cut off).
   - The memorization gap and the regurgitation check (12-word runs).
   - The comparison's score S(t) (§3).
7. **Learning figures.**
   - SFT and DPO loss per logged step for 1B and 7B, A and B, from the pod logs (890 logged loss entries).
   - Validation loss per pass (7B A: 2.571 → 2.537 → 2.533).
   - The 1B DPO length sweep (2.66x → 1.11x of my length).
8. **Final performance.**
   - The untouched test split, scored once today: 1,025 answers, 675 of them spoken. Loss, voice AUC on test, habits and length.
   - The context test (`full`: −0.095 loss vs the trained window).
9. **Comparison conditions** (one table, 1-2 figures, a paragraph each).

    | # | Condition | Question | Status |
    |---|---|---|---|
    | C1 | **Pretrained only vs fine-tuned** (base OLMo 3 7B vs Brady-GPT, same prompts) | What did transfer learning on me buy? (Session 20's core question) | **New today** (test split, minutes on the pod) |
    | C2 | 1B vs 7B | Scale (every 7B ~0.16 below every 1B) | Done |
    | C3 | Variant A vs B | More, others' data under a tag (B: −0.029, better on 68%) | Done |
    | C4 | SFT vs SPIN DPO | Exact words vs voice (+0.014 loss, closer word mix, 11 of 16 blind picks) | Done |
    | C5 | Prompt: window / tail / full class | Does the whole class help without retraining? | Done |
    | C6 | **Brady-GPT vs Pipeline 1's model** on P1's own task | The comparison against the previous model (§3) | **New today** |
    | C7 | **Prompting vs fine-tuning**: base 7B with k of my past answers in context (GPT-3-style few-shot); a general assistant told "here is Brady's PCW and the class so far, what does he say?" | Does a big prompted model already do what LoRA did? (Brown 2020 vs Howard & Ruder 2018) | **New today** (§3b) |
    | C8 | **Brady-GPT with "like" calibrated** at decoding | Can the habit overuse be fixed without retraining? | **New today** (§3c) |

10. **Discussion** (2-3 paragraphs).
    - What transferred: voice, topic and the habits that set me apart from classmates.
    - What didn't: my exact point (6.7% shared content words), plus extra "like" and "I think" from training.
    - LoRA vs ULMFiT's gradual unfreezing (fine-tune without forgetting).
    - What C6 says about "what" vs "when".
    - Limits: one person, batch ASR, private weights.
11. **References.**
    - The Session 20 readings (table above).
    - Hu et al. 2021 (LoRA); Rafailov et al. 2023 (DPO); Chen et al. 2024 (SPIN); OLMo 3 (AI2).
    - Thinking Machines 2025 (*LoRA Without Regret*); Ekstedt & Skantze 2020 (TurnGPT, for C6).
    - vLLM, TRL / PEFT, Deepgram, BAAI bge (P1).

## 3. C6: Brady-GPT against Pipeline 1's model

Designed with the two reviews from 3 Dec. Kept small: no new classifier is trained, except one
2-feature stack.

- **Classes.** Only classes Brady-GPT never trained on:
  - old validation (94) and test (94), QA-passing;
  - the 16 added after 1 Nov, as a small fresh check.

  Using train classes would be invalid: Brady-GPT memorised that I answer at those moments.
- **Text.** Rendered from Pipeline 1's words, not Brady-GPT's renderer:
  - `text_norm` (no punctuation or casing, which batch ASR chooses with future audio);
  - Forum roles and one line per frame;
  - call-on phrases dropped, no date in the header;
  - intro with my PCW as of class start.
- **Score.**
  - One forward pass per class per model: Brady-GPT DPO-B, and base OLMo 3 7B as the control.
  - At each frame's newline, read S = log P(next label "Brady") − log P(next label "Student"), and P(turn ends) = P("\n").
  - At grid time t, take the latest frame that closed by t. A generic floor opening raises both labels and cancels out of S.
- **Causality check first** (blocking): the score from a truncated document must equal the full-pass score at that point, and a frame planted after t must change nothing.
- **Conditions** on P1's test classes, with P1's metrics (AP_w with session bootstrap, % of warnings right, raises warned, time in warning):
  - (a) P1's final model (saved in `pipeline1/data/results/flex/test_final.pkl`);
  - (b) Brady-GPT's S alone, with no training;
  - (c) base OLMo's S alone (what fine-tuning on me changed);
  - (d) P1 + S, a 2-feature logistic fit on validation, scored on test.

  Written down in the notebook *before* the pod run.
- **Control** (the one that matters, since a third of P1's false alarms were classmates' turns):
  - Average S around my raise onsets vs around classmates' turn onsets.
  - Null bands from circular shifts within each class (≥ 150 s), plus a local within-segment shift (≥ 30 s).
  - Only lags before the raise count.
- **Expectation, stated up front:** P1 found that more models on the same inputs didn't help, so AP_w gains may be small. The interesting result is whether S separates *my* turn from anyone's.

## 3b. C7: prompting vs fine-tuning, and how to score it

**Systems**, all given the same held-out ask: class header, LOs, readings, my PCW, the class so far, and the ask.
1. Base OLMo 3 7B, zero-shot.
2. Base OLMo 3 7B, few-shot: my k = 8 most similar *train* answers placed in the prompt.
3. A general assistant prompted to imitate me. This is one of two options (decision 5):
   - an open instruct model on the same pod (e.g. OLMo 3 32B Instruct; data stays on the GPU, as the privacy rules require);
   - Claude through the API, on a small test subset. This sends masked class text and my PCW to a third party, which `brady-gpt/README.md` currently forbids.
4. Brady-GPT (DPO-B), plus C8's calibrated version.

**Scoring: everything is compared with what I actually said, on the same held-out asks.**

- **Likelihood score** (open models only; Claude's API gives no token probabilities).
  - The mean −log p(my real words | prompt), as everywhere else in Brady-GPT.
  - Paired answer by answer, with 95% intervals from resampling whole classes.
  - Most sensitive, and no judge is needed.
- **Generation scores** (every system, Claude included). Each system writes one answer per ask (temperature 1.0, one seed per ask), then:
  1. **Meaning:**
     - Is the answer closer (sentence-embedding cosine) to my real answer than to my answer to a *different* question? Paired accuracy, where 50% is chance; Brady-GPT gets 80-84%.
     - Content-word overlap with my real answer.
  2. **Voice:**
     - A stylometric classifier, trained only on train-split real answers (mine vs classmates'; character n-grams + logistic regression), gives P(Brady) for each output.
     - My habit rates per 1,000 words ("like", "I think", "So", "yeah"), length vs mine, and word-mix distance.
  3. **Blind picks:** 20-30 asks on the existing rank page (`rank_server.py --model ...`), each system against my real answer: "which one is me?". The fool rate is how often a system's answer is picked.
- **No LLM judge grades its own family.** Claude never judges Claude's answers. Any LLM judge is blind, swaps answer order, and is reported as secondary to the scores above.
- **Size:** the 675 spoken test answers for the open models. If Claude is approved, about 200 test asks: roughly 1.6M input tokens.

## 3c. C8: "like" and other habit overuse

**Evidence:**
- Brady-GPT says "like" at about 1.3-1.5x my rate and "I think" at about 1.8x, at every sampling temperature (0.8-1.0) and with or without class context.
- It doesn't overdo the habits that set me apart: "So", "yeah".

**Diagnosis first** (one scoring pass on validation, no generation):
- With my real words as the prefix, sum the model's probability of " like" at every position.
  - If that expected count matches my real count (about 27 per 1,000 words), the model is calibrated. The overuse then compounds during free generation (exposure bias), and a decoding fix is principled.
  - If the expected count is already high, training itself inflated it, and the fix belongs in training.
- Split by variant A vs B (B adds classmates, who say "like" more) and SFT vs DPO, to see which stage added it.

**Fix today, decoding only:**
- Logit bias b_w on the habit tokens w ∈ {" like", " Like", " I think"}: p'(w) ∝ p(w) · e^{b_w}.
- Each b_w is chosen on validation, by bisection, so the generated rate matches my rate.
- Then check on test that loss on my answers and the meaning score don't get worse.

**Fixes for the Final Pipeline:**
- A targeted DPO round, whose rejected answers are the model's own answers with the most habit overuse.
- Down-weight classmates' turns in B (fewer, or 1/3 loss weight).
- More of my data: the 16 new classes, assignments, summer-program text.
- Accuracy (getting my actual point, today 6.7% of content words):
  - retrieval of my best past answers on the same LOs/HCs (`retrieve.py`, not yet scored on 7B);
  - a bigger base. Model size moved loss most: 1B → 7B was −0.16. OLMo 3 32B is about 4-5x the GPU time.

## 3d. Splits and a larger embedding (decided 3 Dec: bge-large now, the 7B's state in the Final)

**Splits: three rules.**

| What | Classes | Protocol |
|---|---|---|
| Brady-GPT itself | train / validation / test, unchanged | Test (1,025 answers) scored once. A new split would mean retraining: one LoRA + DPO run per fold. |
| Hand-raise models that don't use Brady-GPT (P1's inputs, bge-small vs a larger embedding) | all QA-passing classes: 451, plus today's 9 once they pass QA | 5-fold cross-validation, 80/20 by whole class, stratified by course. Settings fixed beforehand (Pipeline 1's), so nothing is tuned on the folds. |
| Anything that uses Brady-GPT | only classes it never saw: old validation + test (172 pass QA, 1,037 raises) and the classes added since 1 Nov | Its score needs no training. It is compared with the other models' out-of-fold scores on those same classes. |

- **Why cross-validate the hand-raise models.** Pipeline 1's test had 533 raises in 86 sessions,
  and its headline came out as AP_w 0.076 with a 95% interval of 0.059-0.096. Cross-validation
  scores every class once: about 2,710 raises in 451 classes.
- **Why not for Brady-GPT.** Its weights already depend on the split: train classes trained it,
  validation chose the checkpoint and the DPO settings, and test is untouched.
- **Cost.** `oncue flex all` took 19 min on the Mac. Five folds with fixed settings are about
  1.5 h per embedding, in the background.
- This replaces the reshuffled 100-class test in `pipeline1/RERUN_PLAN.md`.

**Embedding: what Pipeline 1 did, and what it showed.**
- Encoder: `BAAI/bge-small-en-v1.5`, 384 numbers per text. Each transcript frame (a few seconds
  of speech, lowercase, no punctuation) was embedded on its own: 512,381 frames.
- The frames were then averaged over the last 15 s and 60 s, and a 25,473-parameter MLP compared
  them with the class material, my PCW and my earlier words.
- Validation AP: trees on timing and structure alone 0.0270; the MLP on the embeddings 0.0276;
  both together 0.0292; the best word-count baseline 0.0245. The embedding added little.
- Pipeline 1 can't say why: the encoder may be too small, a fragment read alone may carry too
  little, or what is said may simply not predict my raises. The swap below separates the first
  from the rest.

**Two larger options** (both are *feature extraction*: a frozen pretrained model's vectors as
inputs. Brady-GPT is the *fine-tuning* half of Session 20.)

| | Option 1: a bigger sentence encoder | Option 2: the 7B language model's state |
|---|---|---|
| What | e.g. `bge-large-en-v1.5` (1,024 numbers); a 7B-class embedder if time allows | base OLMo 3 7B's hidden state at each moment |
| Reads | each fragment alone, as before | the whole class so far |
| Code | a model swap (`embed.py` caches by model + text), `EMB_DIM` made a setting | new extraction code, in the same pass as §3's score |
| GPU | minutes | about 30-45 min per model |
| Valid on | all classes | base: all classes; Brady-GPT's: unseen classes only |

**Decided (Brady, 3 Dec):** option 1 with `BAAI/bge-large-en-v1.5` in this run, under the 5-fold
protocol. Option 2 (the 7B's internal state) is Final Pipeline work.

**Hand-raise table for the write-up:**

| Row | Inputs | Classes scored |
|---|---|---|
| Pipeline 1 model | bge-small | all, 5-fold |
| Same model, larger embedding | bge-large | all, 5-fold |
| Brady-GPT's "my turn" score | none trained | unseen classes only |
| Base OLMo's "my turn" score (control) | none trained | unseen classes only |

The first two rows are also reported on the unseen classes alone, from their out-of-fold scores,
so all four rows can be compared on the same classes.

**Why Brady-GPT's rows use fewer classes.**
- Brady-GPT trained on 1,886 of my spoken answers in the train classes: the class up to the
  moment I spoke, then my words. About half my raises (1,295 of 2,774) end in my being called on.
- It predicts me better where it trained: loss 2.364 on train answers vs 2.533 on validation
  answers (variant A, third pass). That gap is as large as the gain from 1B to 7B (0.16).
- So its score on a train class is inflated by an unknown amount, and a model trained on that
  score would learn to trust it too much.
- Using Brady-GPT on every class needs one retrained copy per fold: Final Pipeline (§6).

## 3f. Brady-GPT's training, its split, and a retrain with the new classes

**Today's plan does not retrain the 7B.** The model trained on 1 Nov is evaluated as it is. A
retrain is possible as a second model ("v2"); Brady decides (§7).

**Where the split comes from.**
- One file: `pipeline1/data/03_split/split.csv`, written by On Cue's step 3 on 13 Oct
  (`oncue.splits.course_split`). Within each course: a seeded random order, the first 20% test,
  the next 20% validation, the rest train. Whole classes only.
- `prepare_data.py` reads that same file, so Brady-GPT and the hand-raise models share one split.
  When Brady-GPT was trained: 289 / 94 / 94 classes (286 / 93 / 93 hold examples of mine).
- New since Pipeline 1: 7 classes (3 Nov) + 9 (3 Dec) = 16. All were appended as **train**:
  305 / 94 / 94. Validation and test did not change, so every earlier validation number stays
  comparable and the test set stays untouched.
- The model of 1 Nov was built from data prepared before 3 Nov, so it has seen **none** of the 16.

**Are the 16 ready?** (checked 3 Dec, 01:25 CET)

| | 7 classes of 3 Nov | 9 classes of 3 Dec |
|---|---|---|
| Transcript (Deepgram) | done | done; 8 of 9 pass the clock check |
| Hand scan and QA (hand-raise labels) | done; 5 pass | running on the Mac |
| Class page and my pre-class work (`oncue harvest`, `oncue pcw`) | **not harvested** | **not harvested** |
| Moments, frames, embeddings, features (hand-raise inputs) | not built | not built |

So for a Brady-GPT retrain they need one more step (the PCW harvest, with the Forum cookie), or
their prompts would lack the readings and my pre-class work. For the hand-raise models they need
the harvest, the finished scan and the feature build.

**The recipe, as trained on 1 Nov** (a retrain changes the data only):

| Stage | What | Settings | Time on the H200, 1 Nov |
|---|---|---|---|
| Data | `prepare_data.py`: ask → my answer, with class context; then `privacy_check.py` (0 definite hits) | my examples x3 (+1 copy if graded well), classmates x1 under their own tag (variant B) | minutes, on the Mac |
| SFT | LoRA on OLMo 3 7B base, all 7 linear layers of all 32 blocks | r 16, alpha 32, dropout 0.05; LR 1e-4 cosine, 3% warm-up; batch 32; 1 epoch; 2,048 tokens; keep the lowest validation loss | variant B: 1 h 48 min (A: 26 min) |
| SPIN pairs | the SFT model answers the train asks; pairs = (my answer, its answer); cut-off answers skipped | vLLM sampling | 3 min |
| DPO | a new LoRA on the merged SFT model | length-normalized sigmoid loss + SFT term (weight 1); beta 0.1; LR 2.5e-5; 1 epoch | 20 min |
| Gates | memorization, drift, regurgitation; voice AUC | on validation | about 15 min |

**How v2 would be set up so nothing is lost.**
1. Harvest the PCW for the 16; build v2's data in a **new folder** (`prepare_data.py --out`), so
   v1's data and results stay as they are. Expected: about +100 spoken answers of mine (+5%) and
   about +850 classmates' turns.
2. The privacy gate on the new folder, before anything leaves the Mac.
3. Same recipe, same seed, same validation classes. v2's weights go to a new private branch.
4. Compare v2 with v1 on the same validation answers, answer by answer.
5. **One model is declared final before the test set is opened.** Scoring both on test and keeping
   the better one would be choosing on test.
6. v1 stays the model for the "my turn" comparison (§3), where the 16 must remain unseen.

**Cost and expected gain.** About 2.5-4 GPU hours ($7-11), after today's evaluations. The gain
is likely too small to measure: +5% of my examples. For scale, adding 15,588 classmates' turns
(five times my examples) moved the loss by 0.029.

**Recommended:** v1 is the submitted model. If every evaluation is back and the pod is free,
train v2 as an extra "more data" comparison while the notebook is written. Nothing in the
write-up depends on it.

**Where bge-large touches Brady-GPT.** Brady-GPT has no separate encoder. It reads text through
its own token table (100,278 tokens x 4,096 numbers), which LoRA left frozen. A sentence encoder
appears in three helpers around it, never in training:

| Helper | File | Today | With bge-large |
|---|---|---|---|
| Retrieval of my past answers for the prompt | `retrieve.py` (`EMBEDDER`) | bge-small + BM25 | swap the name; it picks the 8 answers for the few-shot comparison (§3b) |
| "Closer in meaning to my real answer" score | `eval_context.py:444` | bge-small | score every system with both encoders, so old numbers stay comparable |
| Grade model (not used for DPO: Spearman 0.24) | `reward_model.py` | bge-small | unchanged; 152 graded answers are the limit |

Its main use is outside Brady-GPT: the hand-raise models' inputs (§3d).

## 3g. Improving Brady-GPT today, without retraining

Same weights; better settings. Each one is chosen on validation and confirmed once on test, and
the final configuration is written down before the test set is opened.

| Change | Evidence so far | Judged by |
|---|---|---|
| The whole class so far in the prompt (`full`) | loss -0.095 on validation (context test, 4 Nov) | loss on my answers |
| My most relevant past answers in the prompt (`retrieve.py`, with `bge-large`) | no loss measurement found | loss, meaning score |
| Temperature 1.0 instead of 0.8 | closer vocabulary and fewer loops on 40 asks | habits, loops |
| A penalty on "like" and "I think" (§3c) | the model says them at 1.3-1.5x and 1.8x my rate | habit rates; loss and meaning must not get worse |

One more scoring pass: my answers **with and without my PCW in the prompt**. The context test
never removed the PCW, so what it adds is unmeasured (§1b).

**What each needs.**

| Change | To adopt | To measure |
|---|---|---|
| Whole class in the prompt | nothing: measured 3-4 Nov on 618 validation answers | pod, for the test set (prompts of 7,000-19,000 tokens don't fit the Mac's 8-bit copy) |
| Temperature 1.0 | nothing: measured on the Mac on 40 questions | pod, at full size |
| The "like" check (does the model expect too many, given my real words?) | n/a | Mac's 8-bit copy, about 30-60 min once memory is free; minutes on the pod |
| The "like" penalty | needs tuning | pod: a grid of about 15,000 generated answers in minutes (hours on the Mac) |
| My past answers in the prompt | only if loss improves on validation | pod |

**Later, with the bigger training (Final Pipeline):** the 16 new classes; a training-side fix for
"like" if the check points at training; whole-class training text with speaker labels and a
`<hand>` token; a bigger base; one copy per fold.

**What retraining could add, and why it waits for a check.**
- "like" is at 41-43 per 1,000 words in all four 7B models (A and B, SFT and DPO), against my
  27. So it comes neither from classmates' data nor from DPO.
- SPIN's rejected answers already carried the overuse, and it stayed. Another DPO round is
  unlikely to remove it.
- The check in §3c (minutes on the pod) says whether training or free generation causes it.
  - Training caused it: one targeted training run today is worth trying (a DPO round is about
    1 GPU hour; an SFT rerun 2.5-4).
  - Generation caused it: the penalty is the right fix and no retraining helps.
- More data (the 16 new classes): about +5% of my examples (§3f).
- A bigger base (OLMo 3 32B) is the largest likely gain and is Final Pipeline work.

## 3h. Three embeddings for the hand-raise models (Brady, 3 Dec 03:00 CET)

All three run on the pod, on the same masked tables, folds and settings, so they can be compared
class by class.

| Condition | Encoder | Trained on my data? |
|---|---|---|
| `bge-small` | `BAAI/bge-small-en-v1.5`, 384 numbers (Pipeline 1's) | no: pretrained on general text, frozen |
| `bge-large` | `BAAI/bge-large-en-v1.5`, 1,024 numbers | no: pretrained on general text, frozen |
| `bge-large-adapted` | the same, fine-tuned on my class text | yes, without labels: pairs of consecutive fragments of a class, in-batch negatives, one epoch |

- **Pretrained embedding:** a model someone else trained on a large general corpus that turns a
  piece of text into a vector, so that texts with similar meaning land close together. We
  download it and use it as it is.
- **Adapted:** the same model after a short round of training on my classes' own text. No
  hand-raise label and no raise time is used, so it cannot learn the answer.
- **Leakage rule:** adapt once per fold on that fold's training classes only. If five feature
  rebuilds don't fit in the time, adapt once on all text and report the condition as
  transductive.
- **Its own evidence:** the contrastive loss on train and held-out classes, and next-fragment
  retrieval on held-out classes before and after (`results/encoder_adaptation.json`).
- Results: `results/cv_handraise.json`, with paired differences in AP_w.
- Stage 1 on the Mac (bge-small, 446 classes): AP_w 0.070 (0.063-0.077) out of fold, against
  0.076 (0.059-0.096) on Pipeline 1's single test split.

## 3e. The GPU for this run

| Need | Value | Why |
|---|---|---|
| GPU | **one 80-96 GB card**: RTX Pro 6000 96 GB (the card of 3-4 Nov), or H100 / A100 80 GB | the model is 14.6 GB; one whole-class prompt needs up to 13.7 GB more (512 KB per token, up to 28,000 tokens) |
| Not | RTX 5090 (32 GB) | room for about one whole-class prompt; vLLM as configured would refuse the longest |
| CPU / image | x86-64, Ubuntu 22.04 or 24.04, CUDA 13 (NVIDIA driver 580 or newer) | `pod/setup.sh` stops on an older driver |
| Disk | 150 GB, no persistent volume | up to four 14.6 GB models plus two environments |
| Provider | datacenter / secure tier, not a community host | masked class data sits on its disk during the run |
| Time | about 4-5 h | about $12-15 at $2.73/h |

**Cut-off:** if the cross-validated numbers aren't in by 15:00 CET, the hand-raise comparison is
reported on the existing split only (§3) and the embedding moves to the Final Pipeline.

## 4. More classes

**Synced 3 Dec, 00:47 CET:** 17 new classes (772 in total, 0 failed). Cleaning keeps **9 usable**:
- CS156 Sessions 17-21, which includes Session 20 itself;
- IL18102 Sessions 9-12.

The other 8 are 7 B145 TA sections and Session 22 (marked absent). No earlier class changed.

The 9 were appended to `split.csv` as train, the same way as the 7 on 3 Nov. Usable classes: 484 → 493 (train 305 / validation 94 / test 94). Backups: `pipeline1/data/backup_before_20261203/`. Ingest (Deepgram, clock, hand scan, QA) started at 01:15 CET on the Mac, about $5 of Deepgram. Brady-GPT never saw these 9 or the 7 from 3 Nov, so they join C6's fresh check.

**No older classes left with labels to gain.** Every past class where I was enrolled, present and recorded is already in. The 279 set aside:

| Reason | Classes |
|---|---|
| Absent | 79 |
| Not enrolled | 73 |
| TA sections | 23 |
| Not recorded | 8 |
| No attendance data | 1 |
| Summer-program and one-off sessions (SP101, SPPSG, SPWSG, FOUND, GL91-97, ASC, HSR01) | 95 |

The 95 summer and one-off sessions could add text for a Brady-GPT retrain (§6), not labels for this one.

## 5a. Decided 3 Dec, 01:50 CET: the short pod run

Brady chose the short run (about 1.5 GPU hours, $4-5). It replaces pod steps 3-6 below.

| On the pod today | Moved to the Final Pipeline |
|---|---|
| Setup, downloads, vLLM-vs-Transformers check | The "like" penalty grid |
| **Test set, once:** base, SFT-B, DPO-B (final), DPO-A; loss on my answers, one generated answer per spoken ask | My past answers in the prompt (retrieval) |
| Few-shot base model (8 of my past answers in the prompt) | PCW on / off in Brady-GPT's prompt |
| Whole class in the prompt, for the final model | The "my turn" pass against Pipeline 1's model (§3) |
| The "like" check on validation | Any retraining (§3f) |

- **Final configuration, declared before the test set is opened:** DPO-B, the whole class in the
  prompt (context test, 3-4 Nov), temperature 1.0 (the 40-question test), no "like" penalty.
- **The link back to Pipeline 1 in this paper:** its models cross-validated and rerun on
  `bge-large` (§3d), on the laptop. The direct Brady-GPT-vs-Pipeline-1 comparison is Final work.

## 5b. The pod run, as it happened (3 Dec)

- **Pod:** Vast.ai, one RTX PRO 6000 Blackwell (98 GB), datacenter host in Texas, $1.80/h,
  connected 01:56 CET. Setup took 3 minutes; the four models were downloaded and checksummed by 02:02.
- **Privacy gate:** 9 files, 0 definite name hits (02:03), before any class data went up.
- **Engine check:** vLLM against plain Transformers on 30 prompts: mean difference 0.0023
  (limit 0.01), signed +0.0006 (limit 0.005); the same on prompts over 8,192 tokens. Passed 02:22.
- **Test jobs built 02:26, started 02:27** (the test set is opened once): 8 jobs, 4 models.
  - Loss on all 1,025 test answers, with and without the end token.
  - Few-shot base: 8 examples per ask (median 8, none with fewer than 1), picked with `bge-small`.
  - Whole class in the prompt for DPO-B on the 675 spoken asks.
  - Voice score: my 675 spoken answers against 675 classmates' answers (seeded draw).
  - One generated answer per spoken ask for six systems.
- **Added before any test answer was scored** (Brady, 02:12): voice AUC, detector AUC, the
  "sounds like me" score, perplexity, and a 30-moment eye test in the notebook. All written into
  `pod/PREREG.md` first.
- **Real outputs in the notebook** (Brady, 02:00): allowed, as long as no training data is
  shown. Examples come from held-out classes only, names masked, classmates' replies as a count.

## 5c. How the run ended (3 Dec, 05:30 CET)

- **Test set** scored once, 02:27-03:48 CET; results in `RESULTS.md` and `results/test_scores.json`.
- **Hand-raise models** rerun on the pod with three embeddings (`RESULTS.md` §5). The 13 new
  QA-passing classes were not added: Final Pipeline.
- **Notebook** re-run with every result (118 cells, no errors); **paper draft** compiled
  (`paper/paper.pdf`); **all figures** in `figures/all_figures.pdf` (45 pages).
- **Saved to private Hugging Face:** the run (`minerva-olmo3-7b-B`, folder `eval/2026-12-03/`) and
  the six adapted encoders (`minerva-bge-large-class-adapted`).
- **Pod** wiped and destroyed at 05:26 CET.
- **Not done, on purpose:** no git commit or push, no Forum submission (Brady's to do).

## 5. Who does what, when (CET, Thu 3 Dec)

| When | What | Who / where |
|---|---|---|
| done by 00:50 | branch `pipeline2`, readings, sync, 9 classes appended; ingest started 00:48 | Claude, Mac |
| from 01:25, Mac | **5-fold cross-validation of Pipeline 1's models (bge-small, the 446 classes with features)**: about 1-1.5 h of compute once the script exists | Claude (background) |
| | After the ingest: PCW harvest and features for the 16 new classes, then the same run with them | |
| | bge-large vectors (Mac or pod, by measured speed), then the same run again | |
| | Learning-curve figures from the pod logs; the pre-registration cell | |
| when ready | **Rent one 80-96 GB GPU** (§3e); send `user@address` and the SSH port | Brady |
| pod, step 0 (~30 min) | Privacy gate, push, `setup.sh` (driver, two environments), model downloads | Claude, pod |
| pod, step 1 (~10 min) | vLLM against plain Transformers on 30 prompts; stop if they disagree | |
| pod, step 2 (~30 min) | **Test split, once:** base OLMo 3 7B, SFT-B, DPO-B (final), DPO-A; loss on my answers and one generated answer per ask | |
| pod, step 3 (~15 min) | Few-shot base: 8 of my past train answers in the prompt (C7) | |
| pod, step 4 (~30 min) | "like": expected count under my real words, then the tuned penalty (C8) | |
| pod, step 5 (~1 h) | "My turn" pass over the unseen classes, Brady-GPT and base, truncation test first (C6) | |
| pod, step 6 (minutes) | bge-large vectors, if the Mac is too slow | |
| pod, optional (2.5-4 h) | Retrain v2 with the new classes (§3f), only if Brady chooses it | |
| pod, last | Pull with checksums, wipe; then Brady terminates the pod | |
| after the pod | C6 analysis and control | Claude, Mac |
| | Figures for sections 7-9 | |
| 15:00-20:00 | Notebook with outputs (aggregate only; `oncue privacy` scan) | Claude drafts, Brady edits |
| | Diagram, equations | |
| | Write-up in Brady's voice | |
| **by 21:00** | **Submit on Forum** (files; a notebook + PDF export) | Brady |
| | 3 h buffer before close | |

**Cost:** GPU about $12-20 (4-5 h of pod time with C7 and C8; about 2.5 h without). Deepgram about $5.
Claude for C7, if approved: about 200 asks. If no pod is possible, fallback:
- C1 on the Mac with the MLX 8-bit copies (base needs quantizing; slow but feasible on the test split);
- C6 on the test classes only.

## 6. Deferred to the Final Pipeline (17 Dec, after Attention / Transformer sessions)

- **Brady's "include the hand raise in the model" idea, done properly:**
  - LoRA-train the 7B on whole-class streams, with a `<hand>` token at my raises and loss on speaker labels: a TurnGPT for me.
  - It needs cross-fitted LoRAs, or the model memorises train-class raises. About 6-8 GPU hours.
- **The answer-readiness curve:** log p(my actual next answer | the class up to δ seconds before my raise), aligned on raises and compared with classmates' turns. Analysis only, since it reads my future words.
- **The grader's literal suggestion:** 7B hidden states → PCA in all of P1's heads, plus PCW "resonance" as knowledge evidence.
- The summer-program text, the assignment harvest, and the live class (`LIVE_CLASS_PLAN.md`).

## 7. Decisions needed from Brady

1. **GPU:** OK to spend ~$8-15, with a pod rented by ~09:00 CET (or tonight if you're up)?
2. **Where the submission lives:** `cs156-ml/pipeline2/` (recommended), linking ai_lab for the training code?
3. **Origin of Brady-GPT:** add one line saying it was built 28 Oct-4 Nov in the ai_lab repo, before this assignment? (Recommended. AI Lab only has a Final Portfolio, no separate grade for it.)
4. **Commit the setup** on `pipeline2` (nothing is committed yet)?
5. **C7's assistant: decided 3 Dec.** Brady runs the Claude condition himself, later, on
   anonymized class discussion. The generated answers go through the same generation scores
   (§3b). Claude builds only the open-model conditions: base zero-shot, base few-shot and
   Brady-GPT.
6. **Priority if time runs short** (recommended order):
   1. the core Brady-GPT write-up (test score, curves, equations, notebook);
   2. C1 + few-shot;
   3. C8, the "like" fix;
   4. C6, vs Pipeline 1;
   5. C7's assistant.
7. **Retrain the 7B with the 16 new classes (v2)?** Not in today's plan. If yes: train classes
   only, the 16 added to train, no cross-validation (§3f). Recommended: only as an optional last
   step on the pod. Needs the PCW harvest for the 16 first.
