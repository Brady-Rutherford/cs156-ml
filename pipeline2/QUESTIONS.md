# Pipeline 2: questions and answers

Same idea as `pipeline1/QUESTIONS.md`: every question asked while building, with its answer.
Details are in [`PLAN.md`](PLAN.md).

## 3 Dec 2026

- **Which CS156 session was fine-tuning: 21, 22 or 23?** None of those: **Session 20, "Networks
  2: Transfer Learning", 17 Nov 2026** (Forum class 105096). Session 21 was the Unit 2 review and
  Assignment 2 prep, 22 was hidden Markov models, 23 is Attention (not held yet). Its 7 readings
  are in `pipeline2/private/readings/session20/`.
- **Does Brady-GPT meet the Second Pipeline brief?** On substance yes: transfer learning, real
  preprocessing, four finished comparisons. As a submission it lacks a notebook with outputs,
  equations for DPO / SPIN and the custom metrics, learning curves, a test score (the 1,025 test
  answers were never scored) and a comparison with Pipeline 1. PLAN §1.
- **Are there more old classes to transcribe?** No. The sync on 3 Dec found 17 new classes, 9
  usable (CS156 Sessions 17-21, IL18102 Sessions 9-12): 484 → 493. Every older class where I was
  enrolled, present and recorded was already in. PLAN §4.
- **How do we score "ask a model what I would say" against Brady-GPT?** Against what I actually
  said, on the same held-out asks. Likelihood of my real words for open models; then generated
  answers scored on meaning (closer to my real answer than to my answer to another question:
  chance 50%, Brady-GPT 80-84%), voice (a classifier trained on train-split answers, habit rates,
  length) and my blind picks. No model judges its own answers. I run the Claude condition myself
  later, on anonymized class discussion. PLAN §3b.
- **Can Brady-GPT be more accurate, and why does it say "like" so often?** It says "like" at
  about 1.3-1.5x my rate and "I think" at 1.8x, at every temperature. First measure whether the
  model already expects too many "like"s under my real words; then a decoding penalty tuned on
  validation. Accuracy (6.7% of content words match mine): retrieval, a bigger base, a targeted
  DPO round. Those are for the Final Pipeline. PLAN §3c.
- **Should this run use a new split, or cross-validation?** Keep train / validation / test for
  Brady-GPT: its weights depend on that split and cross-validating it means retraining per fold.
  For the hand-raise models, yes: 5-fold cross-validation (80/20 by whole class), which scores
  about 2,710 raises instead of 533. One exception: anything that uses Brady-GPT is scored only
  on the classes it never saw (172 pass QA, 1,037 raises, plus those added since 1 Nov).
  PLAN §3d.
- **Was Pipeline 1's embedding not good? Should we use a large one?** It was small
  (`bge-small`, 384 numbers) and read each few-second fragment alone. It added little:
  validation AP 0.0270 for timing and structure alone, 0.0292 with the embedding model added.
  Pipeline 1 can't say whether the encoder or the content is the limit. A bigger sentence encoder
  is a model swap plus minutes of GPU, so it goes in this run; the 7B model's own state, which
  reads the whole class, is saved for the Final Pipeline. We don't pre-train anything: the model
  is already pretrained and stays frozen. PLAN §3d.
- **What GPU do we need? An RTX 5090?** One 80-96 GB card: the RTX Pro 6000 96 GB used on 3-4 Nov,
  or an H100 / A100 80 GB. A 5090 has 32 GB: the model takes 14.6 GB and one whole-class prompt
  up to 13.7 GB more (512 KB per token, up to 28,000 tokens). PLAN §3e.
- **Why can't the hand-raise model and Brady-GPT be used together?** They can. The limit is which
  classes count: Brady-GPT trained on the train classes and predicts me better there (loss 2.364
  on train answers vs 2.533 on validation, variant A), so its "my turn" score is only tested on
  the 172 classes it never saw (1,037 raises). PLAN §3d.
- **Can the cross-validation run on the laptop meanwhile, and how long?** Yes: started 3 Dec at
  about 01:25 on the 446 classes that have features. Pipeline 1's whole model run took 19 min, so
  five folds with fixed settings are about 1-1.5 h of compute. Each fold model trains on about 357
  classes instead of 274, which is most of the "more data"; the 16 new classes add under 4%.
- **Do we cross-validate Brady-GPT too? I thought we train on train and add the new classes.**
  That is right: Brady-GPT keeps train / validation / test, and new classes only ever join train.
  Cross-validation is for the small hand-raise models, which train in minutes; one Brady-GPT run
  is about 2.5 GPU hours, so five folds would be 12 or more. Today's plan does not retrain
  Brady-GPT at all: the model of 1 Nov is evaluated. A retrain with the 16 new classes is an
  option (PLAN §3f).
- **Where does the split come from, and are the new classes in it and ready?**
  `pipeline1/data/03_split/split.csv` (per course: 20% test, 20% validation, the rest train, whole
  classes), shared by both projects. The 16 new classes (7 on 3 Nov, 9 on 3 Dec) were appended as
  train: 305 / 94 / 94. Ready: transcripts for all 16. Not ready: the hand scan for the 9
  (running), the pre-class work and class pages for all 16 (not harvested), and the hand-raise
  features. PLAN §3f.
- **How does bge-large get added to Brady-GPT?** It doesn't go inside the model: Brady-GPT has no
  separate encoder. bge-large replaces bge-small in two helpers (retrieval of my past answers,
  and the meaning score) and, mainly, in the hand-raise models' inputs. PLAN §3f, §3d.
- **Where does the grader's Pipeline 1 advice fit in?** "Pre-trained embedding": Pipeline 1's
  models rerun on bge-large (5-fold), plus Brady-GPT's "my turn" score; the 7B's internal state
  is for the Final. "Knowledge evidence (PCW)": the hand-raise model with and without its PCW
  inputs, and Brady-GPT scored with and without my PCW in the prompt. "Assignments": Final
  Pipeline (my submitted files are not found in the Forum API yet). PLAN §1b.
- **Can we improve Brady-GPT now?** Yes, without retraining: the whole class in the prompt
  (-0.095 loss on validation), my past answers retrieved into the prompt, temperature 1.0, and a
  penalty on "like" / "I think". Each is chosen on validation and confirmed once on test.
  Retraining waits for one check: "like" is at 41-43 per 1,000 words in all four 7B models (mine:
  27), so it is not from classmates or DPO; the check says whether training or generation causes
  it. PLAN §3g.
- **Assignments tell nothing about class, so we skip them; PCW is already included, right?** Yes
  to both. Assignments are intentionally not used (also the 31 Oct decision). PCW is already in
  both models: a "My pre-class work" line is in 333 of the 618 validation prompts for spoken
  answers (323 of 675 on test), and my pre-class answers are one of the hand-raise MLP's five
  vectors. The only new step is measuring what it adds. PLAN §1b.
- **Which of the four improvements can we do now, and does the "like" check need the GPU?** All
  four are settings on the same weights, so all can be done today. Two need no new run to adopt:
  the whole class in the prompt (measured 3-4 Nov) and temperature 1.0 (measured on 40
  questions). The "like" check can run on the Mac's 8-bit copy (30-60 min once memory is free) or
  on the pod (minutes). The "like" penalty and the retrieval test need the pod. Later, with the
  bigger training: new classes, a training-side "like" fix if the check points there, whole-class
  text with a hand token, a bigger base. PLAN §3g.
- **Is the "base model" Brady-GPT from my Hugging Face?** No. The base model is the untouched
  OLMo 3 7B from the Allen Institute (public), needed for the pretrained-only and few-shot
  comparisons. Brady-GPT's three models (DPO-B final, SFT-B, DPO-A) come from my private Hugging
  Face repos; the login is piped in for the download and not stored on the pod.
- **Which runs use which data and models?** Test set, once: base, SFT-B, DPO-B and DPO-A (loss on
  my 1,025 answers; one generated answer per spoken ask). Validation: only the engine check and
  the "like" check. Nothing is scored on train and nothing is trained. PLAN §5a, §5b.
- **Can the notebook show real outputs?** Yes (my decision): it is the output of the work, as in
  the previous assignment, as long as no training data is shown. Examples come from held-out
  classes only, with names masked and classmates' replies given as a count.
- **Other metrics than loss, and an eye test?** Added before the test set was scored: voice AUC,
  detector AUC, a "sounds like me" score, perplexity, and 30 randomly drawn test moments that the
  notebook shows 5 at a time. `pod/PREREG.md`.
- **When will scoring and the notebook be done?** Estimated at 02:21: scoring about 03:45,
  results in the notebook about 04:30. The bge-large rerun doesn't fit on the Mac (15 GB of disk
  free, 16 GB of memory); on the pod it would add 1-1.5 hours.
- **Is bge-large an embedding trained on our data?** No. It is a general-purpose sentence encoder
  that BAAI pretrained on general text; it is frozen and has never seen my classes. What is
  specific to my data is the small models trained on its vectors, and Brady-GPT.
- **What is a pretrained embedding exactly, and can we fine-tune a sentence encoder now?** A model
  already trained by someone else that turns text into a vector, with similar meanings close
  together. Yes: a third condition, `bge-large-adapted`, fine-tunes bge-large on pairs of
  consecutive fragments of my classes (no labels), one epoch, minutes on the pod. PLAN §3h.
- **Cross-validation result (bge-small, Mac):** AP_w 0.070 (0.063-0.077) on all 446 classes out of
  fold, against 0.076 (0.059-0.096) on Pipeline 1's test split; 137 of 2,674 raises warned; 6.2%
  of warnings right. More training classes per model did not raise the score.
- **Test results (3 Dec, scored once).** Loss on my 1,025 test answers: pretrained only 2.996,
  pretrained + 8 examples 2.867, DPO-A 2.649, Brady-GPT (DPO-B) 2.632, SFT-B 2.619; whole class in
  the prompt 2.503 on the 675 spoken answers (-0.110 against 2.613). Voice AUC 0.832. Detector AUC
  0.62 for Brady-GPT against 0.98 for the pretrained model. "like": the fine-tuned models are
  calibrated on my words (expected / actual 0.99), and at temperature 1.0 Brady-GPT says it 47.2
  times per 1,000 words against my 47.4. Full tables: `RESULTS.md`.
- **Embedding results (3 Dec, pod).** Final hand-raise model, 446 classes, 5 folds: bge-small 0.069
  (0.062-0.076), bge-large 0.076 (0.069-0.085), bge-large adapted to my class text (one encoder per
  fold) 0.078 (0.070-0.086). Paired: large minus small +0.007 (+0.003 to +0.011), established;
  adapted minus large +0.001 (-0.003 to +0.006), not established. The adapted encoder did learn
  the class text (next-fragment retrieval on unseen classes 12.1% to 19.0%). `RESULTS.md` §5.
- **End of the run.** Everything pulled and checksum-verified; the notebook run, key results, paper
  draft and figure pack saved to my private Hugging Face repo (`minerva-olmo3-7b-B`,
  `eval/2026-12-03/`); the six adapted encoders saved to a new private repo
  (`minerva-bge-large-class-adapted`); the pod wiped and destroyed at 05:26 CET.
