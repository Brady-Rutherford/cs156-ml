# Watson-GPT and the head-to-head: what is fixed before any result

Written 14 Dec 2026, before Watson-GPT is trained and before any of its test rows is scored.
The plan is `PLAN.md` §4 B and C. The code is `wgtrain.py`, `wgscore.py`, `wgsample.py` and
`analyze.py` in this folder, run on a rented GPU pod by `pod/run.sh` (not on Modal: decided 14 Dec).

## Data
- **Watson's test set:** 807 turns in 10 classes (6 CS156, 4 IL181), none seen by Brady-GPT in
  training. 3 of them are Brady-GPT test classes and 3 are Brady-GPT validation classes.
- **Brady's test set:** Brady-GPT's 675 spoken test answers in 85 classes (`data/sft/test.jsonl`,
  source `class_turn`). Pipeline 2 scored them once, on 3 Dec. They are reused, as `PLAN.md` §5
  allows, and no Brady-GPT setting is chosen on them.
- **Watson's training data:** 1,759 train turns in 23 classes and 239 validation turns in
  3 classes (files built 14 Dec 15:47). Watson's train classes share no class with Brady-GPT's
  validation or test classes.
- **What fixes the files:** `pod/push.sh` writes a manifest of sha256 hashes for every file it
  sends, and the pod checks them on arrival.
  The scorer pins the hashes of the two test files the first time it runs. It refuses to mix in
  scores from changed files. If the builder is rerun before the push, the counts above are
  updated here first. Nothing changes after the push.

## Models
- **Pretrained:** `allenai/Olmo-3-1025-7B` at revision `a81bae42`, the snapshot Brady-GPT was
  trained on.
- **Brady-GPT as trained:** sft-B merged into the base, then dpobest-B merged. This is Pipeline 2's
  final model.
- **Watson-GPT:** the recipe below, run once with seed 0.
- **Secondary models, scored at the same time:**
  - Brady-GPT variant A (sft-A then dpobest-A). It is trained on its target person only, ×3, as
    Watson-GPT is. It is the recipe-matched comparison.
  - Watson-GPT before DPO.
  - Brady-GPT SFT-B, if DPO is dropped.

## The recipe (one configuration, nothing tuned on Watson's data)
These are the settings saved in Brady-GPT's 7B adapters (`training_args.bin`). They come from the
1 Nov log: `pod/run_v2.sh` for SFT, then `pod/run_dpo_fix.sh` with the 1B sweep's winning flags
for DPO.

**SFT**
- LoRA rank 16, alpha 32, dropout 0.05, on every linear layer.
- Learning rate 1e-4, cosine schedule, 3% warm-up, 1 epoch.
- Effective batch 32: 2 rows per pass × 16 on an 80 GB card, or 4 × 8 on a 141 GB card.
- Maximum length 2,048 tokens. Loss on the answer only. No gradient checkpointing, sdpa attention.
- Every train row is seen 3 times (variant A).
- Validation every 50 steps. The checkpoint with the best validation loss is kept.

**SPIN pairs**
- The SFT model answers every train prompt once: temperature 0.8, top-p 0.95, no top-k,
  up to 256 new tokens.
- His real turn is chosen over the model's answer.
- Real turns under 15 words and model answers cut off at 256 tokens are dropped.

**DPO**
- A fresh LoRA on the merged SFT model, with the same LoRA settings as SFT.
- Length-normalised sigmoid loss plus an SFT term of weight 1; beta 0.1.
- Learning rate 2.5e-5, cosine schedule, 5% warm-up, 1 epoch.
- 2 pairs per pass × 8, gradient checkpointing on.

**Merge:** the SFT and DPO adapters are folded into one model.

**Checks:** memorization and drift, after SFT and again after DPO. They are reported, not used
to choose a model. `recipe` compares Watson's saved arguments with Brady-GPT's field by field;
any difference is reported with the result.

**Fallback, declared now:** if DPO cannot finish (no pairs, a crash, or no time left before
Thursday), Watson-GPT is the SFT-only model. It is then compared with Brady-GPT SFT-B. No other
change is allowed.

## Addendum, 14 Dec 2026: Watson-GPT variant B, and which comparison is the headline
Written the same day, before any Watson-GPT model has been trained and before any Watson-GPT
model has scored a test row. The 4-step smoke run that timed the jobs is not a result; its
numbers are read only for time, memory and the Pipeline 2 check.

- **A second Watson-GPT, variant B** (run `watsonB`), trained with the mixture of Brady-GPT as
  trained: his train turns ×3 plus the classmates' spoken answers ×1 under
  `Answer as: a classmate`.
  - The classmates' rows are Brady-GPT's `data/sft_classmates`, read through Brady-GPT's own
    `common.sft_rows("B", ...)`.
  - **Train:** all 15,588 rows. They come from 288 classes, every one in Brady-GPT's training
    data, and none is a Watson validation or test class.
  - **Validation:** his 239 turns plus 4,300 classmates' rows. Brady-GPT's B also validated on
    both. The 180 classmates' validation rows from 3 of Watson's test classes are left out.
  - **Steps and settings:** the same as Brady-GPT's B. SPIN pairs come from his own train turns
    only, as Brady-GPT's 2,445 pairs came from its own 2,950 asks. The voice-score check that
    `run_v2.sh` ran after SFT-B is reported, not used.
  - **Its SFT model** is scored too.
- **The headline is B against B:** Brady-GPT as trained against Watson-GPT B, both from the same
  mixture and steps. A against A (Brady-GPT variant A against Watson-GPT A, own turns only) is the
  second recipe-matched pair. Every score, split and interval declared below is computed for both
  pairs, and for each pair's SFT-only models.
- **Brady-GPT as trained against Watson-GPT A**, the comparison first declared above, is still
  reported, labelled as not recipe-matched.
- **Two more scored cells, which variant B makes possible.** Brady-GPT as trained and Watson-GPT B
  (and their SFT models) also score every real test turn under the classmate tag.
  - The voice score of a turn is its loss under the classmate tag minus its loss under the
    speaker's own tag.
  - Reported for each B model on each person's turns: the mean, with its interval. Also its AUC
    for telling the model's own person's turns from the other person's.
- **Generations:** Brady-GPT variant A and Watson-GPT B also answer every test prompt under their
  own tags, with the same settings. This puts the A pair and the B pair on equal footing for the
  detector and same-prompt tests.
- **If variant B cannot finish** (a crash, or no time left before Thursday), the headline falls
  back to A against A. If only B's SFT finishes, the headline is the "B before DPO" pair: SFT-B
  against Watson-GPT B's SFT model. Nothing else changes.

## Scores, declared in advance
Every comparison is paired row by row on identical token sequences. Each 95% interval comes from
resampling whole classes: 2,000 resamples for mean differences, 1,000 for AUCs. These are
Pipeline 2's functions, with seed 0.

1. **Check first: the scorer reproduces Pipeline 2.**
   - The pretrained model and the three Brady-GPT models rescore Brady's 675 answers.
   - Token counts must equal Pipeline 2's on every row (checked locally on 14 Dec: all equal).
   - Mean absolute difference at most 0.01, and mean signed difference within ±0.005.
   - The job stops after 24 rows if this fails. No other number is read until it passes.
2. **Loss table: 3 models × 2 people.**
   - Loss is the mean negative log-likelihood per token of the real answer and its end token,
     under the row's own prompt as written.
   - The number without the end token is reported as well.
3. **Gain split on Brady's words, with intervals.**
   - (pretrained − Brady-GPT) = (pretrained − Watson-GPT) + (Watson-GPT − Brady-GPT), that is,
     "any classroom model" plus "only my model".
   - The share of the gain that any classroom model gets is reported with its interval.
   - On spoken answers the total is 3.055 − 2.613 = 0.442 in Pipeline 2's numbers. The 0.364 in
     `PLAN.md` is for all 1,025 answers, written ones included, which are not in this test.
   - The mirror split is reported on Watson's words.
   - The same splits are repeated with Brady-GPT variant A in place of Brady-GPT as trained.
4. **Who said it, from likelihoods.**
   - The score is s = loss(Watson-GPT) − loss(Brady-GPT) on a real test turn; s > 0 says Brady.
   - Reported: the AUC over the 675 + 807 real turns and the balanced accuracy of the sign rule.
   - Primary version: prompts as written.
   - Secondary version: each model reads the turn under its own tag.
   - Baselines on the same turns, trained on train-split real turns: Naive Bayes on words, and
     Pipeline 2's character n-gram logistic regression.
5. **Generations.** One answer per test row from each fine-tuned model under its own tag, with
   Pipeline 2's final sampling: temperature 1.0, top-p 0.95, no top-k, 256 tokens, the same stop
   strings, seed 0, batch 32.
   - (a) **Detector AUC per person:** can a classifier tell a model's answers from the real ones
     to the same prompts? Brady-GPT's was 0.620 in Pipeline 2.
   - (b) **Same prompts:** both models answer the other person's prompts, with their own tag in
     place of the other's. A classifier trained on real train text says which model wrote each
     answer.

**How results will be read**
- "Brady-GPT predicts Brady better than a model of another person" if the interval of
  loss(Watson-GPT) − loss(Brady-GPT) on Brady's answers lies entirely above 0. The same rule,
  mirrored, applies to Watson's turns.
- "The likelihoods tell the two people apart" if the AUC's interval lies above 0.5.
- An interval that crosses the line is reported as not established.

## The skeptical versions, and the speech patterns (added 14 Dec, before any score exists)
The feedback on Pipeline 2 asked for two things: to characterise the patterns of speech in some
depth, and to check whether simple features such as utterance length carry most of the variance
in metrics like perplexity. Each headline number above therefore comes with the controls below,
computed by `analyze.py` from the same scoring run. The scorer keeps every token's log-probability.

Definitions:
- **Length** is the answer's tokens, end token included.
- **Length bins** are up to 32, 33-64, 65-128, 129-256 and over 256 tokens. Words, where used,
  are counted with `eval_context.WORD`.

**A. Length controls for every loss comparison**
1. **Per-answer loss against length:** the mean loss in each length bin, for each model and
   person, and the correlation of loss with log length.
2. **How much of the variance length explains.** Ordinary least squares on per-answer loss, over
   every model, person and answer (prompt as written, end token included), nested in this order:
   - intercept, log length and its square;
   - then whose answer it is;
   - then which model scored it;
   - then model × person.
   Also, the other way round: the model × person cells alone, then length added to them. And the
   cells plus one intercept per answer, which captures everything about the answer itself. Each R²
   and each increase is reported.
3. **The skeptical versions of the headline,** the loss table and every paired difference
   recomputed two ways:
   - (i) **Loss on the first N tokens only, N = 16 and 32:** the end token is left out, and only
     answers with at least N tokens before it count, so each answer contributes exactly N tokens.
   - (ii) **Reweighted to the pooled length distribution:** each person's answers are weighted so
     that their distribution over the length bins matches the two people's pooled distribution.
     The class-resampled interval uses the same weights.
   A headline finding is called robust to length only if it keeps its sign and its interval
   excludes 0 in both versions.
4. **Per-token loss by position** in the answer (token 1 to 128), for each model and person, as the
   data for one figure.

**B. Simple baselines next to every classifier result**
1. **Who said it, from simple features alone.** Each is fitted on the train split's real turns and
   scored on the same test turns:
   - raw length in tokens and in words, unfitted, with the direction fixed now: shorter says Brady;
   - log word count alone, in a logistic regression;
   - eight surface features in one logistic regression: log words, mean word length, questions
     per sentence, first-person singular and plural per word, fillers, hedges, and Pipeline 2's
     "like".
   These sit next to Naive Bayes, the character n-gram classifier and the likelihood difference.
2. **The likelihood difference with length held fixed:**
   - its AUC within each length bin;
   - a stratified AUC that only compares turns in the same bin;
   - its AUC on a length-matched sample: in each bin the larger side is cut down to the smaller,
     with a fixed seed. This one comes with its interval.
3. **The detector AUC** (real against generated) gets two companions:
   - a length-only detector: log words in a logistic regression, the same five folds by class;
   - the text detector run again on the prompts whose generated and real answers fall in the same
     length bin.

**C. Characterising the two ways of speaking**
1. **From the real held-out text:** the unigrams and bigrams most characteristic of each person.
   - Method: the log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi and Quinn
     2008), with the two train splits as the prior.
   - At least 10 uses, top 30 for each person. The masker's labels are removed before counting.
2. **From the models:**
   - For each fine-tuned model against the pretrained one, on its own person's real answers: the
     token types where it gains the most log-probability on the token actually said, summed over
     occurrences, so that frequent tokens weigh more.
   - On the same texts, the tokens on which Brady's and Watson's models disagree most, for each
     same-recipe pair.
   - Mask pieces are dropped. At least 10 occurrences, top 30.
3. **Rates per text kind:** answer length, questions per 100 words, first-person singular and
   plural per 100 words, fillers and hedges per 1,000 words, and Pipeline 2's habits per 1,000
   words ("like", "I think", "So" at a sentence start, "yeah / yep").
   - The habits follow `eval_context.HABITS` and `per_1000`.
   - Fillers: um, uh, erm, you know, I mean, kind of, sort of, kinda, sorta.
   - Hedges: maybe, probably, perhaps, possibly, I think, I guess, I feel like, might, seem(s),
     somewhat.
   - Reported for real Brady, real Watson, and each model's answers on its own and on the swapped
     prompts.

The word and token lists of C1 and C2 go only to a private file under `private/`, never to the
terminal: a list could hold a name the masker missed.

## What may still change, and how
- Nothing is chosen on test.
- A bug found by the checks may be fixed, and the affected job is then rerun whole. Each such
  rerun is listed with the result.
- If the reproduction check fails, no head-to-head number is reported until it passes.

## Limits to state with the result
- One seed for each fine-tuned model.
- Watson's test set has 10 classes, so its intervals are wide.
- Brady-GPT as trained also learned from classmates' answers (variant B: 766 SFT steps).
  Watson-GPT A learns from his turns only (165 steps) and matches Brady-GPT A (279 steps).
  Watson-GPT B (653 steps) matches Brady-GPT as trained in mixture, but not exactly in content:
  - its classmates' rows are Brady-GPT's, from Brady's classes, most of them taught by other
    professors;
  - its validation leaves out the 180 classmates' rows from Watson's test classes;
  - he has no grades, so there is no grade bonus.
- Brady's targets include written answers (pre-class work, polls); Watson's are all spoken. His
  turns over 250 words are split into pieces. Brady's prompts end with the professor's ask and
  the replies since; Watson's end with the last ~350 words said before his turn.
- **SPIN answers:**
  - Brady-GPT's came from vLLM, with one seed shared by every prompt (fixed on 3 Nov).
  - Watson-GPT's come from Transformers on the merged SFT weights, seeded by batch.
  - The sampling settings are the same.
- Hardware differs: an H200 with 4 rows × 8 for Brady-GPT, and the rented 80-96 GB card with
  2 rows × 16 for Watson-GPT.
  The effective batch and the loss normalisation are the same.
- Brady's test answers were scored once before, in Pipeline 2.

## Cost rules
- A smoke run comes first (`train --smoke`, `score --smoke`, `generate --smoke`). Its measured
  rates give the time estimate, which is reported before the full run starts.
- Every job runs under a time limit. It saves as it goes and continues when run again.
- The volume is deleted at the end.
