# Hand token: what is fixed before any real training

Written 14 Dec 2026, before the model has seen a real class and before any test score exists.

## Data
- 446 classes that pass Pipeline 1's QA. 628,079 counted moments, 9,206 positive (1.47%).
  The same rows and labels as Pipeline 2's saved scores (checked: equal counts, and the
  evaluation refuses to run if a single moment differs).
- Label: `y_H15_g2`, my hand goes up between 2 and 15 seconds after the moment.

## Split
- **Test:** outer fold 0 of Pipeline 2's five folds. 90 classes, 126,338 moments, 1,891 positive.
  Chosen because it is the first fold, before looking at any score of this model.
- **Validation:** 36 classes drawn (seed 156) from the other four folds, spread over courses.
- **Train:** the remaining 320 classes.
- Pipeline 1's scores on fold 0 come from copies trained on the same four folds.
- Known before the run: fold 0 is Pipeline 1's weakest fold (AP within a session 0.065, against
  0.076 over all five).

## Model and settings (one configuration)
- Base `allenai/Olmo-3-1025-7B`; LoRA rank 16, alpha 32, dropout 0.05, all linear layers.
- Hand row on the final hidden state, started at zero with the base rate as bias.
- Window 4,096 tokens; 2 epochs; 8 windows per step; learning rate 1e-4 (LoRA), 1e-3 (hand row);
  cosine schedule, 3% warm-up; seed 0.
- Loss weights: language model 1.0 (mine 1, classmates 0.3, professor 0.1, structure 0.1,
  pause 0, marker 1); hand term 5.0 with positive weight 4.
- Checkpoint: the one with the best validation AP within a session of the hand row.

## What may still change, and how
- At most **one** more configuration may be trained (a different hand-term weight or positive
  weight) if validation shows the hand row is not learning. The choice between the two uses
  validation only.
- Nothing is chosen on test. Test is scored once, with the chosen checkpoint.

## Scores, declared in advance
1. **Headline:** AP within a session of the hand row on fold 0, against Pipeline 1's final model
   (`mlp_tcn_lr`, `bge-large`) on the same moments. Reported with the paired difference and its
   95% interval from 2,000 resamples of whole classes.
2. The "now" score (probability that the next token is the hand marker).
3. Hand row and Pipeline 1 combined by a logistic regression, cross-fitted by class inside fold 0.
4. Pipeline 2's operating-point columns at the "yes as often as the truth" threshold
   (threshold from validation scores).

## If budget allows (declared, not promised)
- The frozen pretrained model with only the hand row trained (no LoRA): feature extraction
  against fine-tuning.
- The other four folds.

## Limits to state with the result
- One fold and one seed. Fine-tuning runs vary with the seed.
- Text is `text_norm`: no punctuation or casing, to stay strictly causal.
- In a few classes the main room was mis-detected by the transcriber; both models see the same
  flawed speaker labels there.

## Cost rules
- A 6-step run on invented classes comes first. Its measured tokens per second set the time
  estimate, reported before the real run starts.
- The real run carries a time limit and saves its state at every evaluation, so it can stop and
  continue without losing work.
