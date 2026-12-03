# Result files the notebook waits for

`brady_gpt_pipeline.ipynb` reads everything from this folder. The CSV tables are written by
`../build_results.py` and `examples.json` by `../build_examples.py`. The files below come from
later runs. While one is missing, its cells print one line ("Not run yet: ...") and the pipeline
diagram draws its box in orange. Drop the file here and re-run the notebook; nothing else changes.

Everything in this folder is public: aggregates only, except the example files, which hold text
that was checked first (see each one).

| File | Written by | Feeds |
|---|---|---|
| `test_scores.json` | `pod/analyze.py test` (a copy of `private/pod/results/test_summary.json`), plus four keys added afterwards | 8.1, 9.1 (C1, C7), 10 |
| `like_check.json` | `pod/analyze.py like` (a copy of `private/pod/results/like_summary.json`) | 9.8 (C8), 10 |
| `cv_handraise.json` | `cv_handraise.py report` (its `metrics.json`, one per embedding) | 9.7 (C6), 10 |
| `eye_test.json` | built after the test run | 9.4 |
| `examples_extra.json` | `../build_examples.py --add LABEL FILE.jsonl` | 9.4, only while `eye_test.json` is missing |

`base_vs_finetuned.json` and `few_shot.json` are **not** separate files: C1 and C7 are read from
`test_scores.json`.

System keys the notebook knows (any of these may be used, in any block; an unknown key is shown
as it is): `base`, `base_fewshot8`, `sft_B`, `dpo_A`, `dpo_B_window`, `dpo_B_final`, and the pod's
own names `dpobest-B`, `sft-B`, `dpobest-A`, `base`, `"<model> <variant>"` (for example
`"dpobest-B final"`, `"base fewshot8"`).

## `test_scores.json`

Exactly what `pod/analyze.py test` writes, with four optional keys added at the top level.

```
{
 "final_config": {"prompt": "full", "temperature": 1.0, "like_bias": 0},
 "rows": 1025, "classes": 93,
 "models": {                                  # read: every model and variant found
   "dpobest-B": {                             # REQUIRED: "dpobest-B" -> "window" -> "loss", "answers"
     "window": {"answers": 1025, "loss": 2.6, "loss_without_eos": 2.58,
                "loss_by_source": {"class_turn": 2.62, "pcw": 2.05, "poll": 3.07}},
     "full":   {"answers": 675, "loss": 2.53, "loss_without_eos": 2.51, "loss_by_source": {"class_turn": 2.53}}},
   "base":      {"window": {...}, "fewshot8": {...}},
   "sft-B":     {"window": {...}},
   "dpobest-A": {"window": {...}}},
 "comparisons": {                             # each: {"with_eos": C, "without_eos": C}; "a minus b"
   "base window minus dpobest-B window": ...,                    # C1
   "base fewshot8 minus dpobest-B window": ...,                  # C7
   "base fewshot8 minus base window": ...,                       # what the 8 examples add
   "dpobest-B full minus dpobest-B window, spoken only": ...},   # the final configuration (8.1)
 "generation": {                              # one entry per "<model> <variant>"; every key below is read
   "dpobest-B final": {"answers": 675,
     "habits_per_1000": {"like": .., "I think": .., "So at sentence start": .., "yeah / yep": ..},
     "habits_mine_per_1000": {same four keys},
     "length_vs_mine": .., "cut_off_share": .., "loops_share": .., "stop_rule_share": ..,
     "content_overlap": .., "content_overlap_other_answer": ..,
     "meaning_closer_to_mine": {"<embedder>": share, ...}},        # optional
   ...},

 # --- added after analyze.py; each is optional and the notebook says which are missing ---
 "win_rate":     {"<system>": M + {"against": "<system key>"}, ...},
 "voice_auc":    {"<system>": M + {"method": "tag contrast" | "trained minus base"}, ...},
 "detector_auc": {"<system>": M, ...},
 "sounds_like_me": {"classifier_auc": M, "mine": M, "classmates": M, "systems": {"<system>": M, ...}}
}
```

- `C` (one paired comparison) = `{"answers", "classes", "loss_a", "loss_b", "difference", "ci95": [low, high], "a_better_on_share"}`.
  `difference` is the first system's loss minus the second's, so negative means the first is better.
- `M` (one measure) = `{"value": x, "ci95": [low, high], "n": n}`. `ci95` and `n` may be left out.
- `win_rate`: `value` = the share of my test answers on which this system has the lower loss than
  the system named in `against` (ties left out). 8.1 shows the table as given.
- `voice_auc`: `value` = AUC of my real test answers against classmates' real test answers under
  the voice score (B models: log p under `Answer as: Brady` minus under `Answer as: a classmate`;
  variant A: fine-tuned minus base). The sentence in 8.1 uses `dpo_B_window` (or `dpobest-B`).
- `detector_auc`: `value` = AUC of a character n-gram logistic regression, cross-validated by
  class, telling this system's generated answers (1) from my real answers to the same asks (0).
  The sentence in 8.1 uses `dpo_B_final` (falling back to `dpo_B_window`) and `base`.
- `sounds_like_me`: a classifier trained on **train-split** real answers, mine (1) against
  classmates' (0). `classifier_auc` = its AUC on real held-out answers (the validity check; the
  notebook calls 0.75 or more "good enough"). `mine` and `classmates` = the share of my and of my
  classmates' real held-out answers it calls mine (the two anchors drawn in Figure 8.2). `systems`
  = the share of each system's generated answers it calls mine. A flat form, with the systems
  beside `classifier_auc` / `mine` / `classmates`, is also accepted. Balanced class weights are
  worth using: there are about eight classmates' answers for each of mine.

Perplexity is not a field: the notebook computes `exp(loss)`.

## `like_check.json`

Exactly `like_summary.json`: one entry per model (`dpobest-B`, `sft-B`, `dpobest-A`, `base`).

```
{"dpobest-B": {"answers": 618,
               "like_per_1000_tokens": {"expected": .., "actual": ..},
               "like_expected_over_actual": {"ratio": .., "ci95": [low, high]},
               "think_after_I_expected_over_actual": {"ratio": .., "ci95": [low, high]}},
 ...}
```

The verdict in 9.8 and 10 is read from `dpobest-B`: an interval above 1 means training inflated
"like"; an interval containing 1 means the model is calibrated on my words.

## `cv_handraise.json`

Either one run's `metrics.json` as `cv_handraise.py report` writes it (its `settings.tag` names
the embedding), or several runs keyed by embedding:

```
{"bge-small": <metrics.json>, "bge-large": <metrics.json>,
 "bge-large minus bge-small": {"AP_w": [difference, low, high]}}     # optional, paired on the same classes
```

Read from each `metrics.json`: `settings.tag`; and for `"all classes (out-of-fold)"`,
`"old test classes"` and `"old validation + test classes"`: `sessions`, `random_AP_w`, and per
model in `models` (`mlp_tcn_lr` is required; `tcn`, `mlp`, `gbt`, `TFIDF`, `QT`, `R` are drawn
when present): `AP_w`, `AP_w_ci`, `raises`, `raises_warned`, `pct_warnings_right`. Without the
paired key the notebook only says whether the two intervals overlap.

## `eye_test.json`

```
{"rule": "<one or two sentences: how the moments were drawn>",
 "systems": [{"key": "base", "label": "Pretrained only"}, ...],      # the order they are shown in
 "examples": [{"course": "...", "session": "...", "minute": 37.5 | null,
               "question": "<the professor's question, names masked>",
               "replies": 2,                                          # classmates' replies before mine: a count
               "mine": "<my real answer>",
               "answers": {"<system key>": "<that system's answer>", ...}},
              ...]}
```

The notebook shows `rule` at the start of the caption, my answer first, then the systems in the
order of `systems` with their `label`. A system missing from one example's `answers` is skipped
there. All text is HTML-escaped by the notebook. Once this file exists it replaces the validation
examples of `examples.json` in section 9.4.

## `examples.json` and `examples_extra.json`

`examples.json` is written by `../build_examples.py`: five validation asks drawn by a fixed
seed, each shown only after a name scan on every piece of text and a copying check on the model
answers (the rule and the counts are inside the file). The ask ids stay in
`../private/examples_source.json`. To add another system's answers to the same five asks, run
`../build_examples.py --add "<label>" <generations.jsonl>` (rows with `id` and `samples`): it
applies the same two checks and writes `examples_extra.json` =
`{"answers": [{"<label>": {"text": "...", "ended_on_its_own": true}}, ... one per example]}`.
