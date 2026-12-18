# Watson-GPT training data

`build_data.py` builds Watson-GPT's SFT data. It uses the Brady-GPT recipe, with the professor as
the person being modelled. Each row's target is one of his turns in class. The prompt is the class
header, the session's readings and the last ~350 words said before that turn. The rows use
Brady-GPT's TRL prompt-completion format.

```bash
cd ~/cs156-ml
.venv/bin/python pipeline3/watson/build_data.py            # build into pipeline3/private/data/watson
.venv/bin/python pipeline3/watson/build_data.py --check    # re-check the written files only
.venv/bin/python -m pytest pipeline3/watson/tests -q       # tests (synthetic data only)
```

All output goes under `pipeline3/private/data/watson/`, which git ignores:
`sft/{train,val,test}.jsonl`, `context/{train,val,test}.jsonl` (the class before each prompt's
window, keyed by Brady-GPT's prompt id), `split.csv` and `stats.json` (counts only).

## What it does

- **Classes.** Every class whose page names the same teacher as the CS156 classes. Classes are
  matched by teacher id, not by name. The script reads every data root given (`--roots`), so
  classes transcribed later are picked up when it is run again.
- **Speaker labels re-checked.** Pipeline 1 matched speech to people using voice events from the
  main room only. Here, a diarization cluster labelled professor (or nobody) whose speech is at
  least 50% covered by other people's voice events, from any room, is given to Brady or to that
  student. A cluster 20-50% covered is doubtful: its words stay in prompts, but a target may be at
  most 10% doubtful words. If the clock check fails (students' own words are not inside their
  voice events), the labels are left as they are.
- **Turns and masking.** These come from Brady-GPT's `prepare_data.py` and `names.py`. The turns
  are checked against `speaker_turns` field by field on every run.
- **Targets.** A target is a professor turn of 8 words or more. Turns over 250 words are cut into
  pieces at sentence ends. Each later piece's prompt ends with the earlier part of the same turn.
  Turns in intro and check-in activities are dropped (`--keep-intro` keeps them).
- **Split.** Splits are by whole class and fixed by rule (`assign_splits`).
  - Test: Pipeline 1's validation and test classes, then the newest classes Brady-GPT never
    trained on, up to 10.
  - Validation: the next 3-4 newest such classes, covering both courses.
  - Train: everything else. A class that only arrives in a later data root goes to train.
  - A rerun that would move a class already placed stops, unless `--resplit` is given.
- **Guards.** A run stops before writing anything if a prompt or history holds its target, if
  any context starts at or after its target, or if the turns differ from Brady-GPT's.

The `source` field is `class_turn`, as in Brady-GPT's spoken rows, so `generate.py` and
`eval_context.py` select these rows without changes. `speaker` is `watson`.

# Training Watson-GPT and the head-to-head (GPU pod)

Watson-GPT is trained with the recipe that trained Brady-GPT's 7B adapters. Then the pretrained
model, Brady-GPT and Watson-GPT are scored on both people's real test answers (plan §4 C, items
1-3). What is fixed before any result is in [PREREG.md](PREREG.md).

Everything runs on one rented GPU pod over SSH, as Brady-GPT and Pipeline 2 did: one 80-96 GB
card, a datacenter host, no persistent volume, masked data up by rsync only, no Hugging Face
token (the base model is public), wiped and terminated after the run. `modal_app.py` is **not
used** for any of this (decided 14 Dec); it stays only as a starting point for hosting a finished
model later.

| File | Runs on | What it does |
|---|---|---|
| `pod/push.sh` | Mac | builds what goes up (`podstage.py`), runs Brady-GPT's privacy gate on it, rsyncs it to `~/p3w`, checks every sha256 on the pod |
| `pod/setup.sh` | pod, once | Brady-GPT's environment from its own `uv.lock`, the base model at the pinned revision, the tests on the CPU |
| `pod/run.sh` | pod, in tmux | the chain: `smoke`, `trainA`, `score`, `generate` (`STEPS=` chooses); logs to `~/p3w.log` |
| `pod/pull.sh` | Mac | results back into `private/runs/watson/`, each checked by sha256 |
| `pod/wipe.sh` | pod | deletes `~/p3w` (and with `ALL=1` the model caches) before the pod is terminated |
| `wgtrain.py` | GPU | SFT, SPIN answers, DPO, merge, checks, recipe check. Each step is skipped once done; SFT and DPO resume from checkpoints |
| `wgscore.py` | GPU | loss of every model on every real test answer, with every token's log-probability, written to `scores.parquet` |
| `wgsample.py` | GPU | one answer per test row from each fine-tuned model, on its own prompts and on the other person's |
| `podstage.py` | Mac | the exact files `push.sh` sends, with counts, checks and a sha256 manifest |
| `analyze.py` | Mac | the loss table, the recipe-matched pairs (B against B, the headline; A against A), gain splits, who-said-it and detector AUCs, the voice score; writes JSON, prints markdown |
| `skeptic.py` | Mac | the length controls, the simple-feature baselines and the speech-pattern lists and rates that `analyze.py` reports |
| `wglib.py` | both | tags, models, paths, and the Brady-GPT import |

## Commands, in order

```
# 0. Mac, no GPU (from pipeline3/): tests on invented data and a tiny random OLMo 3
/Users/brady/ai_lab/experiments/brady-gpt/.venv/bin/python watson/tests/run.py unit   # 29 tests, ~25 s
/Users/brady/ai_lab/experiments/brady-gpt/.venv/bin/python watson/tests/run.py e2e    # 3 tests, ~1.5 min

# 1. Mac: rent the pod (one 80-96 GB card, datacenter tier, x86, CUDA 13 image with driver >= 580,
#    disk >= 150 GB if the hand-token job shares it), then send what the jobs need (~716 MB)
bash watson/pod/push.sh user@HOST PORT                  # counts only; refuses unless the privacy gate finds 0 hits

# 2. Pod: once
ssh -p PORT user@HOST 'bash ~/p3w/watson/pod/setup.sh'   # ~15 min: environment, 15 GB base model, CPU tests

# 3. Pod, in tmux so a sleeping Mac cannot stop it
ssh -p PORT user@HOST
tmux new -s p3w                                          # detach: Ctrl-b then d; back: tmux attach -t p3w
bash ~/p3w/watson/pod/run.sh                             # smoke, trainA, trainB, score, generate; or STEPS="..."
tail -f ~/p3w.log                                        # from another shell

# 4. Mac: results, then analysis
bash watson/pod/pull.sh user@HOST PORT                   # ADAPTERS=1 also fetches Watson-GPT's LoRA adapters
../.venv/bin/python -m watson.analyze --run watson       # -> private/runs/watson/out/watson/head_to_head.json

# 5. Pod: only after pull.sh says the checksums match and no step is left
ssh -p PORT user@HOST 'bash ~/p3w/watson/pod/wipe.sh'    # ALL=1 also removes the shared model cache; then terminate
```

- **The smoke step runs first and prints the full-run estimate for this card**, from its measured
  seconds per step, together with peak GPU memory and the Pipeline 2 check. Its recipe check
  reports `max_steps`; that is expected. The real run must report no difference.
- **Rerunning after a stop.** Every job continues where it stopped (time limit, crash, a killed
  session) when the same command runs again. `MINUTES=` (default 480) is each job's time limit.
- **Sharing the pod with the hand-token job.** Each GPU job here holds a lock file while it runs
  (`~/.gpu-<CUDA_VISIBLE_DEVICES>.lock`, `~/.gpu-all.lock` by default) and waits for it otherwise.
  A job that wraps itself in `flock` on the same file never overlaps with these. On a pod with two
  GPUs, `CUDA_VISIBLE_DEVICES=1 bash ~/p3w/watson/pod/run.sh` uses the second one. Everything here
  stays under `~/p3w` and `~/p3w.log`; the base model sits in the ordinary Hugging Face cache, so
  a job that needs the same model at the same revision does not download it again.
- **Running one job by hand:** `cd ~/p3w && env/.venv/bin/python -m watson.wgtrain --root ~/p3w --run watson`
  (likewise `watson.wgscore`, `watson.wgsample`; `--help` lists the options).
- **If DPO is dropped** (the plan's fallback), train with `--steps sft,spin,check_sft,recipe`.
  Then score with `--models brady_b,base,watson_sft,brady_sft_b,brady_a` and generate with
  `--models brady_sft_b,watson_sft`.
- **Variant B** (run `watsonB`, the headline pair) runs as `trainB` after `trainA`. By hand:
  `... -m watson.wgtrain --root ~/p3w --run watsonB --variant B`. `CLASSMATES_VAL=none`
  validates on his turns only: about 45 min less on an H100, but not Brady-GPT's rule.
  `STEPS=smokeB` times it first.
  - `score` and `generate` add B's models, and the classmate-tag (voice) cells, once
    `runs/watsonB` has finished. Run them again after `trainB`; only what is missing is scored.
- **What `analyze.py` writes:**
  - `head_to_head.json`: aggregates only, the tables it prints.
  - `speech_patterns_private.json`: the characteristic words and the token lists, kept private and
    never printed, because a list could hold a name the masker missed.

## What goes up, and what stays

`push.sh` sends about 716 MB. A copy of the sha256 manifest stays in `private/runs/watson/`.

| What | Size | Why |
|---|---|---|
| Watson-GPT's rows, `sft/{train,val,test}.jsonl` | 11.7 MB | training and his test turns |
| Brady-GPT's spoken test rows only, each with its row number | 2.6 MB | his test answers; the row number joins Pipeline 2's scores |
| Brady-GPT's `sft_classmates` rows: all 15,588 train rows (288 classes), and 4,300 of its 4,480 validation rows | 60 MB | variant B's second tag. The 180 validation rows from 3 of Watson's test classes are dropped, and `podstage.py` refuses if any of Watson's validation or test classes would go up |
| Brady-GPT's adapters `sft-A`, `sft-B`, `dpobest-A`, `dpobest-B` (weights, `adapter_config.json`, `training_args.bin`) | 640 MB | the models, and the reference settings for the recipe check |
| Brady-GPT's scripts the jobs import (list in `wglib.CODE_FILES`), unchanged | 0.7 MB | the recipe itself |
| Brady-GPT's `pyproject.toml` and `uv.lock` | 0.6 MB | `setup.sh` builds the same environment from them |
| Pipeline 2's per-answer losses on Brady's test rows | 0.1 MB | numbers only; the scorer's reference |

**The privacy gate** is Brady-GPT's own `privacy_check.py`, the one its `pod/push.sh` runs. It
scans every text file that goes up and must find 0 definite name hits. Watson's rows are scanned
without their first line, the tag, which names him on purpose (`build_data.py` scans them the
same way); that copy is never sent. Checked on 14 Dec: 0 definite hits in 6 files.

**Not sent:**
- the `context/` files: every prompt is scored and sampled as written;
- Brady-GPT's own train rows, and the classmates' test rows;
- any token or `.env` file.

The base model is public. `setup.sh` downloads it once into the pod's Hugging Face cache, at the
revision Brady-GPT was trained on (`a81bae42`). Generated answers stay on the pod and in `private/`.

## How Brady-GPT's code is used

Its scripts are imported from the uploaded copy and run through their own `main()`. Nothing in
`~/ai_lab` is edited.

| Script | Used | Notes |
|---|---|---|
| `train_sft.py` | unchanged, `--variant A --lr 1e-4 --no-checkpointing` | Variant A reads `sft/{split}.jsonl` and repeats each train row 3 times. Watson's rows have no grade, so no row gets a bonus copy. `--variant` (line 31) needs no change. |
| `train_dpo.py` | unchanged, `--variant A --spin ... --lr 2.5e-5 --loss sigmoid_norm --sft-weight 1` | `--sft` and `--out` are given, so the variant (line 114) only names defaults. |
| `merge_model.py`, `eval_memorization.py`, `eval_drift.py` | unchanged | |
| `generate.py` | `sample()` and `prompt_ids()` only | `main()` (line 77) fixes batch 4 and the vLLM path. The SPIN answers call `sample()` with a larger batch; the row format of `main()` is kept. |
| `eval_context.py` | `hf_means` (the scorer's self-check), `STOPS` | `insert_history` (line 89) is not used, because no whole-class prompt is built. It needs `\n\nProfessor: ` in the prompt, and only about two thirds of Watson's prompts have it. |
| `voice_score.py` | `mean_logprobs()` only, for variant B's voice check | `with_tag()` (line 36) accepts only the Brady and classmate tags, so `wgtrain.py` retags the prompts itself (Watson's tag against the classmate tag) and scores them with the unchanged `mean_logprobs()`, as `run_v2.sh` ran `voice_score.py --validate val` after SFT-B. Reported, never blocking. |
| `eval_regurgitation.py` | not run | It needs the transcripts, which are not uploaded. Its speaker pattern (lines 24-26) would flag every quote of the professor, which is Watson's own speech here. The memorization check covers his own turns. |

**Overrides (in `wgtrain.py`, `wglib.py`; none changes what is trained):**
- **The trainer classes.** `SFTTrainer` and `DPOTrainer` inside those modules are swapped for a
  subclass that:
  - resumes from the newest checkpoint;
  - saves and stops at the time limit;
  - saves DPO every 25 steps, which `train_dpo.py` never does.
- **`generate.SAMPLING` gets `top_k=0` while the SPIN answers are drawn.** Transformers adds
  top-k 50 by default. vLLM, which drew Brady-GPT's SPIN answers, has no top-k.
- **The base model is set before `common` is imported.** `common.py` reads it once and binds it
  as a default argument. It is set to the pinned snapshot's folder, so every job runs offline.
- **Tests only:** `WG_FORCE_CPU=1` hides the Mac's GPU and gives TRL `use_cpu=True`.

**The recipe in the 7B log differs from `run_v2.sh` alone.** `run_v2.sh` ran SFT with `DPO=0`.
The DPO that made `dpobest-*` ran later, through `run_dpo_fix.sh` with `TAG=dpobest` and the
1B sweep's winning flags (`--loss sigmoid_norm --sft-weight 1`). The adapters' own
`training_args.bin` confirm it. Plain `run_v2.sh` would have used `--loss sigmoid`. After
training, `recipe` compares Watson-GPT's saved arguments with `sft-B` and `dpobest-B`, field by
field.

## Transformers, not vLLM, for scoring and sampling

Both are plain Transformers, in the same pinned environment that trains. This is the path least
likely to fail on a first run:
- **One environment.** vLLM 0.32 pins torch 2.13 and transformers below 5.20, so it would need a
  second image.
- **vLLM brings no OLMo 3 code of its own.** It runs this model through its Transformers backend
  anyway.
- **vLLM cannot stack Brady-GPT's two adapters.** Each model would first have to be merged and
  written out (15 GB each).
- **The jobs are small.** About 10,400 scoring passes and 3,000 answers. vLLM would save perhaps
  20 minutes, about $1.5.
- **Plain Transformers was the reference.** Pipeline 2 checked vLLM against it.

The scorer runs one sequence at a time, with no padding. It is Brady-GPT's
`eval_context.hf_means`, kept per token. Two self-checks run before the bulk of the work:
- The per-token log-probs average to exactly `hf_means` on 4 rows. The limit is 1e-5; the tiny
  model gives 3e-7.
- The pretrained model and the Brady-GPT models rescore 24 of Brady's rows, spread over prompt
  length, that Pipeline 2 scored with vLLM. The job stops unless every token count is equal and
  the losses are within Pipeline 2's own crosscheck limits: mean |difference| ≤ 0.01, signed
  ≤ 0.005.

The token counts were also checked on the Mac against all 675 rows of all 4 models: all equal.
`analyze.py` then compares all 675 rows per model. Scored tokens equal trained tokens: the chat
template of prompt plus completion, as TRL tokenizes it. That holds on every real Brady and
Watson row (0 mismatches in 2,566) and is a test.

Sampling uses batched `generate`, longest prompts first, seeded by batch. A stop string is cut
afterwards, exactly as vLLM returns it.

## Time, cost, memory and disk (estimates until the smoke step measures them)

**Basis:**
- Brady-GPT's 7B run on an H200 on 1 Nov (`runs/pod-20261101-2013.log`, `pipeline2/results/runs.csv`):
  - SFT A: 7.7M tokens in 24.8 min (5,171 tokens/s).
  - SFT B: 17.7M tokens, 766 steps in 102.4 min, of which about 54 min was evaluating 16 times on
    5,466 validation rows (204 s each). Both runs train at about 6,200 tokens/s once evaluation is
    taken out.
  - DPO: about 2,430 pairs in 19 min.
- Watson's workload, counted with the OLMo tokenizer:
  - SFT A: 1,759 rows × 3, 4.9M tokens, 165 steps.
  - SFT B: those plus 15,588 classmates' rows (10.0M tokens): 14.9M tokens, 653 steps. Validation:
    239 + 4,300 rows, 3.0M tokens per evaluation.
  - SPIN: about 2,000 answers.
  - DPO: about 1,250-1,450 pairs. 185 targets are under 15 words, and Brady's cut-off rate was 8%.
  - Scoring: 10,374 single passes of about 870 tokens. Generation: 2,964 answers.
- Speed ratios assumed, not measured:
  - an H100 about 1.2× slower than the H200 for this training, plus about 15% for 2 rows per pass instead of 4;
  - an RTX PRO 6000 96 GB about 1.8× slower than an H100 (lower bf16 throughput and memory bandwidth);
  - an A100 80 GB about 2.3× slower than an H100.
- Price: Brady paid $1.80/h for an RTX PRO 6000 on Vast.ai on 3 Dec.

| Step (`run.sh`) | H100 | RTX PRO 6000 96 GB | A100 80 GB | Notes |
|---|---|---|---|---|
| `setup.sh` | 10-20 min | same | same | mostly downloads; the CPU tests take ~2 min |
| `smoke` | 0.4 h | 0.7 h | 0.9 h | 4 + 3 training steps, 128 answers, 3 models × 32 rows scored and sampled; ~6 model loads |
| `smokeB` (optional) | 0.25 h | 0.45 h | 0.6 h | the same for variant B, validating on 256 classmates' rows |
| `trainA` | 1.0-1.25 h | 1.8-2.3 h | 2.3-2.9 h | SFT ~25 min on an H100, SPIN and val answers ~12, DPO ~15, merge ~4, checks ~7 |
| `trainB` | 2.2-2.6 h | 4-4.7 h | 5-6 h | SFT-B ~1.75 h on an H100 (14.9M tokens, 653 steps: ~55 min training, ~50 min evaluating 15 times on 4,539 validation rows), then ~40 min as in A plus the voice check. `CLASSMATES_VAL=none`: about 45 min less on an H100, ~80 on an RTX PRO 6000 |
| `score` | 0.5-0.6 h | 0.9-1.1 h | 1.1-1.4 h | 9 models and the voice cells, ~25,200 passes plus 9 loads (A's models alone: 0.25-0.35 h) |
| `generate` | 0.5-0.6 h | 0.9-1.1 h | 0.9-1.1 h | 4 models (Brady-GPT B and A, Watson-GPT A and B), 186 batches of 32 |
| **Total** | **about 4.5-5.5 h** | **about 8-9.5 h, $14-17 at $1.80/h** | **about 9.5-11.5 h** | |

**GPU memory, estimated:** one 80 GB card covers every step.
- SFT, 2 rows per pass, no checkpointing: 30-40 GB.
- Sampling at batch 32: about 40 GB (the KV cache is 0.5 MB per token).
- DPO: 25-30 GB.
- Scoring: about 17 GB.

The hand-token job should not run on the same card at the same time: the GPU lock in `run.sh`
serialises them if both take it. Each step's `done/<step>.json` records the measured `peak_gb`.
Loading the 7B passes through CPU memory: 32 GB of RAM or more.

**Disk on the pod**, for this chain alone:
- the environment: about 10 GB after `uv cache clean`;
- the base model: 14.6 GB;
- the merged Watson-GPT: 14.6 GB;
- the data and adapters sent: 0.7 GB;
- trainer checkpoints while training: about 2 GB.

That is about 45 GB, or about 60 GB once variant B is added. With the hand-token job on the same
pod, ask for 150 GB or more.

## Differences from how Brady-GPT was trained

These are listed in PREREG.md under "Limits":
- **Mixture.** Watson-GPT B now has Brady-GPT as trained's mixture: his rows ×3, plus the same
  classmates' rows ×1 under the same tag, validated on both. It runs 653 steps against Brady's
  766: he has fewer turns than Brady had answers. Watson-GPT A (his rows ×3, 165 steps) matches
  Brady-GPT A (279 steps).
  - The classmates' rows are the same rows Brady-GPT used: students' answers in Brady's 288
    training classes, most of them taught by other professors. 451 of them come from the 7 classes
    that are also Watson-GPT train classes. For Brady-GPT they were his peers; for Watson-GPT they
    are the students of a different course mix.
  - 180 of Brady-GPT's classmates' validation rows are left out, because they come from 3 of
    Watson's test classes.
  - Brady's grade bonus (63 extra copies of well-graded answers) has no Watson counterpart: his
    turns have no grades.
- **Data.** Brady's targets include written answers; Watson's long turns are split into pieces.
  The two prompts end differently.
- **SPIN answers.** Transformers instead of vLLM, and seeded by batch rather than one seed shared
  by every prompt. The sampling settings are the same.
- **Hardware.** The rented card instead of the H200: on an 80-96 GB card, 2 rows × 16 instead of 4 × 8 (the effective
  batch is the same).

# The debate, for the final video (`wgdebate.py`)

Brady-GPT and Watson-GPT debate each other in an invented class, "Wizards and magic in machine
learning". The session (title, learning outcomes, study guide, his opening words, the
catchphrase, turn limits and scoring weights) is in [`debate/wizards.toml`](debate/wizards.toml).
That file is invented text and is safe to edit.

**What each model sees.** Each model gets its prompt in the layout of its own training prompts
(`wgformat.py`, copied from both builders). Every prompt is parsed and checked before use; the
same parser accepts all 5,984 real spoken training prompts of the two models.
- **Watson-GPT** reads the last ~350 words of the debate as `Professor:` / `Brady:` lines.
- **Brady-GPT** reads the professor's latest question as `Professor: <ask>` and the debate before
  it as the class so far (Pipeline 2's final configuration; `brady_prompt = "window"` for exactly
  as trained).

**How each turn is made.**
- Four candidates are sampled per round at temperature 1.0, top-p 0.95, no top-k (Pipeline 2's
  final settings).
- Each candidate is cut at its last full sentence under `max_words` (45; at least `min_words`, 20).
- A candidate is resampled if it holds a mask label such as `[NAME]`, a word repeated three times
  in a row, or a line opened for another speaker.
- After 3 rounds the best candidate is kept with a flag, with any sentence holding a mask removed.
- I kept Pipeline 2's sampling settings for these short turns: the sentence cut and the resampling
  handle length, and changing the settings would change the voice the tests measured.

**The catchphrase.**
- In his 1,759 train turns, "hey man" occurs 50 times in 48 turns from 11 classes (0.26 per 1,000
  words). Only 1 of those turns starts with it; it usually comes mid-turn, about 68 words in.
  Validation has it 4 times, test 14 times (0.16 per 1,000 words).
- So two placements are offered:
  - `start`: the turn's first words, as asked. His opening turn uses this, with the config's opening
    words after the phrase.
  - `call_on`: his turn ends with a sentence that starts with the phrase, and the model finishes it.
    This is closer to how he uses it. The one later forced turn uses this: the first of his turns
    after a student question or challenge.
- Each turn records `forced_prefix` and `forced_position`.
- The pod's `summary.json` gives his real rate and, once test generations exist, Watson-GPT's
  unprompted rate in its own answers.

**Ranking.**
- 12 candidate debates per pairing (seeds 0 to 11), each scored on declared criteria
  (`score_debate`):
  - turn-length balance;
  - both speakers on the theme words;
  - consecutive turns sharing content words;
  - the catchphrase present where forced;
  - minus flagged turns.
- Everything is written, ranked, under `~/p3w/out/debate/<pairing>/`:
  - `debates.jsonl`: one line per turn, with `speaker`, `text`, `forced_prefix`, `seed`, `turn`,
    `rank`, `flags` and `copy_flags`, and `sentences` for his turns;
  - `ranking.json`;
  - the prompts, in `prompts.jsonl`;
  - `NN_seedS.txt` for reading, each headed "AI-generated".
- The owner picks; nothing is published.

**Pairings** (`--pairings auto`):
- Brady-GPT as trained against Watson-GPT A;
- against Watson-GPT B, once `runs/watsonB` has its DPO adapter;
- the pretrained model in both seats, as the no-fine-tuning control for the write-up.

**Memory.** One 7B model with every LoRA adapter beside it, switched per turn: about 18 GB of GPU
memory. Two active adapters (SFT and DPO) give exactly the merged model's logits, which a test
checks.

**Hand-raise hook.** Every professor turn is also written as its `sentences`. A second pass,
`--interrupts cut.json` with `[{"seed": 3, "turn": 4, "after_sentence": 2}, ...]`, reruns those
debates (same seeds):
- every turn before the cut comes out as in the first pass;
- his turn is cut after sentence k and ends with a short call-on written by the model after
  `Yeah,` (or after the catchphrase, if that turn was forced);
- the student answers next.
Output goes to `<pairing>-interrupts/`.

**Commands:**
```
bash watson/pod/push.sh root@HOST PORT                                    # Mac: the code (and the data, unchanged)
STEPS=debate LOCK=0 bash ~/p3w/watson/pod/run.sh                          # pod, in tmux; LOCK=0 shares a busy card
STEPS=debate LOCK=0 INTERRUPTS=~/p3w/cut.json bash ~/p3w/watson/pod/run.sh # pod: the second pass, when wanted
bash watson/pod/pull.sh root@HOST PORT                                    # Mac: -> private/runs/watson/out/debate/
../.venv/bin/python -m watson.wgdebate copycheck --debates private/runs/watson/out/debate \
    --rows ~/ai_lab/experiments/brady-gpt/data/sft/train.jsonl ~/ai_lab/experiments/brady-gpt/data/sft_classmates/train.jsonl
../.venv/bin/python -m watson.wgdebate catchphrase --data private/data/watson --out private/runs/watson/out
```

**Copy check.**
- On the pod, every turn is checked for 12-word runs copied from Watson-GPT's train rows (his turns
  and their prompts).
- The Mac command above checks Brady-GPT's train rows and its classmates' rows.
- Both write flags beside `debates.jsonl` and print counts only. Nothing is deleted.

**Time.** One debate is about 8 turns, each mostly one round of 4 candidates (96 new tokens), plus
two short call-ons. That is about 45 s on an H100 alone. The three pairings × 12 debates take about
25-35 min alone, or roughly 45-70 min beside a training job on the same card.

**Privacy.** The generated lines are in two real people's styles. Like everything under `out/`,
they stay on the pod and in `private/`.

## Three segments, one class (playlists)

`--configs A.toml B.toml C.toml` makes one debate out of the segments, in order. Each segment
has its own title, activity, learning outcomes, readings, Brady's pre-class work and the
professor's opening words.

**`carry` (the default): one continuous class.**
- Brady-GPT's class so far holds the earlier segments, with an `[activity]` marker where the
  activity changes, as in the training data.
- Watson-GPT's 350-word window simply sees the most recent part.
- `--no-carry` starts every segment fresh.

**The catchphrase** is forced at the start of his first turn of segment 1. It is forced once
more as a call-on in a later segment: at his first turn there after a student question or
challenge, or else at his last turn. Elsewhere the model decides.

**Ranking:** each segment is scored with its own theme words, and the overall score is the mean
of the segments' scores. `ranking.json` ranks the candidates overall and per segment.

**Stitching** (`--stitch A,B,C`) makes one debate whose segment i is driven by seed i.
- Segment 1 is exactly seed A's.
- With carry on, segments 2 and 3 are new continuations (seed B's random draws, a different class
  so far), so they must be read again.
- With carry off it reproduces each chosen segment exactly.
- My advice: with carry on, pick a whole candidate from the overall ranking. Stitch only when no
  candidate has three good segments, and reread the result.

**Hand-raise interrupts:** `[{"seed": 0, "segment": 2, "turn": 2, "after_sentence": 1}]`, where
`turn` counts within the segment (`segment_turn` in the output).

**What the models see, and the limits for writing a config:**
- **Watson-GPT** sees the header and `Readings and pre-class instructions: <study_guide>`. His
  training prompts never had a pre-class work line, so he never gets one.
- **Brady-GPT** sees the same readings line plus `My pre-class work: <brady_pcw>` when it is set.
- `study_guide`: up to 200 words are shown, then "…". It needs more than 10 words, or the
  readings block is left out (Brady-GPT's rule).
- `brady_pcw`: up to 300 words.
- `los`: the first 6 are shown, as in the training headers.
- `opening`: about 25 words at most. The phrase plus the opening plus at least one sentence of
  the model's own must fit in `max_words` (45). Openings of 15-22 words leave 20-30 words for the
  model.
- `title` and `activity` go in whole on the header lines (and the activity in the `[activity]`
  markers). Training activity names are short, so a long activity line is unusual but valid.
- In a real class only the activity changes and the title stays; here each segment has its own
  title, as configured.

**On the pod:**
```
ssh -p PORT root@HOST 'mkdir -p ~/p3w/debate_configs'
scp -P PORT pipeline3/private/debate/[123]_*.toml root@HOST:p3w/debate_configs/        # the three numbered configs only
STEPS=segments LOCK=0 DEBATE_N=6 DEBATE_PAIRINGS=brady_b:watson bash ~/p3w/watson/pod/run.sh   # a first look
STEPS=segments LOCK=0 STITCH=3,0,5 bash ~/p3w/watson/pod/run.sh                                # one stitched debate
```
`DEBATE_CONFIGS` defaults to `~/p3w/debate_configs/*.toml`, sorted, so copy only the three
numbered files there, or set the variable to the three paths. `DEBATE_CARRY=0` turns carry off;
`DEBATE_NAME` names the output folder (default `segments`).

**Time** (estimates; nothing measured on the real models yet):
- A debate is about 30 turns plus 2 call-ons: about 2.5-3 min on an H100 alone, 4-6 min beside a
  training job.
- `--debates 6`: about 15-18 min per pairing alone, 25-35 min shared.
- The `auto` pairings (Brady-GPT vs Watson-GPT A, the pretrained control, and Watson-GPT B once
  trained) multiply that by 2-3.
- 12 debates double it.

## Natural turns, the engagement instruction and the pilot (15 Dec)

**Why the first debates sound like sentence-finishing.** `capped` mode cut every turn at its last
full sentence under `max_words` (60), whether or not the model had finished.
- His median turn in those candidates is 50 words, and 74 of 144 are at 50 or more; Brady's
  median is 47. Their real turns are longer: his median is 99 words (p90 214), Brady's 58.
- So most turns were the beginning of a longer one, and the next speaker carried the thought on.
- By the declared start test (`mid_start`), only 6.8% of those turns begin mid-sentence. That is
  below the real rates in their training turns (27% of his, 17% of Brady's, which is diarised
  speech). So the continuation was mostly in the thought, not in the grammar.

**`turn_mode = "natural"`.** A turn is what the model writes until it stops by itself: the end
token, or the point where it would open another speaker's line. Nothing inside a kept turn is cut.
Candidates are rejected, not trimmed, when they:
- run past `natural_max_new_tokens` (300) without ending;
- are under `min_turn_words` (8) or over `max_turn_words` (150);
- hold a mask or a loop;
- have no final full stop (`require_full_stop`);
- begin mid-sentence (`start_guard`).

The ceiling is 150 words, not 180, because Brady-GPT's prompt keeps only the last 150 words of
the professor's turn it answers, as in training. At 150 Brady always sees the professor's whole
point. The cost: 35% of his real turns are longer, so his turns come out shorter than his natural
ones.

**Segments by speech.** A segment runs until `segment_words` (560, about 2.5 min at 3.7 words/s)
have been spoken, with at least `min_exchanges` (3) and at most `max_turns` (20) turns. It always
closes on Brady's answer. The professor opens every segment, so turns alternate across the whole
class and his next opening can react to that answer.

**The engagement instruction**, `engage` (placed off the training distribution, wherever it goes;
wording in `[engage]`):
- `"ask"`: a paragraph just before `What do you say?`;
- `"activity"`: added to the header's Activity line;
- `"readings"`: after the readings, beyond the 200-word clip so it is never cut;
- `"none"`.
It is left out of the class's very first turn, which has nothing to answer.

**Picking a candidate**, `pick`:
- `"first"`: the first candidate that passes;
- `"engage"`: the passing candidate of the round with the best `engage_score`:
  - plus the share of the other's content words taken up;
  - plus 0.5 × the share of the other's last question taken up in the first two sentences;
  - plus 0.25 if a question was answered;
  - minus 1 if the turn starts mid-sentence;
  - minus 0.5 × the share of its own words repeated from its previous turn.
- Every candidate is logged with its problem, score and natural end. `chosen_by` says which rule
  kept the turn.

**What each model sees on each turn** (natural mode, carry on):
- **Watson-GPT:**
  - his tag;
  - `Class discussion in <course> - <segment title>`;
  - `Activity:` and the segment's learning outcomes;
  - `Readings and pre-class instructions: <study guide, at most 200 words>`. Never a pre-class work
    line, which his training prompts never had.
  - the last ~350 words said, as `Professor:` / `Brady:` lines with their name tags, oldest first.
    The oldest line may start mid-turn, exactly as in training; earlier topics are included as the
    window reaches them.
  - the instruction, if `engage = "ask"`;
  - `What do you say?`
- **Brady-GPT:**
  - his tag and the same header and readings;
  - `My pre-class work: <brady_pcw>` only where the config sets it (topic 1; nothing is invented
    for topics 2 and 3);
  - `Class so far:` with every earlier turn, `[activity]` markers at topic changes;
  - `Professor: <the turn he answers>`. That is his latest turn with a question within the last 6,
    else his latest; whole, since it is at most 150 words.
  - any replies since;
  - the instruction, if `engage = "ask"`;
  - `What do you say?`
- With capped 50-word turns his window held about 7 turns. With natural turns it holds fewer; the
  pilot measures it (`watson_window_turns_mean`). Counting his window in turns instead of words
  would be off-distribution and is not done.

**New config keys** (`[debate]`; the defaults keep old configs running exactly as before):
- `turn_mode = "capped" | "natural"`
- `natural_max_new_tokens = 300`
- `min_turn_words = 8`, `max_turn_words = 150`
- `segment_words = 560`, `min_exchanges = 3`, `max_turns = 20`
- `start_guard = true`, `require_full_stop = true`
- `pick = "first" | "engage"`
- `engage = "none" | "ask" | "activity" | "readings"`
- `[engage]`: `text` (with `{other}`), `activity_text`, `readings_text`, and optional `[engage.weights]`
  (keys `uptake`, `question`, `answered`, `mid_start`, `self_repeat`).

In a playlist, the turn mode, pick, engage and token settings come from the first config;
`segment_words`, `min_exchanges` and `max_turns` come from each segment's own. In natural mode
`turns`, `max_words` and `max_new_tokens` are ignored.

**Pilot** (`STEPS=pilot`): arms A-F of `PILOT_ARMS` on topics 1 and 2, 3 seeds each, 3 exchanges
per segment, pairing Brady-GPT vs Watson-GPT A.

| Arm | Turn mode | Instruction | Pick |
|---|---|---|---|
| A | capped (today's, as the reference) | | |
| B | natural | none | first |
| C | natural | ask | first |
| D | natural | activity | first |
| E | natural | none | engage |
| F | natural | ask | engage |
| G | natural | readings | first (optional) |

It writes every transcript and `pilot_table.md`. The Mac check on any folder of candidates, with
the same measures:
```
../.venv/bin/python -m watson.wgdebate measure --debates <folder with cand_seed*.jsonl> --configs <its configs>
```

## The name guard (15 Dec)

No personal name other than Brady's and the professor's may be spoken in the video. The roster
tools find almost nothing in the generated turns, yet the professor's turns call on people by
first name. Those names are on no roster: they are spellings the masker missed, and they occur
unmasked in the training rows. So every candidate turn now passes a check that needs no roster
(no roster goes to the pod, not even hashed):

- **Vocabulary**: built on the pod at start-up from the masked rows already there (Watson-GPT's
  train rows, plus the classmates' train rows when present). It records how often each word is
  written in lower case, in how many classes a capitalised word is called on, and which
  capitalised words the course material (headers and readings) uses in at least 3 classes.
- **A hit** (`name_hits`) is any of these:
  - `call-on`: a capitalised word where a name is called on ("Yeah. X.", "X, you wanna ...",
    "go ahead, X", "And X?"). It passes only if it is an ordinary call-on word: in `CALLON_STOP`,
    or called on in 3+ classes and written in lower case 20+ times.
  - `unknown capital`: a capitalised word that the masked text never writes in lower case.
  - `given name`: a word on an optional given-names list (`--given-names FILE`, for example
    `/usr/share/dict/propernames`), inside a sentence or called on.
- **Never a hit**: Brady, Professor, Watson, the course-material words, and every capitalised
  word of the session configs (plus a config's own `[names] allow = [...]`).
- **Rejection**: a candidate with a hit gets the problem `names a person`, the worst severity in
  both turn modes. It is used only if every candidate names someone, and then every sentence with
  a name is dropped (`unname`, like `unmask`). A named turn is never kept, flagged or not.
- **Logging**: each turn records `name_rejections`. In natural mode the candidate log shows the
  problem.

On the Mac, a roster check of one chosen candidate prints counts and line numbers only. It exits 1
if any line holds a rostered name, or a word that the guard flags and that is within two edits of
a roster name:

```bash
../.venv/bin/python -m watson.wgdebate namecheck \
    --debate private/runs/watson/out/debate/final/brady_b-vs-watson/cand_seed5.jsonl \
    --configs private/debate/[123]_*.toml
```

The command uses Brady-GPT's `names.py` (all rosters and graders), so it runs in the CS156
environment and never on the pod.
