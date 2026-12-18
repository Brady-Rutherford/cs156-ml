"""Train Watson-GPT with Brady-GPT's 7B recipe, step by step. Runs on the GPU pod (pod/run.sh).

    cd ~/p3w && env/.venv/bin/python -m watson.wgtrain --root ~/p3w --run watson [--minutes 480]
    ... -m watson.wgtrain --root ~/p3w --run watsonB --variant B     # Brady-GPT as trained's mixture
    ... -m watson.wgtrain --root ~/p3w --run smoke --smoke          # a few steps: speed and memory

Variant A trains on his turns x3 (Brady-GPT's variant A). Variant B adds the classmates' spoken
turns x1 under "Answer as: a classmate", read from ROOT/data/classmates through Brady-GPT's own
common.sft_rows("B", ...) path, for training and validation (variant B validates on both, as
Brady-GPT's B did); this is the mixture Brady-GPT as trained had. In both variants SPIN and DPO
use his own train turns only, as Brady-GPT's B did (its 2,445 pairs came from its 2,950 own asks),
and variant B also runs the voice-score check run_v2.sh ran after SFT-B.

The recipe is what trained Brady-GPT's 7B adapters on 1 Nov 2026: pod/run_v2.sh for SFT, then
pod/run_dpo_fix.sh with TAG=dpobest and the 1B sweep's winning flags for DPO (the log is
brady-gpt/runs/pod-20261101-2013.log; the settings are in each adapter's training_args.bin).

  sft        train_sft.py --variant A --lr 1e-4 --no-checkpointing --batch 2|4: effective batch 32,
             1 epoch, cosine, 3% warm-up, max length 2,048, LoRA r 16 / alpha 32 / dropout 0.05 on
             every linear layer, the checkpoint with the best validation loss. Variant A reads
             sft/{split}.jsonl and repeats every train row 3 times; here those are Watson's rows.
  spin       one answer of the SFT model to every train prompt, and one to every val prompt for the
             checks: generate.sample at temperature 0.8, top-p 0.95, up to 256 new tokens.
  check_sft  eval_memorization.py and eval_drift.py on those answers. Reported, never blocking:
             run_v2.sh did not stop on them either.
  dpo        train_dpo.py --spin <spin> --lr 2.5e-5 --loss sigmoid_norm --sft-weight 1 (beta 0.1):
             his real turn beats the SFT model's answer; cut-off answers and real turns under 15
             words are skipped (train_dpo.spin_pairs).
  merge      merge_model.py sft dpo: one full model folder (for vLLM, the debate, an upload).
  check_dpo  memorization and drift of the final model (600 train prompts, the val prompts).
  recipe     Watson's saved training arguments and LoRA settings against Brady-GPT's
             (training_args.bin, adapter_config.json of sft-B and dpobest-B).

Brady-GPT's scripts run unchanged, imported from the code folder and called through their main().
One override: the trainer class inside train_sft and train_dpo is swapped for a subclass that
resumes from the newest checkpoint in its output folder, stops cleanly at the time limit after
saving a checkpoint, and (DPO only: train_dpo.py saves none) saves one every 25 steps. None of this
changes what is trained. Each step writes runs/<run>/done/<step>.json when it has finished and is
skipped after that. Prints numbers only, never text.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

from . import wglib

STEPS = ("sft", "spin", "check_sft", "dpo", "merge", "check_dpo", "recipe")
SFT_LR, DPO_LR = "1e-4", "2.5e-5"                  # run_v2.sh: one_model 7b ... 1e-4 2.5e-5
DPO_FLAGS = ["--loss", "sigmoid_norm", "--sft-weight", "1"]  # the 1B sweep's winner ("lennorm")
DPO_SAVE_EVERY = 25
CHECK_LIMIT = 600                                  # run_v2.sh / run_dpo_fix.sh: --limit 600
EFFECTIVE_BATCH = 32                               # common.EFFECTIVE_BATCH
MY_REPEATS = 3                                     # common.MY_REPEATS (variant A)

# What defines the recipe, compared field by field with Brady-GPT's saved arguments.
SFT_KEYS = ("learning_rate", "num_train_epochs", "max_steps", "lr_scheduler_type", "warmup_steps",
            "max_length", "gradient_checkpointing", "packing", "padding_free", "use_liger_kernel",
            "eval_strategy", "eval_steps", "save_steps", "save_total_limit", "load_best_model_at_end",
            "metric_for_best_model", "seed", "bf16", "loss_type", "completion_only_loss",
            "truncation_mode", "weight_decay", "optim", "adam_beta1", "adam_beta2", "adam_epsilon",
            "max_grad_norm")
DPO_KEYS = ("learning_rate", "num_train_epochs", "max_steps", "lr_scheduler_type", "warmup_steps",
            "max_length", "gradient_checkpointing", "use_liger_kernel", "seed", "bf16", "beta",
            "loss_type", "loss_weights", "ld_alpha", "precompute_ref_log_probs", "truncation_mode",
            "label_smoothing", "weight_decay", "optim", "adam_beta1", "adam_beta2", "adam_epsilon",
            "max_grad_norm")
LORA_KEYS = ("r", "lora_alpha", "lora_dropout", "target_modules", "task_type", "bias", "use_rslora",
             "use_dora", "modules_to_save")


class TimeLimitReached(Exception):
    """A step stopped early on purpose; its work so far is saved and a rerun continues it."""


class Ctx:
    def __init__(self, a, on_checkpoint=None):
        self.root = Path(a.root)
        self.run = self.root / "runs" / a.run
        self.data = Path(a.data) if a.data else self.root / "data" / "watson"
        self.code = Path(a.code) if a.code else self.root / "code" / "brady-gpt"
        self.adapters = self.root / "adapters"
        self.a = a
        self.start = time.time()
        self.deadline = self.start + 60 * a.minutes if a.minutes and a.minutes > 0 else None
        self.on_checkpoint = on_checkpoint
        self.trainers, self.resumed = [], []
        self.run.mkdir(parents=True, exist_ok=True)
        self.log_file = self.run / "log.txt"

    def say(self, text):
        line = f"== {time.strftime('%H:%M:%S')} {text}"
        print(line, flush=True)
        with open(self.log_file, "a") as f:
            f.write(line + "\n")

    def checkpoint(self):
        if self.on_checkpoint:
            self.on_checkpoint()

    def past_deadline(self):
        return self.deadline is not None and time.time() > self.deadline

    def done_file(self, step):
        return self.run / "done" / f"{step}.json"


# ----------------------------------------------------------------------------- helpers


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def call_main(fn, prog, argv):
    """A Brady-GPT script's main(), as if run from the command line."""
    with patched(sys, "argv", [prog, *map(str, argv)]):
        return fn()


def quietly(fn, *args):
    """fn's return value and what it printed (the eval scripts print rates and verdicts only)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = fn(*args)
    return code, buf.getvalue()


def free_memory(ctx):
    ctx.trainers.clear()
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def prune_checkpoints(folder, keep=None):
    for p in Path(folder).glob("checkpoint-*"):
        if p.is_dir() and p.name != keep:
            shutil.rmtree(p, ignore_errors=True)


def guard_callback(ctx, save_every):
    from transformers import TrainerCallback

    class Guard(TrainerCallback):
        """Time limit, a debugging stop after N steps, and periodic saves. Only sets flags the
        Trainer already reads; changes nothing that is trained."""

        def __init__(self):
            self.fired, self.steps_here = None, 0

        def on_step_end(self, args, state, control, **kw):
            self.steps_here += 1
            if save_every and state.global_step % save_every == 0:
                control.should_save = True
            why = None
            if ctx.past_deadline():
                why = f"time limit of {ctx.a.minutes:g} min reached"
            elif ctx.a.stop_after_steps and self.steps_here >= ctx.a.stop_after_steps:
                why = f"stopped after {ctx.a.stop_after_steps} steps as asked"
            if why and state.global_step < state.max_steps:
                control.should_save, control.should_training_stop, self.fired = True, True, why
            return control

        def on_save(self, args, state, control, **kw):
            if save_every:  # train_dpo.py sets no save_total_limit: keep only the newest
                prune_checkpoints(args.output_dir, keep=f"checkpoint-{state.global_step}")
            ctx.checkpoint()

    return Guard()


def resumable(cls, ctx, save_every=None):
    """`cls` (SFTTrainer or DPOTrainer) that resumes from the newest checkpoint in its output folder
    and raises TimeLimitReached after a clean early stop."""
    from transformers.trainer_utils import get_last_checkpoint

    class Resumable(cls):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.wg_guard = guard_callback(ctx, save_every)
            self.add_callback(self.wg_guard)
            ctx.trainers.append(self)

        def train(self, *a, **k):
            out = Path(self.args.output_dir)
            last = get_last_checkpoint(str(out)) if out.is_dir() else None
            if last and k.get("resume_from_checkpoint") is None:
                k["resume_from_checkpoint"] = last
                ctx.resumed.append(Path(last).name)
                ctx.say(f"resuming from {Path(last).name}")
            result = super().train(*a, **k)
            if self.wg_guard.fired:
                raise TimeLimitReached(self.wg_guard.fired)
            return result

    Resumable.__name__ = Resumable.__qualname__ = cls.__name__
    return Resumable


@contextlib.contextmanager
def trainer_patches(module, trainer_name, config_name, ctx, save_every=None):
    """The resumable trainer in `module`; under WG_FORCE_CPU (tests only) its config also gets
    use_cpu=True, which TRL's default bf16 needs off a GPU. Device only, not the recipe."""
    import functools

    with contextlib.ExitStack() as stack:
        stack.enter_context(patched(module, trainer_name, resumable(getattr(module, trainer_name), ctx, save_every)))
        if os.environ.get("WG_FORCE_CPU") == "1":
            stack.enter_context(patched(module, config_name, functools.partial(getattr(module, config_name), use_cpu=True)))
        yield


def per_device_batch(ctx):
    """run_v2.sh: 4 per pass on the 141 GB H200, 2 on an 80 GB card. Gradient accumulation keeps
    the effective batch at 32, so this changes speed, not results."""
    if ctx.a.batch:
        return ctx.a.batch
    import torch

    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 120e9:
        return 4
    return 2


def gen_batch(ctx):
    if ctx.a.gen_batch:
        return ctx.a.gen_batch
    import torch

    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 120e9:
        return 48
    return 32


def log_numbers(trainer):
    """The trainer's log history (losses, rates, steps: numbers only)."""
    return [{k: v for k, v in e.items() if isinstance(v, (int, float))} for e in trainer.state.log_history]


def device_info():
    import torch

    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return {"gpu": p.name, "gpu_gb": round(p.total_memory / 1e9, 1),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
    return {"gpu": None}


# ----------------------------------------------------------------------------- sampling


def sample_file(ctx, common, generate, model, tok, rows, out, seed):
    """generate.main's output rows for `rows`, sampled with generate.sample (the 7B SPIN answers
    came from vLLM through vllm_sample.py with the same temperature, top-p and length; vLLM has no
    top-k, so top_k=0 turns off the top-k of 50 transformers would add). Longest prompts first, so
    running out of memory shows at once; saved every chunk, so a rerun continues."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    done = {r["i"]: r for r in wglib.read_jsonl(partial)} if partial.exists() else {}
    prompts = [r["prompt"] for r in rows]
    lengths = [len(generate.prompt_ids(tok, p)) for p in prompts]
    todo = [i for i in sorted(range(len(rows)), key=lambda i: -lengths[i]) if i not in done]
    batch = gen_batch(ctx)
    t0, n0 = time.time(), len(done)
    import torch

    with open(partial, "a") as f, patched(generate, "SAMPLING", {**generate.SAMPLING, "top_k": 0}):
        for c in range(0, len(todo), 4 * batch):
            if ctx.past_deadline():
                raise TimeLimitReached(f"time limit while sampling {out.name}; {len(done)} of {len(rows)} saved")
            idx = todo[c:c + 4 * batch]
            torch.manual_seed(seed + idx[0])
            answers = generate.sample(model, tok, [prompts[i] for i in idx], 1, batch=batch)
            for i, pairs in zip(idx, answers, strict=True):
                rec = {"i": i, "samples": [a for a, _ in pairs], "finished": [e for _, e in pairs]}
                done[i] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            ctx.checkpoint()
    seconds = time.time() - t0
    wglib.write_jsonl(out, [
        {"id": common.prompt_key(r["prompt"]), "class_id": r["class_id"], "source": r["source"],
         "los": r.get("los", []), "prompt": r["prompt"], "real": r["completion"][0]["content"],
         "variant": "watson", "samples": done[i]["samples"], "finished": done[i]["finished"]}
        for i, r in enumerate(rows)])
    partial.unlink(missing_ok=True)
    flags = [f for i in range(len(rows)) for f in done[i]["finished"]]
    return {"prompts": len(rows), "finished_share": sum(flags) / max(1, len(flags)),
            "sampled_now": len(rows) - n0, "seconds": round(seconds, 1),
            "seconds_per_prompt": round(seconds / max(1, len(rows) - n0), 3)}


# ----------------------------------------------------------------------------- steps


SMOKE_CLASSMATES_VAL = 256  # a smoke run evaluates on fewer classmates' rows; the estimate scales up


def b_data(ctx) -> tuple[Path, dict]:
    """Variant B's data folder, laid out the way Brady-GPT's common.sft_rows("B", ...) reads it:
    sft/{split}.jsonl = Watson's rows (train repeated 3x by sft_rows), sft_classmates/{split}.jsonl
    = the classmates' rows (x1), for train and for validation. Built once; refuses to change under
    a run that has started."""
    d = ctx.run / "data_B"
    src = ctx.root / "data" / "classmates"
    plan = {f"sft/{s}.jsonl": ctx.data / "sft" / f"{s}.jsonl" for s in ("train", "val", "test")}
    plan["sft_classmates/train.jsonl"] = src / "train.jsonl"
    plan["sft_classmates/val.jsonl"] = src / "val.jsonl"
    missing = [str(p) for p in plan.values() if not p.exists()]
    if missing:
        raise SystemExit(f"variant B needs {', '.join(missing)}: push the classmates' rows (push.sh sends them)")
    val_cap = SMOKE_CLASSMATES_VAL if ctx.a.smoke else None
    rows = {k: wglib.read_jsonl(p) for k, p in plan.items()}
    if ctx.a.classmates_val == "none":
        rows["sft_classmates/val.jsonl"] = []
    elif val_cap:
        rows["sft_classmates/val.jsonl"] = rows["sft_classmates/val.jsonl"][:val_cap]
    for k, rs in rows.items():
        tag = wglib.TAG_CLASSMATE if k.startswith("sft_classmates") else wglib.TAG_WATSON
        if any(r["prompt"][0]["content"].partition("\n")[0] != tag for r in rs):
            raise SystemExit(f"{k}: a row without the tag {tag!r}")
    held_out = {r["class_id"] for k in ("sft/val.jsonl", "sft/test.jsonl") for r in rows[k]}
    leak = {r["class_id"] for k in ("sft_classmates/train.jsonl", "sft_classmates/val.jsonl") for r in rows[k]} & held_out
    if leak:
        raise SystemExit(f"{len(leak)} of Watson's validation or test classes are among the classmates' rows")
    counts = {k: len(v) for k, v in rows.items()}
    marker = d / "counts.json"
    if marker.exists():
        if json.loads(marker.read_text()) != counts:
            raise SystemExit(f"{d} was built from other files; remove {ctx.run} to start this run again")
        return d, counts
    for k, rs in rows.items():
        wglib.write_jsonl(d / k, rs)
    wglib.save_json(marker, counts, indent=1)
    return d, counts


def mixture(common, variant, data):
    """What common.sft_rows feeds the trainer, counted: train and validation rows by speaker."""
    tr, va = common.sft_rows(variant, "train", data), common.sft_rows(variant, "val", data)
    tag = lambda r: r["prompt"][0]["content"].partition("\n")[0]  # noqa: E731
    return {"train_rows": len(tr), "val_rows": len(va),
            "train_rows_watson_tag": sum(tag(r) == wglib.TAG_WATSON for r in tr),
            "train_rows_classmate_tag": sum(tag(r) == wglib.TAG_CLASSMATE for r in tr),
            "val_rows_watson_tag": sum(tag(r) == wglib.TAG_WATSON for r in va),
            "val_rows_classmate_tag": sum(tag(r) == wglib.TAG_CLASSMATE for r in va)}


def step_sft(ctx, bg):
    import train_sft

    out = ctx.run / "sft"
    batch = per_device_batch(ctx)
    data = ctx.data
    built = {}
    if ctx.a.variant == "B":
        data, built = b_data(ctx)
    mix = mixture(bg["common"], ctx.a.variant, data)
    argv = ["--variant", ctx.a.variant, "--data", data, "--out", out, "--lr", SFT_LR, "--batch", batch,
            "--no-checkpointing"]
    if ctx.a.max_steps:
        argv += ["--max-steps", ctx.a.max_steps]
    argv += ctx.a.sft_args.split()
    t0 = time.time()
    with trainer_patches(train_sft, "SFTTrainer", "SFTConfig", ctx):
        call_main(train_sft.main, "train_sft.py", argv)
    trainer = ctx.trainers[-1]
    logs = log_numbers(trainer)
    wglib.save_json(out / "log_history.json", logs)
    n_train = len(wglib.read_jsonl(ctx.data / "sft" / "train.jsonl"))
    full_val = mix["val_rows_watson_tag"]
    if ctx.a.variant == "B" and ctx.a.classmates_val != "none":
        full_val += len(wglib.read_jsonl(ctx.root / "data" / "classmates" / "val.jsonl"))
    return {"variant": ctx.a.variant, "mixture": mix, "data_B_rows": built, "per_device_batch": batch,
            **rates(ctx, trainer, logs), "train_rows": n_train, "val_rows_this_run": mix["val_rows"],
            "val_rows_full_run": full_val,
            "planned_steps_full_run": math.ceil(mix["train_rows"] / EFFECTIVE_BATCH),
            "seconds": round(time.time() - t0, 1), "tokens_seen": trainer.state.num_input_tokens_seen or 0,
            "eval_loss": [(e.get("step"), e["eval_loss"]) for e in logs if "eval_loss" in e],
            "best_checkpoint": Path(trainer.state.best_model_checkpoint).name if trainer.state.best_model_checkpoint else None,
            "_prune": [str(out)]}


def rates(ctx, trainer, logs):
    """Steps done in this call and seconds per optimizer step (for the full-run estimate)."""
    end = next((e for e in reversed(logs) if "train_runtime" in e), {})
    start = int(ctx.resumed[-1].rsplit("-", 1)[1]) if ctx.resumed else 0
    here = trainer.state.global_step - start
    runtime = end.get("train_runtime")
    evals, n_evals = 0.0, 0  # evaluations inside this call's training loop (a smoke run's last one is large)
    for e in logs:
        if "train_runtime" in e:
            break
        if "eval_runtime" in e and e.get("step", 0) > start:
            evals += e["eval_runtime"]
            n_evals += 1
    return {"steps": trainer.state.global_step, "steps_this_call": here, "resumed_from": list(ctx.resumed),
            "train_runtime_this_call": runtime, "eval_seconds_this_call": round(evals, 1),
            "seconds_per_eval": round(evals / n_evals, 1) if n_evals else None,
            "train_loss": end.get("train_loss"),
            "seconds_per_step": round((runtime - evals) / here, 3) if runtime and here > 0 else None}


VOICE_N, VOICE_GATE = 300, 0.8  # voice_score.py: --n 300 answers per side, AUC_GATE


def voice_check(ctx, common, model, tok):
    """Variant B only, as run_v2.sh did after SFT-B: does the tag contrast tell his real validation
    turns from classmates' validation answers? voice_score.py --validate val, with Watson's tag in
    place of Brady's: its with_tag() accepts only Brady's and the classmate tag, so the prompts are
    retagged here and its mean_logprobs() does the scoring, unchanged. Reported, never blocking."""
    path = ctx.run / "spin" / "voice.json"
    if path.exists():
        return json.loads(path.read_text())
    import random

    import numpy as np
    import voice_score
    from sklearn.metrics import roc_auc_score

    n = min(VOICE_N, ctx.a.limit) if ctx.a.limit else VOICE_N
    rng = random.Random(0)
    mine = [r for r in common.read_jsonl(ctx.data / "sft" / "val.jsonl") if r["source"] == "class_turn"]
    theirs = common.read_jsonl(ctx.run / "data_B" / "sft_classmates" / "val.jsonl")
    if not theirs:
        return {"skipped": "no classmates' validation rows (--classmates-val none)"}
    mine, theirs = (rng.sample(x, min(n, len(x))) for x in (mine, theirs))  # voice_score.py's draw
    pairs = [(r["prompt"], r["completion"][0]["content"]) for r in mine + theirs]
    tagged = lambda tag: [([{"role": "user", "content": wglib.retag(p[0]["content"], tag)}], a) for p, a in pairs]  # noqa: E731
    scores = [w - c for w, c in zip(voice_score.mean_logprobs(model, tok, tagged(wglib.TAG_WATSON)),
                                    voice_score.mean_logprobs(model, tok, tagged(wglib.TAG_CLASSMATE)), strict=True)]
    auc = float(roc_auc_score([1] * len(mine) + [0] * len(theirs), scores))
    res = {"auc": auc, "n": [len(mine), len(theirs)], "verdict": "PASS" if auc >= VOICE_GATE else "FAIL",
           "suggested_voice_gate": float(np.percentile(scores[:len(mine)], 10))}
    wglib.save_json(path, res, indent=1)
    ctx.say(f"voice score AUC on real val answers ({len(mine)} his vs {len(theirs)} classmates'): {auc:.3f} {res['verdict']}")
    return res


def step_spin(ctx, bg):
    common, generate = bg["common"], bg["generate"]
    model = common.load_model(ctx.run / "sft", merge_last=True).eval()
    tok = common.load_tokenizer()
    lim = ctx.a.limit or None
    res = {}
    if ctx.a.variant == "B":
        res["voice_check"] = voice_check(ctx, common, model, tok)
    # SPIN pairs come from his own train prompts only, in both variants: Brady-GPT's B sampled
    # data/sft/train.jsonl (generate.py reads no classmates' rows), 2,950 asks -> 2,445 pairs
    train = common.read_jsonl(ctx.data / "sft" / "train.jsonl")[:lim]
    val = common.read_jsonl(ctx.data / "sft" / "val.jsonl")[:lim]
    res["train"] = sample_file(ctx, common, generate, model, tok, train, ctx.run / "spin" / "train.jsonl", seed=0)
    res["val"] = sample_file(ctx, common, generate, model, tok, val, ctx.run / "spin" / "val.jsonl", seed=10_000)
    del model
    return res


def checks(ctx, bg, train_file, val_file):
    import eval_drift
    import eval_memorization

    mem, mem_out = quietly(eval_memorization.main, train_file, val_file)
    drift, drift_out = quietly(eval_drift.main, val_file)
    return {"memorization": "PASS" if mem == 0 else "FAIL", "drift": "PASS" if drift == 0 else "FAIL",
            "printed": (mem_out + drift_out).strip().splitlines()}


def step_check_sft(ctx, bg):
    return checks(ctx, bg, ctx.run / "spin" / "train.jsonl", ctx.run / "spin" / "val.jsonl")


def step_dpo(ctx, bg):
    import train_dpo

    out = ctx.run / "dpo"
    argv = ["--variant", ctx.a.variant, "--spin", ctx.run / "spin" / "train.jsonl", "--sft", ctx.run / "sft",
            "--out", out, "--lr", DPO_LR, *DPO_FLAGS]
    if ctx.a.dpo_max_steps:
        argv += ["--max-steps", ctx.a.dpo_max_steps]
    argv += ctx.a.dpo_args.split()
    _, printed = quietly(train_dpo.spin_pairs, wglib.read_jsonl(ctx.run / "spin" / "train.jsonl"))
    t0 = time.time()
    with trainer_patches(train_dpo, "DPOTrainer", "DPOConfig", ctx, save_every=DPO_SAVE_EVERY):
        call_main(train_dpo.main, "train_dpo.py", argv)
    trainer = ctx.trainers[-1]
    logs = log_numbers(trainer)
    wglib.save_json(out / "log_history.json", logs)
    n_pairs = int(printed.split("SPIN: ")[1].split(" ")[0]) if "SPIN: " in printed else None
    return {"pairs_printed": printed.strip(), "pairs": n_pairs, **rates(ctx, trainer, logs),
            "seconds": round(time.time() - t0, 1), "_prune": [str(out)]}


def step_merge(ctx, bg):
    import merge_model

    out = ctx.run / "merged"
    t0 = time.time()
    call_main(merge_model.main, "merge_model.py", [ctx.run / "sft", ctx.run / "dpo", "--out", out])
    gb = sum(p.stat().st_size for p in out.glob("*.safetensors")) / 1e9
    return {"seconds": round(time.time() - t0, 1), "safetensors_gb": round(gb, 2)}


def step_check_dpo(ctx, bg):
    common, generate = bg["common"], bg["generate"]
    merged = ctx.run / "merged"
    model = (common.load_model(name=str(merged)) if common.is_merged(merged)
             else common.load_model(ctx.run / "sft", ctx.run / "dpo", merge_last=True)).eval()
    tok = common.load_tokenizer()
    lim = min(CHECK_LIMIT, ctx.a.limit) if ctx.a.limit else CHECK_LIMIT
    train = common.read_jsonl(ctx.data / "sft" / "train.jsonl")[:lim]
    val = common.read_jsonl(ctx.data / "sft" / "val.jsonl")[:lim]
    tr, va = ctx.run / "checks" / "train-final.jsonl", ctx.run / "checks" / "val-final.jsonl"
    res = {"train": sample_file(ctx, common, generate, model, tok, train, tr, seed=20_000),
           "val": sample_file(ctx, common, generate, model, tok, val, va, seed=30_000)}
    del model
    free_memory(ctx)
    return {**res, **checks(ctx, bg, tr, va)}


def _plain(v):
    v = getattr(v, "value", v)
    if isinstance(v, (list, tuple, set)):
        return sorted(map(str, v)) if isinstance(v, set) else [_plain(x) for x in v]
    return v


def compare_args(mine, theirs, keys):
    diff = {}
    for k in keys:
        a, b = _plain(getattr(mine, k, None)), _plain(getattr(theirs, k, None))
        if a != b:
            diff[k] = [a, b]
    a = mine.per_device_train_batch_size * mine.gradient_accumulation_steps
    b = theirs.per_device_train_batch_size * theirs.gradient_accumulation_steps
    if a != b:
        diff["effective_batch"] = [a, b]
    return diff


def compare_lora(mine, theirs):
    a, b = json.loads(Path(mine).read_text()), json.loads(Path(theirs).read_text())
    diff = {}
    for k in LORA_KEYS:
        x, y = a.get(k), b.get(k)
        if isinstance(x, list) or isinstance(y, list):
            x, y = sorted(x or []), sorted(y or [])
        if x != y:
            diff[k] = [x, y]
    return diff


def recipe_check(watson_sft, watson_dpo, brady_sft, brady_dpo):
    """Watson's saved arguments against Brady-GPT's, field by field. Empty dicts = the same recipe."""
    import torch

    load = lambda p: torch.load(Path(p) / "training_args.bin", weights_only=False)  # noqa: E731
    res = {}
    if (Path(watson_sft) / "training_args.bin").exists():
        res["sft_arguments"] = compare_args(load(watson_sft), load(brady_sft), SFT_KEYS)
        res["sft_lora"] = compare_lora(Path(watson_sft) / "adapter_config.json", Path(brady_sft) / "adapter_config.json")
    if watson_dpo and (Path(watson_dpo) / "training_args.bin").exists():
        res["dpo_arguments"] = compare_args(load(watson_dpo), load(brady_dpo), DPO_KEYS)
        res["dpo_lora"] = compare_lora(Path(watson_dpo) / "adapter_config.json", Path(brady_dpo) / "adapter_config.json")
    return res


def step_recipe(ctx, bg):
    res = recipe_check(ctx.run / "sft", ctx.run / "dpo", ctx.adapters / "sft-B", ctx.adapters / "dpobest-B")
    differs = {k: v for k, v in res.items() if v}
    if differs:
        ctx.say(f"!! recipe differs from Brady-GPT's in: {json.dumps(differs, default=str)}")
    else:
        ctx.say("recipe: every compared setting equals Brady-GPT's")
    return res


STEP_FNS = {"sft": step_sft, "spin": step_spin, "check_sft": step_check_sft, "dpo": step_dpo,
            "merge": step_merge, "check_dpo": step_check_dpo, "recipe": step_recipe}


def estimate(ctx, summary):
    """Full-run minutes on this GPU, from what this run measured: a smoke run's main output.
    Training only (model loading and evaluation add a few minutes per step)."""
    est = {}
    n_train = len(wglib.read_jsonl(ctx.data / "sft" / "train.jsonl"))
    n_val = len(wglib.read_jsonl(ctx.data / "sft" / "val.jsonl"))
    sft, spin, dpo = (summary.get(k) or {} for k in ("sft", "spin", "dpo"))
    if sft.get("seconds_per_step"):
        steps = sft.get("planned_steps_full_run") or math.ceil(MY_REPEATS * n_train / EFFECTIVE_BATCH)
        evals = steps // 50 + 2  # every 50 steps, at the end, and train_sft.py's own evaluate()
        per_eval = (sft.get("seconds_per_eval") or 0) * sft.get("val_rows_full_run", 1) / max(1, sft.get("val_rows_this_run", 1))
        est["sft"] = round((sft["seconds_per_step"] * steps + per_eval * evals) / 60, 1)
    per_prompt = (spin.get("train") or {}).get("seconds_per_prompt")
    if per_prompt:
        est["spin"] = round(per_prompt * (n_train + n_val) / 60, 1)
        est["check_dpo_sampling"] = round(per_prompt * (min(CHECK_LIMIT, n_train) + min(CHECK_LIMIT, n_val)) / 60, 1)
    if dpo.get("seconds_per_step") and dpo.get("pairs") and (spin.get("train") or {}).get("prompts"):
        pairs = dpo["pairs"] / spin["train"]["prompts"] * n_train  # the smoke run's share of usable pairs
        est["dpo"] = round(dpo["seconds_per_step"] * math.ceil(pairs / 16) / 60, 1)  # train_dpo: 2 x 8 per step
    return est


# ----------------------------------------------------------------------------- run


SMOKE = {"max_steps": 4, "dpo_max_steps": 3, "limit": 64}
SMOKE_STEPS = "sft,spin,check_sft,dpo,recipe"  # no merge: 15 GB written for nothing


def apply_smoke(a):
    """--smoke: a few steps of everything that trains, to measure speed and memory."""
    if a.smoke:
        for k, v in SMOKE.items():
            setattr(a, k, getattr(a, k) or v)
    a.steps = a.steps or (SMOKE_STEPS if a.smoke else ",".join(STEPS))
    return a


def run(a, on_checkpoint=None) -> dict:
    apply_smoke(a)
    a.base = wglib.resolve_base(a.base)
    ctx = Ctx(a, on_checkpoint)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # run_v2.sh
    common = wglib.import_brady_gpt(ctx.code, a.base)
    import generate  # noqa: F401  (Brady-GPT's, from the code folder)

    bg = {"common": common, "generate": sys.modules["generate"]}
    summary_path = ctx.run / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if summary.get("variant", a.variant) != a.variant:
        raise SystemExit(f"run {a.run} was started as variant {summary['variant']}: not continuing it as {a.variant}")
    summary["variant"] = a.variant
    summary.setdefault("settings", {})[time.strftime("%Y-%m-%d %H:%M:%S")] = {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    steps = [s.strip() for s in a.steps.split(",") if s.strip()]
    unknown = [s for s in steps if s not in STEP_FNS]
    if unknown:
        raise SystemExit(f"unknown steps {unknown}; known: {', '.join(STEPS)}")
    stopped = None
    for step in steps:
        if ctx.done_file(step).exists():
            ctx.say(f"{step}: done earlier, skipped")
            summary[step] = json.loads(ctx.done_file(step).read_text())
            continue
        if ctx.past_deadline():
            stopped = f"time limit reached before {step}; rerun to continue"
            break
        ctx.say(f"{step}: start")
        ctx.resumed.clear()
        t_step = time.time()
        try:
            res = STEP_FNS[step](ctx, bg)
            res.setdefault("seconds", round(time.time() - t_step, 1))
        except TimeLimitReached as e:
            stopped = f"{step}: {e}; rerun to continue"
            ctx.checkpoint()
            break
        finally:
            free_memory(ctx)
        prune = res.pop("_prune", [])
        res = {**res, **device_info(), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        wglib.save_json(ctx.done_file(step), res, indent=1, default=str)
        summary[step] = res
        wglib.save_json(summary_path, summary, indent=1, default=str)
        for folder in prune:  # only once the step is marked done: a rerun before this resumes from them
            prune_checkpoints(folder)
        ctx.checkpoint()
        ctx.say(f"{step}: done in {res.get('seconds', '?')} s")
    summary["estimate_full_run_minutes"] = estimate(ctx, summary)
    summary["status"] = stopped or "finished"
    wglib.save_json(summary_path, summary, indent=1, default=str)
    ctx.checkpoint()
    ctx.say(summary["status"])
    return {"status": summary["status"], "estimate_full_run_minutes": summary["estimate_full_run_minutes"],
            **{s: summary.get(s) for s in steps if s in summary}}


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="the working folder (~/p3w on the pod; layout in wglib.py)")
    ap.add_argument("--run", default="watson")
    ap.add_argument("--base", help="base model folder (default: the pinned snapshot in the Hugging Face cache)")
    ap.add_argument("--data", help="default ROOT/data/watson")
    ap.add_argument("--code", help="default ROOT/code/brady-gpt")
    ap.add_argument("--steps", help=f"comma-separated, default all: {','.join(STEPS)}")
    ap.add_argument("--variant", choices=["A", "B"], default="A",
                    help="A: his turns x3 (Brady-GPT's variant A). B: his turns x3 plus the classmates' "
                         "turns x1 under their own tag (Brady-GPT as trained); needs ROOT/data/classmates")
    ap.add_argument("--classmates-val", choices=["keep", "none"], default="keep",
                    help="B: validate on his val turns plus the classmates' (keep, as Brady-GPT's B did) or his only")
    ap.add_argument("--smoke", action="store_true",
                    help=f"4 SFT steps, 3 DPO steps, 64 prompts sampled (B: {SMOKE_CLASSMATES_VAL} classmates' "
                         f"val rows); steps {SMOKE_STEPS}")
    ap.add_argument("--minutes", type=float, default=0, help="stop cleanly after this long (0: no limit)")
    ap.add_argument("--max-steps", type=int, default=0, help="SFT optimizer steps (smoke runs)")
    ap.add_argument("--dpo-max-steps", type=int, default=0, help="DPO optimizer steps (smoke runs)")
    ap.add_argument("--limit", type=int, default=0, help="prompts sampled per split (smoke runs)")
    ap.add_argument("--batch", type=int, default=0, help="SFT rows per pass (default: 4 on >= 120 GB, else 2)")
    ap.add_argument("--gen-batch", type=int, default=0, help="prompts per sampling batch (default 32, 48 on >= 120 GB)")
    ap.add_argument("--stop-after-steps", type=int, default=0, help="tests: stop a training step after N steps")
    ap.add_argument("--sft-args", default="", help="extra train_sft.py options (tests only; the recipe check sees them)")
    ap.add_argument("--dpo-args", default="", help="extra train_dpo.py options (tests only)")
    return ap


def main(argv=None):
    res = run(parser().parse_args(argv))
    print(json.dumps({"status": res["status"], "estimate_full_run_minutes": res["estimate_full_run_minutes"]}))
    return 0 if res["status"] == "finished" else 3


if __name__ == "__main__":
    sys.exit(main())
