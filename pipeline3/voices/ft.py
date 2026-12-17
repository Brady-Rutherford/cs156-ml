"""Fine-tune VoxCPM2 on one person's voice with the official LoRA recipe, on the pod.

Why VoxCPM2: its LoRA fine-tuning is official and maintained (scripts/train_voxcpm_finetune.py
and conf/voxcpm_v2/voxcpm_finetune_lora.yaml at the pinned tag 2.0.3), Apache-2.0, ~20 GB of GPU
memory, saves resumable checkpoints and a validation loss, and its maintainers recommend LoRA on
target-accent samples for a consistent accent (VoxCPM issue #285); its default cloning mode
(prompt + transcript + reference) is the one documented to carry accent (issue #321).
Qwen3-TTS's single-speaker SFT has open label/alignment bugs (#371, #278, #399) and a report of
an African-English fine-tune still sounding American (#134); F5-TTS fine-tuning wants hours of
data (#910) and leaves non-commercial weights. See README.md.

    PY=~/p3v/envs/voxcpm/bin/python
    $PY -m voices.ft prepare --root ~/p3v --run r1 [--person brady] [--no-extra] [--steps 1500] [--ckpt-steps 200]
    $PY -m voices.ft train   --root ~/p3v --run r1        # resumes from ckpt/latest; stop with SIGINT (saves)
    $PY -m voices.ft synth   --root ~/p3v --run r1        # the accent set for every checkpoint not yet done
    $PY -m voices.ft table   --root ~/p3v --run r1        # results.csv / results.jsonl, one row per checkpoint
(pod/ft.sh runs these in a loop with a time limit and the checks in between.)

Run folder: ~/p3v/runs/ft/<person>/<run>/ with config.yaml, train.jsonl, val.jsonl, ckpt/
(step_XXXXXXX/, latest/, train.log, logs/), results.*. Audio per checkpoint goes to
~/p3v/out/voxcpm2-ft-<run>-s<step>/accent/ (AIGEN_* files, labelled like every other clone).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import runpy
import sys
import time

import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from voices import tts  # noqa: E402

TRAIN_SCRIPT = "vendor/voxcpm_train/train_voxcpm_finetune.py"     # fetched by setup_ft.sh at the pinned tag


def run_dir(root: Path, person: str, run: str) -> Path:
    return Path(root) / "runs" / "ft" / person / run


def ft_tag(run: str, step: int, person: str = "brady") -> str:
    """Output folder of a checkpoint's listening set. Brady's keep their first names; other people's
    carry the person, so run names may repeat across people."""
    return f"voxcpm2-ft-{'' if person == 'brady' else person + '-'}{run}-s{step:06d}"


def ft_suffix(person: str, run: str) -> str:
    """Suffix of the checks' summary files for a run (accent_summary<suffix>.json, summary<suffix>.json)."""
    return f"_ft_{run}" if person == "brady" else f"_ft_{person}_{run}"


# per person: the references each checkpoint's listening set is synthesised with (the first one
# decides the flags and the suggested checkpoint), and the checkpoints that get one (None: all)
DEFAULT_REFS = {"brady": "accent+long", "watson": "heyman,long"}
DEFAULT_EVAL_STEPS = {"brady": None, "watson": (0, 300, 450, 550, 650, 750)}


# --------------------------------------------------------------------------- prepare


def manifests(root: Path, person: str, use_extra: bool = True, ref_share: float = 0.4, seed: int = 0
              ) -> tuple[list[dict], list[dict], dict]:
    """(train rows, val rows, counts). Classroom clips keep their train/val split (whole classes);
    the person's own extra recordings go to train only, marked source=extra_ref. A ref_audio
    (another train clip of the same person) is attached to ref_share of the train rows, as the
    VoxCPM fine-tuning docs recommend (30-50%)."""
    root = Path(root)
    d = root / "data" / "ft" / person
    rows = tts.read_jsonl(d / "index.jsonl")
    train, val = [], []
    for r in rows:
        item = {"audio": str((d / r["file"]).resolve()), "text": r["text"].strip(), "duration": float(r["dur_s"]),
                "clip_id": r["clip_id"], "source": r.get("source", "classroom")}
        (val if r["split"] == "val" else train).append(item)
    n_extra = 0
    if use_extra:
        for r in tts.load_index(root):
            if r["split"] == "extra" and r["person"] == person and str(r.get("text", "")).strip():
                train.append({"audio": str(Path(r["path"]).resolve()), "text": r["text"].strip(),
                              "duration": float(r["dur_s"]), "clip_id": r["clip_id"], "source": "extra_ref"})
                n_extra += 1
    test_ids = {r["clip_id"] for r in tts.load_index(root, extra=False) if r["split"] == "heldout"}
    clash = test_ids & {r["clip_id"] for r in train + val}
    if clash:
        raise SystemExit(f"{len(clash)} test clips are in the fine-tuning data")
    rng = random.Random(seed)
    pool = [r["audio"] for r in train if r["source"] == "classroom"] or [r["audio"] for r in train]
    for r in train:
        if rng.random() < ref_share:
            other = rng.choice(pool)
            if other != r["audio"]:
                r["ref_audio"] = other
    counts = {"train_clips": len(train), "train_min": round(sum(r["duration"] for r in train) / 60, 1),
              "val_clips": len(val), "val_min": round(sum(r["duration"] for r in val) / 60, 1),
              "extra_clips_in_train": n_extra, "with_ref_audio": sum("ref_audio" in r for r in train)}
    return train, val, counts


def config(root: Path, rd: Path, steps: int, ckpt_steps: int, lr: float = 1e-4, batch: int = 2, accum: int = 8,
           rank: int = 32, valid_steps: int | None = None) -> dict:
    """The official LoRA yaml (conf/voxcpm_v2/voxcpm_finetune_lora.yaml @2.0.3) with our paths,
    our step count, a checkpoint every ckpt_steps and a validation every valid_steps (default:
    ckpt_steps)."""
    return {
        "pretrained_path": str((Path(root) / "models" / "voxcpm2").resolve()),
        "train_manifest": str(rd / "train.jsonl"), "val_manifest": str(rd / "val.jsonl"),
        "save_path": str(rd / "ckpt"), "tensorboard": str(rd / "ckpt" / "logs"),
        "sample_rate": 16000, "out_sample_rate": 48000,
        "batch_size": batch, "grad_accum_steps": accum, "num_workers": 4,
        "num_iters": steps, "max_steps": steps, "log_interval": 10,
        "valid_interval": valid_steps or ckpt_steps, "save_interval": ckpt_steps,
        "learning_rate": lr, "weight_decay": 0.01, "warmup_steps": 100,
        "max_batch_tokens": 8192, "max_grad_norm": 1.0,
        "lambdas": {"loss/diff": 1.0, "loss/stop": 1.0},
        "lora": {"enable_lm": True, "enable_dit": True, "enable_proj": False, "r": rank, "alpha": rank, "dropout": 0.0},
    }


def cmd_prepare(args) -> dict:
    rd = run_dir(args.root, args.person, args.run)
    if (rd / "ckpt" / "latest").exists() and not args.force:
        raise SystemExit(f"{rd} already has checkpoints: a new --run name, or --force to rewrite its data")
    rd.mkdir(parents=True, exist_ok=True)
    train, val, counts = manifests(args.root, args.person, not args.no_extra)
    tts.write_jsonl(rd / "train.jsonl", [{k: v for k, v in r.items() if k in ("audio", "text", "duration", "ref_audio")}
                                         for r in train])
    tts.write_jsonl(rd / "val.jsonl", [{k: v for k, v in r.items() if k in ("audio", "text", "duration")} for r in val])
    tts.write_jsonl(rd / "sources.jsonl", [{"clip_id": r["clip_id"], "source": r["source"]} for r in train])
    cfg = config(args.root, rd, args.steps, args.ckpt_steps, args.lr, rank=args.rank, valid_steps=args.valid_steps)
    (rd / "config.yaml").write_text(json.dumps(cfg, indent=1))           # JSON is valid YAML
    clips_per_epoch = max(1, counts["train_clips"])
    info = {**counts, "person": args.person, "steps": args.steps, "ckpt_steps": args.ckpt_steps,
            "valid_steps": args.valid_steps or args.ckpt_steps, "lr": args.lr, "rank": args.rank,
            "effective_batch": cfg["batch_size"] * cfg["grad_accum_steps"],
            "epochs": round(args.steps * cfg["batch_size"] * cfg["grad_accum_steps"] / clips_per_epoch, 1),
            "use_extra": not args.no_extra, "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    tts.write_json(rd / "prepared.json", info)
    return info


# --------------------------------------------------------------------------- train


def cmd_train(args) -> dict:
    """Run the official trainer on our config (it resumes from ckpt/latest by itself and saves a
    checkpoint on SIGINT/SIGTERM, which is how pod/ft.sh's time limit stops it)."""
    rd = run_dir(args.root, args.person, args.run)
    script = Path(args.root) / TRAIN_SCRIPT
    if not script.exists():
        raise SystemExit("training script missing: run pod/setup_ft.sh")
    gpu = tts.gpu_setup(args.max_gpu_gb)
    print(json.dumps({"gpu": gpu, "run": str(rd)}), flush=True)
    sys.argv = [str(script), "--config_path", str(rd / "config.yaml")]
    t0 = time.monotonic()
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as e:                       # the trainer exits after its signal-handler save
        if e.code not in (0, None):
            print(f"trainer exited with {e.code}", flush=True)
    return {"train_s": round(time.monotonic() - t0, 1), "gpu_peak_gb": tts.gpu_peak_gb(), "checkpoints": steps_done(rd)}


def steps_done(rd: Path) -> list[int]:
    # a checkpoint counts only when it is whole: the trainer can leave an empty folder when it is
    # interrupted while saving
    return sorted(int(p.name.split("_")[1]) for p in (rd / "ckpt").glob("step_*")
                  if p.is_dir() and (p / "lora_config.json").exists())


# --------------------------------------------------------------------------- synth per checkpoint


class LoRAVoxCPM2(tts.VoxCPM2):
    """VoxCPM2 with a LoRA checkpoint (the way scripts/test_voxcpm_lora_infer.py loads it)."""

    def __init__(self, root: Path, ckpt: Path, device: str = "cuda", variant: tts.Variant = tts.Variant()):
        from voxcpm import VoxCPM
        from voxcpm.model.voxcpm import LoRAConfig

        info = json.loads((ckpt / "lora_config.json").read_text())
        lcfg = LoRAConfig(**info["lora_config"]) if info.get("lora_config") else None
        kw = dict(load_denoiser=False, optimize=False, local_files_only=True, device=device,
                  lora_config=lcfg, lora_weights_path=str(ckpt))
        self.m = VoxCPM.from_pretrained(str(tts.model_path(root, "voxcpm2")), **tts._accepted(VoxCPM.from_pretrained, kw))
        self.sr = int(self.m.tts_model.sample_rate)
        self.mode = variant.mode
        self.gen = dict(cfg_value=variant.cfg if variant.cfg is not None else 2.0,
                        inference_timesteps=variant.steps or 10, normalize=False, denoise=False, retry_badcase=True)
        self._gen_fn = getattr(self.m, "_generate", self.m.generate)


def variants_for(args) -> list[str]:
    return [v for v in (args.variant or DEFAULT_REFS[args.person]).split(",") if v]


def eval_steps_for(args, steps: list[int]) -> list[int]:
    want = ([int(x) for x in args.eval_steps.split(",") if x.strip()] if args.eval_steps
            else DEFAULT_EVAL_STEPS[args.person])
    return [s for s in steps if want is None or s in want]


def cmd_synth(args) -> dict:
    """The person's listening set (5 held-out sentences + Brady's 3 vowel sentences or Watson's 3
    "hey man" lines) for every evaluated checkpoint, with each reference in --variant. Brady's
    newest checkpoint also gets the old default reference, so the reference's effect and the
    fine-tune's can be told apart."""
    rd = run_dir(args.root, args.person, args.run)
    root = Path(args.root)
    index = tts.load_index(root)
    gpu = {"device": "cpu"} if args.fake else tts.gpu_setup(args.max_gpu_gb)
    variants = variants_for(args)
    steps = eval_steps_for(args, steps_done(rd))
    jobs = [(s, v) for s in steps for v in variants]
    if args.person == "brady" and steps and "default" not in variants:
        jobs.append((steps[-1], "default"))
    done = []
    for step, vspec in jobs:
        variant = tts.parse_variant(vspec, "voxcpm2")
        refs = tts.build_refs(root, index, "voxcpm2", variant)
        tag = ft_tag(args.run, step, args.person) + ("" if variant.is_default else f"@{variant.name}")
        if (tts.out_dir(root, tag, "accent") / "manifest.jsonl").exists() and not args.force:
            continue
        t0 = time.monotonic()
        be = tts.Fake() if args.fake else LoRAVoxCPM2(root, rd / "ckpt" / f"step_{step:07d}", gpu.get("device", "cuda"), variant)
        be.tag = tag
        rows = tts.task_accent(be, root, refs, index, n=5, force=args.force, people=(args.person,))
        tts.write_json(tts.out_dir(root, tag, "accent") / "run.json",
                       {"run": args.run, "person": args.person, "step": step, "ckpt": f"step_{step:07d}",
                        "items": len(rows), "synth_s": round(time.monotonic() - t0, 1), "gpu_peak_gb": tts.gpu_peak_gb(),
                        "refs": {p: list(r.clip_ids) for p, r in refs.items()}})
        done.append(f"{step}:{vspec}")
        del be
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
    if done:                                         # tells ft.sh that the checks have something new
        (rd / ".synth_new").write_text("\n".join(done))
    return {"synthesised": done}


# --------------------------------------------------------------------------- results table

_STEP = re.compile(r"\bstep[\s:=]+(\d+)", re.I)
_NUM = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"


def losses(rd: Path) -> dict[str, dict[int, float]]:
    """{"train": {step: loss/total}, "val": {step: loss/total}} from TensorBoard event files if
    tensorboard is installed, else from train.log lines that name a step and loss/total."""
    out: dict[str, dict[int, float]] = {"train": {}, "val": {}}
    logs = rd / "ckpt" / "logs"
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        for ev in sorted(logs.rglob("events.out.tfevents*")):
            acc = EventAccumulator(str(ev.parent))
            acc.Reload()
            for tagname in acc.Tags().get("scalars", []):
                if "loss/total" in tagname or tagname.endswith("total"):
                    split = "val" if "val" in tagname else "train"
                    for e in acc.Scalars(tagname):
                        out[split][int(e.step)] = float(e.value)
        if out["train"] or out["val"]:
            return out
    except Exception:  # noqa: BLE001 - fall back to the text log
        pass
    log = rd / "ckpt" / "train.log"
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            m, v = _STEP.search(line), re.search(r"loss/total[^\d-]*" + _NUM, line)
            if m and v:
                out["val" if re.search(r"\bval", line, re.I) else "train"][int(m.group(1))] = float(v.group(1))
    return out


def _near(series: dict[int, float], step: int, window: int = 50) -> float | None:
    """Mean of the logged values within `window` steps before `step` (train loss is noisy)."""
    v = [x for s, x in series.items() if step - window <= s <= step]
    return round(sum(v) / len(v), 4) if v else None


def voicing_summary(folder: Path, real: dict | None) -> dict:
    """Whisper / breathiness measures over one checkpoint's listening set (debate.py's rules, with
    the person's real-clip thresholds): mean voiced share, median HNR, the longest
    active-but-unvoiced run, and how many clips the hard whisper rules reject."""
    from voices import audio, debate

    files = sorted(folder.glob("AIGEN_*.wav")) if folder.exists() else []
    if not files:
        return {}
    v = [audio.voicing(*audio.read_wav(f)) for f in files]
    flagged = sum(bool([r for r in debate.breath_reasons(x, real, 0.0, 0.0, False) if "quiet" not in r]) for x in v) \
        if real else None
    hnr = [x["hnr_db"] for x in v if x["hnr_db"] == x["hnr_db"]]
    return {"voiced_share": round(float(np.mean([x["voiced_share"] for x in v])), 4),
            "hnr_db": round(float(np.median(hnr)), 2) if hnr else None,
            "unvoiced_run_max_s": round(float(max(x["unvoiced_run_max_s"] for x in v)), 3),
            "whisper_flagged": flagged}


def table(root: Path, person: str, run: str, wer_real: float | None = None, wer_margin: float = 0.05,
          primary: str = "accent+long", refs: list[str] | None = None, eval_steps: list[int] | None = None
          ) -> list[dict]:
    """One row per synthesised checkpoint: losses; accent relative to his own real profile (JS
    divergence of the mean posterior from his real classroom clips, the Indian / US / British
    drift, the accent-embedding margin, the share of clones whose nearest real clip is his);
    similarity; WER. Flags (never acted on): validation loss above its best for two checkpoints
    running; WER above the real clips' WER + wer_margin; accent JS 0.05 above its best. The
    suggested checkpoint is the unflagged one with the lowest accent JS."""
    rd = run_dir(root, person, run)
    d = Path(root) / "out" / "checks"
    sfx = ft_suffix(person, run)
    acc = json.loads((d / f"accent_summary{sfx}.json").read_text()) if (d / f"accent_summary{sfx}.json").exists() else {}
    sco = json.loads((d / f"summary{sfx}.json").read_text()) if (d / f"summary{sfx}.json").exists() else {}
    real = None
    if (rd / "real_stats.json").exists():
        real = json.loads((rd / "real_stats.json").read_text()).get(person)
    else:
        try:
            from voices import debate
            rs = debate.real_stats(Path(root))
            tts.write_json(rd / "real_stats.json", rs)
            real = rs.get(person)
        except Exception:  # noqa: BLE001 - no real clips here: the voicing flags are left out
            real = None
    refs = refs or [primary]
    extra = ["default"] if person == "brady" and "default" not in refs else []
    if wer_real is None:
        wer_real = ((json.loads((d / "refs.json").read_text()) if (d / "refs.json").exists() else {})
                    .get("asr_real_heldout") or {}).get(person)
    L = losses(rd)
    rows = []
    for step in steps_done(rd):
        if eval_steps is not None and step not in eval_steps:
            continue
        for ref in refs + extra:
            tag = ft_tag(run, step, person) + ("" if ref == "default" else f"@{ref}")
            a = next((g for g in acc.get("generated", []) if g["tag"] == tag and g["task"] == "accent" and g["person"] == person), {})
            s = next((t for t in sco.get("table", []) if t["model"] == tag and t["task"] == "accent" and t["person"] == person), {})
            if not a and not s and ref in extra:
                continue                                   # the old reference is synthesised for a few checkpoints only
            vs = voicing_summary(tts.out_dir(root, tag, "accent"), real)
            rows.append({
                "step": step, "ref": ref, "train_loss": _near(L["train"], step), "val_loss": L["val"].get(step),
                "accent_js": a.get("js_matched", a.get("js_to_real")), "indian_drift": a.get("indian_drift"),
                "us_drift": a.get("us_drift"), "british_drift": a.get("british_drift"),
                "emb_margin": a.get("emb_margin"), "emb_margin_real": a.get("emb_margin_real"),
                "nn_same": a.get("nn_same"), **{f"p_{k}": v for k, v in (a.get("groups") or {}).items()},
                "sim_heldout": s.get("wavlm_large_sv.sim_heldout"), "sim_same": s.get("wavlm_large_sv.sim_same"),
                "wer": s.get("wer"), "wer_real": wer_real, **vs})
    best_val, worse, best_js = math.inf, 0, math.inf
    for r in rows:
        if r["ref"] != primary:                        # flags and the suggestion follow the working reference
            r["flags"], r["suggested"] = "", False
            continue
        flags = []
        if r["val_loss"] is not None:
            if r["val_loss"] < best_val - 1e-6:
                best_val, worse = r["val_loss"], 0
            else:
                worse += 1
                if worse >= 2:
                    flags.append("val loss above its best for 2 checkpoints")
        if r["wer"] is not None and wer_real is not None and r["wer"] > wer_real + wer_margin:
            flags.append(f"WER above the real clips' {wer_real:.3f} + {wer_margin}")
        if r["accent_js"] is not None:
            best_js = min(best_js, r["accent_js"])
            if r["accent_js"] > best_js + 0.05:
                flags.append("accent moved 0.05 further from the real profile than its best (JS)")
        if r.get("whisper_flagged"):
            flags.append(f"{r['whisper_flagged']} whispered/breathy clip(s)")
        r["flags"] = "; ".join(flags)
    good = [r for r in rows if r["ref"] == primary and not r["flags"] and r["accent_js"] is not None]
    for r in rows:
        r.setdefault("suggested", False)
    if good:
        best = min(good, key=lambda r: (r["accent_js"], -(r["emb_margin"] or 0.0), r["wer"] or 1.0))
        for r in rows:
            r["suggested"] = r is best
    tts.write_jsonl(rd / "results.jsonl", rows)
    if rows:
        with open(rd / "results.csv", "w", newline="") as f:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    return rows


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["prepare", "train", "synth", "table"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--person", default="brady", choices=list(tts.PEOPLE))
    ap.add_argument("--run", default="r1")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--ckpt-steps", type=int, default=200)
    ap.add_argument("--valid-steps", type=int, default=None, help="validation every this many steps (default: ckpt-steps)")
    ap.add_argument("--eval-steps", default="", help="checkpoints that get a listening set (default per person)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--no-extra", action="store_true", help="leave the person's own extra recordings out")
    ap.add_argument("--variant", default=None,
                    help="references for the listening sets, comma-separated (default: brady accent+long, "
                         "watson heyman,long); Brady's newest checkpoint also gets the default")
    ap.add_argument("--max-gpu-gb", type=float, default=32.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fake", action="store_true", help="synth: the fake backend (plumbing tests, no model)")
    args = ap.parse_args(argv)
    args.root = args.root.expanduser()
    if args.command == "prepare":
        res = cmd_prepare(args)
    elif args.command == "train":
        res = cmd_train(args)
    elif args.command == "synth":
        res = cmd_synth(args)
    else:
        refs = variants_for(args)
        es = [int(x) for x in args.eval_steps.split(",") if x.strip()] if args.eval_steps else DEFAULT_EVAL_STEPS[args.person]
        rows = table(args.root, args.person, args.run, primary=refs[0], refs=refs,
                     eval_steps=list(es) if es is not None else None)
        res = {"rows": rows}
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
