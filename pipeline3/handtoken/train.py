"""Train the hand token (and LoRA) on the encoded classes. Runs on the GPU box.

    python -m handtoken.train --data DIR --out DIR [--window 4096 --epochs 2 ...]

Resumable: `state.pt` in --out holds everything needed to continue after an interruption.
Validation classes are scored every --eval-every steps; the best AP within a session keeps
`best.pt`. `log.jsonl` has one line per log step and per evaluation (for the learning curves).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import metrics
from .chunks import Corpus
from .model import HandLM, LossCfg, ModelCfg, build, check_split, to_device


@dataclass
class TrainCfg:
    data: str = ""
    out: str = ""
    window: int = 4096
    batch: int = 2                    # windows per forward pass
    accum: int = 4                    # passes per optimiser step (effective batch 8)
    epochs: float = 2.0
    lr: float = 1e-4                  # LoRA, as Brady-GPT's fine-tuning
    head_lr: float = 1e-3             # the hand row starts at zero and has few weights
    warmup: float = 0.03
    clip: float = 1.0
    eval_every: int = 100             # optimiser steps
    eval_batch: int = 4
    val_classes: int = 0              # 0 = all validation classes at every evaluation
    log_every: int = 10
    max_steps: int = 0                # > 0 stops early (smoke tests)
    max_minutes: float = 0.0          # > 0: stop cleanly after this long (a cost guard)
    stop_after: int = 0               # > 0: stop cleanly after this many steps of this call
    seed: int = 0


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


@torch.no_grad()
def evaluate(model: HandLM, corpus: Corpus, pad_id: int, device, batch: int = 4) -> dict:
    """Validation scores: AP within a session for the hand row and for the inline marker."""
    was = model.training
    model.eval()
    cls, y, cnt, z, now = [], [], [], [], []
    for b in corpus.batches(batch, pad_id):
        with autocast(device):
            s = model.score(to_device(b, device))
        cls.append(b["dec_class"]), y.append(b["dec_y"]), cnt.append(b["dec_counted"])
        z.append(s["z"]), now.append(s["lp_now"])
    model.train(was)
    cls, y, cnt, z, now = map(np.concatenate, (cls, y, cnt, z, now))
    c = cnt.astype(bool)
    out = {"hand": metrics.summary(y[c], z[c], cls[c]),
           "now": metrics.summary(y[c], now[c], cls[c])}
    out["frame"] = {"class_id": cls, "y": y, "counted": c, "z": z, "lp_now": now}
    return out


def _schedule(step: int, total: int, warm: int) -> float:
    if step < warm:
        return (step + 1) / max(warm, 1)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(total - warm, 1))))


def run(cfg: TrainCfg, mcfg: ModelCfg, lcfg: LossCfg, *, on_checkpoint=None, device=None) -> dict:
    data, out = Path(cfg.data), Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data / "meta.json").read_text())
    split = json.loads((data / "split.json").read_text())
    device = device or pick_device()
    pad = meta["markers"]["pad"]
    train = Corpus(data, split["train"], cfg.window)
    val_ids = split["val"][: cfg.val_classes] if cfg.val_classes else split["val"]
    val = Corpus(data, val_ids, cfg.window)
    n_pos = sum(int((a["dec_y"][a["dec_counted"]] == 1).sum()) for a in train.arrays.values())
    n_cnt = sum(int(a["dec_counted"].sum()) for a in train.arrays.values())
    prior = max(n_pos, 1) / max(n_cnt, 2)

    torch.manual_seed(cfg.seed)
    model = build(mcfg, meta["markers"]["hand_first"], prior, device)
    # the code reads the body and the output layer separately: confirm that equals the model
    probe = torch.as_tensor(next(iter(train.arrays.values()))["ids"][:64][None].astype("int64"),
                            device=device)
    model.eval()
    with autocast(device):
        gap = check_split(model.lm, probe)
    assert gap < 0.5, f"body + output layer differs from the model's own logits by {gap}"
    model.train()
    head = list(model.hand.parameters())
    lora = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("hand.")]
    groups = [{"params": head, "lr": cfg.head_lr}]
    if lora:
        groups.append({"params": lora, "lr": cfg.lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    per_epoch = math.ceil(len(train) / cfg.batch)                     # forward passes
    total = math.ceil(cfg.epochs * per_epoch / cfg.accum)
    if cfg.max_steps:
        total = min(total, cfg.max_steps)
    warm = int(cfg.warmup * total)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _schedule(s, total, warm))

    st = {"step": 0, "passes": 0, "best": -1.0, "best_step": 0, "seconds": 0.0, "tokens": 0}
    state_file = out / "state.pt"
    if state_file.exists():
        saved = torch.load(state_file, map_location="cpu", weights_only=False)
        model.load_trainable(saved["trainable"])
        opt.load_state_dict(saved["opt"]), sched.load_state_dict(saved["sched"])
        st = saved["st"]
        print(f"resumed at step {st['step']} of {total}", flush=True)
    (out / "config.json").write_text(json.dumps(
        {"train": asdict(cfg), "model": asdict(mcfg), "loss": asdict(lcfg), "prior": prior,
         "n_train_classes": len(split["train"]), "n_val_classes": len(val_ids),
         "windows": len(train), "tokens_per_epoch": train.n_tokens(), "total_steps": total,
         "trainable": int(sum(p.numel() for p in head + lora)),
         "trainable_lora": int(sum(p.numel() for p in lora)), "split_gap": gap}, indent=1))
    log = (out / "log.jsonl").open("a")

    def say(row: dict) -> None:
        row = {"time": time.strftime("%H:%M:%S"), **row}
        log.write(json.dumps(row) + "\n"), log.flush()
        print(json.dumps(row), flush=True)

    def save(tag: str | None = None) -> None:
        tmp = out / "state.tmp"
        torch.save({"trainable": model.trainable_state(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "st": st}, tmp)
        tmp.replace(state_file)
        if tag:
            shutil.copyfile(state_file, out / f"{tag}.tmp")
            (out / f"{tag}.tmp").replace(out / f"{tag}.pt")
        if on_checkpoint:
            on_checkpoint()

    def check() -> None:
        if st.get("checked") == st["step"] and (out / "best.pt").exists():
            return                                         # this step was already evaluated
        st["checked"] = st["step"]
        ev = evaluate(model, val, pad, device, cfg.eval_batch)
        ap = ev["hand"]["ap_w"]
        better = ap > st["best"]
        if better:
            st["best"], st["best_step"] = float(ap), st["step"]
        say({"eval": st["step"], "val_ap_w_hand": ap, "val_ap_w_now": ev["now"]["ap_w"],
             "val_base_rate": ev["hand"]["base_rate"], "val_pos": ev["hand"]["n_pos"],
             "best": st["best"], "best_step": st["best_step"]})
        save("best" if better else None)

    agg = {"loss": 0.0, "lm": 0.0, "hand": 0.0, "lm_me": 0.0, "n_me": 0, "n": 0}
    t_last = t_run = time.time()
    tok_last, step_0 = st["tokens"], st["step"]
    stopped = ""
    opt.zero_grad(set_to_none=True)
    while st["step"] < total and not stopped:
        epoch, at = divmod(st["passes"], per_epoch)
        order = np.random.default_rng(cfg.seed + epoch).permutation(len(train))
        todo = order[at * cfg.batch:]
        for b in train.batches(cfg.batch, pad, todo):
            with autocast(device):
                res = model.loss(to_device(b, device), lcfg)
            (res["loss"] / cfg.accum).backward()
            st["passes"] += 1
            st["tokens"] += int(b["mask"].sum())
            agg["loss"] += res["loss"].item(); agg["lm"] += res["lm"].item()
            agg["hand"] += res["hand"].item(); agg["n"] += 1
            if res["lm_me"] is not None:
                agg["lm_me"] += float(res["lm_me"]); agg["n_me"] += 1
            if st["passes"] % cfg.accum:
                continue
            torch.nn.utils.clip_grad_norm_(head + lora, cfg.clip)
            opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
            st["step"] += 1
            if st["step"] % cfg.log_every == 0 or st["step"] == total:
                dt = time.time() - t_last
                st["seconds"] += dt
                rate = (st["tokens"] - tok_last) / max(dt, 1e-9)
                t_last, tok_last = time.time(), st["tokens"]
                left = (total - st["step"]) * cfg.accum * cfg.batch * cfg.window / max(rate, 1)
                say({"step": st["step"], "of": total, "loss": agg["loss"] / agg["n"],
                     "lm": agg["lm"] / agg["n"], "hand": agg["hand"] / agg["n"],
                     "lm_me": agg["lm_me"] / agg["n_me"] if agg["n_me"] else None,
                     "lr": sched.get_last_lr()[-1], "tok_per_s": round(rate),
                     "minutes_so_far": round(st["seconds"] / 60, 1),
                     "minutes_left_est": round(left / 60, 1),
                     "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)
                     if device.type == "cuda" else None})
                agg = {k: 0 if k in ("n", "n_me") else 0.0 for k in agg}
            if st["step"] % cfg.eval_every == 0 and st["step"] < total:
                check()
                t_last = time.time()
            if st["step"] >= total:
                break
            if cfg.max_minutes and (time.time() - t_run) / 60 > cfg.max_minutes:
                stopped = f"time limit of {cfg.max_minutes:g} min reached; rerun to continue"
                break
            if cfg.stop_after and st["step"] - step_0 >= cfg.stop_after:
                stopped = f"stopped after {cfg.stop_after} steps as asked; rerun to continue"
                break
    check()
    log.close()
    return {"steps": st["step"], "of": total, "best_val_ap_w": st["best"],
            "best_step": st["best_step"], "train_minutes": round(st["seconds"] / 60, 1),
            "stopped": stopped or "finished", "out": str(out)}


def add_args(ap: argparse.ArgumentParser) -> None:
    for name, default in asdict(TrainCfg()).items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default)
    m = ModelCfg()
    ap.add_argument("--base", default=m.base)
    ap.add_argument("--revision", default="", help="pin the base model to a Hugging Face revision")
    ap.add_argument("--lora-r", type=int, default=m.lora_r, help="0 = frozen model, hand row only")
    ap.add_argument("--head-layer", type=int, default=m.head_layer)
    ap.add_argument("--dtype", default=m.dtype)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--train-all", action="store_true", help="tiny from-scratch models only")
    lo = LossCfg()
    ap.add_argument("--lam-hand", type=float, default=lo.lam_hand)
    ap.add_argument("--lam-lm", type=float, default=lo.lam_lm)
    ap.add_argument("--pos-weight", type=float, default=lo.pos_weight)
    ap.add_argument("--lm-weights", type=float, nargs=6, default=list(lo.lm_weights),
                    metavar=("STRUCT", "PROF", "STUDENT", "ME", "PAUSE", "HAND"))


def configs(args) -> tuple[TrainCfg, ModelCfg, LossCfg]:
    t = TrainCfg(**{k: getattr(args, k) for k in asdict(TrainCfg())})
    m = ModelCfg(base=args.base, lora_r=args.lora_r, head_layer=args.head_layer,
                 dtype=args.dtype, grad_ckpt=not args.no_grad_ckpt, train_all=args.train_all,
                 extra={"revision": args.revision} if args.revision else {})
    lo = LossCfg(lm_weights=tuple(args.lm_weights), lam_hand=args.lam_hand, lam_lm=args.lam_lm,
                 pos_weight=args.pos_weight)
    return t, m, lo


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_args(ap)
    res = run(*configs(ap.parse_args(argv)))
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
