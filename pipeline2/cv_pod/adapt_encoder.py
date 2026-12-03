"""Adapt a sentence encoder to the class transcripts, with no hand-raise label anywhere.

    adapt_encoder.py --fold K --out encoders/fold_K        # train on the classes outside outer fold K
    adapt_encoder.py --fold all --out encoders/all_classes # every class (transductive)

Pairs: consecutive frames of the same class, (frame i, frame i+1), from the masked, normalised
frames table; both frames need at least --min-words words and different text. Loss: multiple
negatives ranking loss written out (cosine similarity x 20 against every other next-frame in the
batch, cross-entropy on the true one), AdamW, linear warm-up then linear decay, one pass, bf16
autocast, short max length. Held-out classes (outer fold K; for `all`, fold 0, which was then
trained on) give the curves: the same loss on a fixed held-out sample every --eval-every steps,
and next-frame retrieval (the true next frame among 1,000 candidates) before and after.

Writes the encoder in sentence-transformers format and `adaptation.json` beside it
(aggregates only: no text).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

SCALE = 20.0


def make_pairs(frames: pd.DataFrame, min_words: int) -> pd.DataFrame:
    f = frames.sort_values(["class_id", "f_idx"]).reset_index(drop=True)
    txt = f["text_norm"].fillna("").astype(str)
    ok = (f["n_words"].to_numpy() >= min_words) & (txt.str.len().to_numpy() > 0)
    same = f["class_id"].to_numpy()[:-1] == f["class_id"].to_numpy()[1:]
    keep = same & ok[:-1] & ok[1:] & (txt.to_numpy()[:-1] != txt.to_numpy()[1:])
    i = np.flatnonzero(keep)
    return pd.DataFrame({"class_id": f["class_id"].to_numpy()[i], "a": txt.to_numpy()[i], "b": txt.to_numpy()[i + 1]})


def embed(model, texts, max_len: int, grad: bool):
    feats = model.tokenize(list(texts))
    feats = {k: v[:, :max_len].to(model.device) for k, v in feats.items() if hasattr(v, "to")}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(feats)["sentence_embedding"]
    return F.normalize(out.float(), dim=-1) if grad else F.normalize(out.float(), dim=-1).detach()


def mnr_loss(ea, eb):
    return F.cross_entropy(ea @ eb.T * SCALE, torch.arange(len(ea), device=ea.device))


@torch.no_grad()
def heldout_loss(model, pairs: pd.DataFrame, batch: int, max_len: int) -> float:
    model.eval()
    tot, n = 0.0, 0
    for s in range(0, len(pairs) - batch + 1, batch):
        p = pairs.iloc[s:s + batch]
        tot += float(mnr_loss(embed(model, p["a"], max_len, False), embed(model, p["b"], max_len, False))) * len(p)
        n += len(p)
    model.train()
    return tot / max(n, 1)


@torch.no_grad()
def retrieval(model, pairs: pd.DataFrame, n_sets: int, set_size: int, max_len: int) -> dict:
    """The true next frame among `set_size` candidates (the next frames of the other anchors)."""
    model.eval()
    top1, top10 = [], []
    for k in range(n_sets):
        p = pairs.iloc[k * set_size:(k + 1) * set_size]
        if len(p) < set_size:
            break
        ea = torch.cat([embed(model, p["a"].iloc[s:s + 250], max_len, False) for s in range(0, set_size, 250)])
        eb = torch.cat([embed(model, p["b"].iloc[s:s + 250], max_len, False) for s in range(0, set_size, 250)])
        sim = ea @ eb.T
        rank = (sim > sim.diag()[:, None]).sum(1)
        top1.append(float((rank == 0).float().mean()))
        top10.append(float((rank < 10).float().mean()))
    model.train()
    return {"sets": len(top1), "candidates": set_size, "top1": float(np.mean(top1)), "top10": float(np.mean(top10)),
            "top1_per_set": top1, "top10_per_set": top10}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--folds", type=Path, required=True, help="outer_folds.csv")
    ap.add_argument("--fold", required=True, help="0-4: train outside this outer fold; all: every class")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", default="BAAI/bge-large-en-v1.5")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--max-pairs", type=int, default=0, help="random subsample of the training pairs (0 = all)")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=156)
    ap.add_argument("--gpu-gb", type=float, default=0.0)
    o = ap.parse_args()

    if o.gpu_gb:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, o.gpu_gb * 2 ** 30 / total))
    torch.set_num_threads(int(os.environ.get("ONCUE_THREADS") or 4))     # a small, shared CPU quota
    torch.manual_seed(o.seed)

    frames = pd.read_parquet(o.frames, columns=["class_id", "f_idx", "text_norm", "n_words"])
    folds = pd.read_csv(o.folds).set_index("class_id")["outer_fold"]
    frames = frames[frames["class_id"].isin(folds.index)]          # the 446 scored classes only
    pairs = make_pairs(frames, o.min_words)
    held_fold = 0 if o.fold == "all" else int(o.fold)
    is_held = pairs["class_id"].map(folds).to_numpy() == held_fold
    held = pairs[is_held].sample(frac=1.0, random_state=o.seed).reset_index(drop=True)
    train = pairs if o.fold == "all" else pairs[~is_held]
    train = train.sample(frac=1.0, random_state=o.seed).reset_index(drop=True)
    n_all = len(train)
    if o.max_pairs and len(train) > o.max_pairs:
        train = train.iloc[:o.max_pairs]
    steps = len(train) // o.batch
    print(f"pairs: {len(pairs):,} in {pairs['class_id'].nunique()} classes; training on {len(train):,} of {n_all:,} "
          f"from {train['class_id'].nunique()} classes; held-out fold {held_fold}: {len(held):,} pairs in "
          f"{held['class_id'].nunique()} classes; {steps} steps of {o.batch}", flush=True)

    model = SentenceTransformer(o.base, device="cuda")
    base_len = model.max_seq_length
    model.max_seq_length = o.max_len
    model.train()
    eval_pairs = held.iloc[:o.batch * 16]                          # a fixed held-out sample for the loss
    ret_pairs = held.iloc[o.batch * 16:]                           # disjoint from it, for retrieval
    before = retrieval(model, ret_pairs, 5, 1000, o.max_len)
    curve = [{"step": 0, "train_loss": None, "heldout_loss": heldout_loss(model, eval_pairs, o.batch, o.max_len)}]
    print(f"before: retrieval top-1 {before['top1']:.3f}, top-10 {before['top10']:.3f}; held-out loss {curve[0]['heldout_loss']:.4f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=o.lr, weight_decay=0.01)
    warm = max(1, int(o.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    t0, run = time.time(), []
    for s in range(steps):
        p = train.iloc[s * o.batch:(s + 1) * o.batch]
        loss = mnr_loss(embed(model, p["a"], o.max_len, True), embed(model, p["b"], o.max_len, True))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run.append(float(loss))
        if (s + 1) % o.eval_every == 0 or s + 1 == steps:
            row = {"step": s + 1, "train_loss": float(np.mean(run)),
                   "heldout_loss": heldout_loss(model, eval_pairs, o.batch, o.max_len)}
            curve.append(row)
            run = []
            print(f"step {s + 1}/{steps}: train {row['train_loss']:.4f}, held-out {row['heldout_loss']:.4f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    train_s = time.time() - t0
    after = retrieval(model, ret_pairs, 5, 1000, o.max_len)
    print(f"after: retrieval top-1 {after['top1']:.3f}, top-10 {after['top10']:.3f}", flush=True)

    model.eval()
    model.max_seq_length = base_len        # at use time long texts (pre-class answers) are read whole, as by the base model
    o.out.mkdir(parents=True, exist_ok=True)
    model.save(str(o.out))
    seen = sorted(int(c) for c in train["class_id"].unique())
    (o.out / "adaptation.json").write_text(json.dumps({
        "base": o.base, "fold": o.fold, "protocol": "transductive: every class" if o.fold == "all"
        else f"strict: trained without the classes of outer fold {o.fold}",
        "settings": {"loss": "multiple negatives ranking (in-batch), cosine x 20", "lr": o.lr, "batch": o.batch,
                     "max_length_tokens": o.max_len, "min_words_per_frame": o.min_words, "epochs": 1,
                     "warmup_share": o.warmup, "weight_decay": 0.01, "precision": "bf16 autocast",
                     "optimizer": "AdamW", "seed": o.seed, "max_pairs": o.max_pairs},
        "pairs_available": int(n_all), "pairs_trained_on": int(len(train)), "steps": int(steps),
        "classes_trained_on": len(seen), "heldout_fold": held_fold,
        "heldout_classes": int(held["class_id"].nunique()), "heldout_pairs": int(len(held)),
        "heldout_was_trained_on": o.fold == "all",
        "train_seconds": train_s, "loss_curve": curve,
        "retrieval_before": before, "retrieval_after": after,
        "class_ids_trained_on": seen}, indent=1))
    print(f"saved {o.out} ({train_s:.0f} s of training)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
