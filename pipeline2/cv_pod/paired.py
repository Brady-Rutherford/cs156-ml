"""Paired AP_w difference between two cross-validation runs on the same classes and folds.

    paired.py A/oof_scores.parquet B/oof_scores.parquet [--model mlp_tcn_lr] [--B 2000]

Prints and returns, for all classes, the old test classes and old validation + test:
AP_w(A) - AP_w(B) with a 95% interval from resampling sessions (both runs on the same resamples).
AP_w = sum_c K_c AP_c / sum_c K_c over classes with a positive moment (K_c = positive moments).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

SUBSETS = {"all classes (out-of-fold)": None, "old test classes": ("test",),
           "old validation + test classes": ("validation", "test")}


def per_class(oof: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    for cid, g in oof.groupby("class_id", sort=True):
        y = g["y"].to_numpy()
        k = int(y.sum())
        rows.append((cid, k, average_precision_score(y, g[col].to_numpy()) if k else 0.0))
    return pd.DataFrame(rows, columns=["class_id", "k", "ap"]).set_index("class_id")


def paired(a: pd.DataFrame, b: pd.DataFrame, model: str, B: int = 2000, seed: int = 156) -> dict:
    key = ["class_id", "t_s"]
    a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
    assert (a[key].to_numpy() == b[key].to_numpy()).all() and (a["y"].to_numpy() == b["y"].to_numpy()).all()
    assert (a["outer_fold"].to_numpy() == b["outer_fold"].to_numpy()).all(), "different outer folds"
    pa, pb = per_class(a, f"p_{model}"), per_class(b, f"p_{model}")
    split = a.drop_duplicates("class_id").set_index("class_id")["old_split"]
    out = {}
    for name, keep in SUBSETS.items():
        ids = pa.index if keep is None else pa.index[split.reindex(pa.index).isin(keep)]
        k, xa, xb = pa.loc[ids, "k"].to_numpy(float), pa.loc[ids, "ap"].to_numpy(), pb.loc[ids, "ap"].to_numpy()
        point = float((k * (xa - xb)).sum() / k.sum())
        rng = np.random.default_rng(seed)
        pick = rng.integers(0, len(ids), (B, len(ids)))
        w = k[pick]
        d = (w * (xa - xb)[pick]).sum(1) / w.sum(1)
        out[name] = {"AP_w": [point, float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
                     "sessions": int(len(ids)), "share_of_resamples_above_0": float((d > 0).mean()),
                     "AP_w_a": float((k * xa).sum() / k.sum()), "AP_w_b": float((k * xb).sum() / k.sum())}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--model", default="mlp_tcn_lr")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None)
    o = ap.parse_args()
    res = paired(pd.read_parquet(o.a), pd.read_parquet(o.b), o.model, o.B)
    for name, r in res.items():
        d, lo, hi = r["AP_w"]
        print(f"{name}: {r['AP_w_a']:.4f} - {r['AP_w_b']:.4f} = {d:+.4f} (95% {lo:+.4f} to {hi:+.4f}); "
              f"above 0 in {r['share_of_resamples_above_0']:.0%} of resamples; {r['sessions']} sessions")
    if o.out:
        o.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
