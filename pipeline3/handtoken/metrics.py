"""Scores for a hand-raise model. Same definitions as Pipeline 1 (`oncue.flex`).

AP within a session (AP_w): the average precision of each class on its own, averaged over
classes with weights equal to their number of positive moments. Classes with no positive
moment do not count. Random scores give about the share of positive moments.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def ap_within(y, p, groups) -> float:
    y, p, groups = np.asarray(y), np.asarray(p, float), np.asarray(groups)
    num = den = 0.0
    for g in np.unique(groups):
        m = groups == g
        k = float(y[m].sum())
        if k > 0:
            num += average_precision_score(y[m], p[m]) * k
            den += k
    return num / den if den else float("nan")


def ap_pooled(y, p) -> float:
    y = np.asarray(y)
    return float(average_precision_score(y, p)) if y.sum() > 0 else float("nan")


def summary(y, p, groups) -> dict:
    y = np.asarray(y)
    return {"ap_w": ap_within(y, p, groups), "ap": ap_pooled(y, p), "n": int(len(y)),
            "n_pos": int(y.sum()), "n_classes": int(len(np.unique(groups))),
            "base_rate": float(y.mean()) if len(y) else float("nan")}


def paired_bootstrap(y, groups, preds: dict, ref: str, *, B: int = 2000, seed: int = 156) -> dict:
    """Resample whole classes B times; every model is scored on the same resamples.

    Returns per model its AP_w, a 95% interval, and (for models other than `ref`) the
    difference `model - ref` with its interval and the share of resamples where it is > 0.
    """
    y, groups = np.asarray(y), np.asarray(groups)
    classes = np.unique(groups)
    idx = {c: np.flatnonzero(groups == c) for c in classes}
    pos = np.array([y[idx[c]].sum() for c in classes], float)
    per = {m: np.array([average_precision_score(y[idx[c]], np.asarray(p)[idx[c]])
                        if pos[i] > 0 else 0.0 for i, c in enumerate(classes)])
           for m, p in preds.items()}
    rng = np.random.default_rng(seed)
    draws = {m: np.empty(B) for m in preds}
    for b in range(B):
        pick = rng.integers(0, len(classes), len(classes))
        w = pos[pick]
        for m in preds:
            draws[m][b] = (per[m][pick] * w).sum() / w.sum() if w.sum() else np.nan
    out = {}
    for m in preds:
        lo, hi = np.nanquantile(draws[m], [0.025, 0.975])
        out[m] = {"ap_w": float((per[m] * pos).sum() / pos.sum()), "low": float(lo),
                  "high": float(hi)}
        if m != ref:
            d = draws[m] - draws[ref]
            lo, hi = np.nanquantile(d, [0.025, 0.975])
            out[m]["minus_ref"] = {"mean": float(np.nanmean(d)), "low": float(lo),
                                   "high": float(hi), "share_above_0": float((d > 0).mean())}
    return out
