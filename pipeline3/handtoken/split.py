"""Which classes train, validate and test the hand token.

    python -m handtoken.split --data DIR [--fold 0] [--val 36]

The test classes are one of Pipeline 2's five outer folds (whole classes, stratified by
course). Pipeline 1's models were already scored on that fold by copies trained on the other
four, so both models see the same training classes and are scored on the same moments.
The validation classes are a seeded draw from the four training folds, spread over courses;
they pick the checkpoint and nothing else.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 156


def make(manifest: pd.DataFrame, fold: int = 0, n_val: int = 36, seed: int = SEED) -> dict:
    m = manifest.sort_values("class_id")
    assert m["outer_fold"].notna().all(), "every class needs an outer fold"
    test = m[m["outer_fold"] == fold]
    rest = m[m["outer_fold"] != fold]
    rng = np.random.default_rng(seed + fold)
    # round-robin over courses so the validation classes cover them
    by = {c: list(rng.permutation(g["class_id"].to_numpy())) for c, g in rest.groupby("course_code")}
    val, order = [], sorted(by)
    while len(val) < min(n_val, len(rest) - 1):
        for c in order:
            if by[c] and len(val) < n_val:
                val.append(int(by[c].pop()))
    train = sorted(int(c) for c in set(rest["class_id"]) - set(val))
    return {"fold": int(fold), "seed": int(seed), "train": train, "val": sorted(val),
            "test": sorted(int(c) for c in test["class_id"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--val", type=int, default=36)
    a = ap.parse_args(argv)
    man = pd.read_parquet(a.data / "manifest.parquet")
    s = make(man, a.fold, a.val)
    assert not (set(s["train"]) & set(s["val"])) and not (set(s["train"]) & set(s["test"]))
    assert not (set(s["val"]) & set(s["test"]))
    (a.data / "split.json").write_text(json.dumps(s))
    pos = man.set_index("class_id")["n_pos"]
    print(json.dumps({k: {"classes": len(s[k]), "positive_moments": int(pos.loc[s[k]].sum())}
                      for k in ("train", "val", "test")} | {"fold": a.fold}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
