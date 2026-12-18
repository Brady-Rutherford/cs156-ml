"""The hand token against Pipeline 1's models, on the same moments. Runs on the Mac.

    .venv/bin/python -m handtoken.evaluate --run private/runs/fold0        (from pipeline3/)

Reads the scores the GPU job wrote (`scores_test.parquet`, `scores_val.parquet`) and Pipeline
2's saved out-of-fold scores of Pipeline 1's models for the same fold. Both sets were made by
models trained on the other four folds. The table and the intervals come from Pipeline 2's
own report code (`pipeline2/cv_handraise.subset_metrics`), so the numbers are comparable line
for line: AP within a session, a 95% interval from resampling whole classes, and the warning
counts at a threshold that says "yes" as often as the truth does.

Models compared:
  mlp_tcn_lr   Pipeline 1's final model (the reference); mlp, tcn, gbt are its parts
  hand         the hand token: sigmoid of its own output row
  now          the language model's probability that the next token is the hand marker
  hand+p1      a logistic regression on [hand, mlp_tcn_lr], cross-fitted by class inside the
               test fold (each class is combined by a regression that never saw it)

Writes aggregates only (no text, no per-moment rows) to --out.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "pipeline1", REPO / "pipeline2"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

P1_OOF = REPO / "pipeline1/data/results/cv5/pod/bge-large/oof_scores.parquet"
P1_MODELS = ("mlp_tcn_lr", "mlp", "tcn", "gbt")
KEYS = ["class_id", "t_s"]


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def joined(scores: pd.DataFrame, oof: pd.DataFrame, class_ids) -> pd.DataFrame:
    """Pipeline 1's rows for `class_ids` with the hand token's scores beside them. Fails
    unless both hold exactly those classes, the same moments and the same labels."""
    want = {int(c) for c in class_ids}
    s = scores[scores["counted"]]
    assert set(s["class_id"].unique()) == want, "the scores file holds other classes"
    o = oof[oof["class_id"].isin(want)]
    assert set(o["class_id"].unique()) == want, "Pipeline 1 has no scores for some classes"
    m = o.merge(s[KEYS + ["y", "z", "lp_now"]], on=KEYS, how="outer", validate="one_to_one",
                suffixes=("", "_ht"), indicator=True)
    assert (m["_merge"] == "both").all(), "the two models were scored on different moments"
    assert (m["y"] == m["y_ht"]).all(), "labels differ"
    return m.drop(columns=["_merge", "y_ht"]).sort_values(KEYS).reset_index(drop=True)


def cross_fit(df: pd.DataFrame, cols: list[str], *, folds: int = 5, C: float = 1.0, seed: int = 156
              ) -> tuple[np.ndarray, np.ndarray]:
    """(score, threshold) per row from a logistic regression fitted on the other classes."""
    from oncue import baselines
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = df[cols].to_numpy(float), df["y"].to_numpy(int)
    classes = np.sort(df["class_id"].unique())
    rng = np.random.default_rng(seed)
    part = dict(zip(rng.permutation(classes), np.arange(len(classes)) % folds))
    f = df["class_id"].map(part).to_numpy()
    p, tau = np.full(len(df), np.nan), np.full(len(df), np.nan)
    for k in range(folds):
        tr, te = f != k, f == k
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
        lr.fit(X[tr], y[tr])
        p[te] = lr.predict_proba(X[te])[:, 1]
        tau[te] = baselines.tau_like_truth(y[tr], lr.predict_proba(X[tr])[:, 1])
    return p, tau


def run(run_dir: Path, data: Path, p1_oof: Path = P1_OOF, B: int = 2000,
        tables: Path | None = None) -> dict:
    import cv_handraise as p2
    from oncue import baselines, flex, metrics as p1metrics

    run_dir = Path(run_dir)
    split = json.loads((Path(data) / "split.json").read_text())
    oof = pd.read_parquet(p1_oof)
    test = joined(pd.read_parquet(run_dir / "scores_test.parquet"), oof, split["test"])
    val = joined(pd.read_parquet(run_dir / "scores_val.parquet"), oof, split["val"])
    assert (test["outer_fold"] == split["fold"]).all(), "test classes are not that fold"
    for name in ("hand", "now"):
        col = "z" if name == "hand" else "lp_now"
        test[f"p_{name}"] = test[col]
        test[f"tau_{name}"] = baselines.tau_like_truth(val["y"].to_numpy(), val[col].to_numpy())
    test["x_p1"] = _logit(test[f"p_{flex.FINAL}"])
    test["p_hand+p1"], test["tau_hand+p1"] = cross_fit(test, ["z", "x_p1"])
    models = [*P1_MODELS, "hand", "now", "hand+p1"]
    raises = baselines.onsets(Path(tables or REPO / "pipeline1/data/tables"),
                              test["class_id"].unique())
    res = p2.subset_metrics(test, models, raises, B)
    res["fold"] = int(split["fold"])
    res["reference"] = flex.FINAL
    y, cid = test["y"].to_numpy(), test["class_id"].to_numpy()
    ref = p1metrics.ap_within(y, test[f"p_{flex.FINAL}"].to_numpy(), cid)
    for m in ("hand", "now", "hand+p1"):       # observed difference, beside the bootstrap one
        res["models"][m]["this_minus_final_AP_w_observed"] = float(
            p1metrics.ap_within(y, test[f"p_{m}"].to_numpy(), cid) - ref)
    res["validation"] = {"sessions": int(val["class_id"].nunique()), "moments": int(len(val)),
                         "positives": int(val["y"].sum())}
    cfg = run_dir / "config.json"
    if cfg.exists():
        res["run_config"] = json.loads(cfg.read_text())
    res["table"] = p2._table(res)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("private/data/handtoken"),
                    help="the encoded folder (for split.json)")
    ap.add_argument("--p1", type=Path, default=P1_OOF)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args(argv)
    res = run(a.run, a.data, a.p1, a.B)
    out = a.out or a.run / "evaluation.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"fold {res['fold']}: {res['sessions']} sessions, {res['moments']:,} moments, "
          f"{res['positives']:,} positive; random AP_w {res['random_AP_w']:.3f}")
    print(res["table"])
    for m in ("hand", "now", "hand+p1"):
        d = res["models"][m]["final_minus_this_AP_w"]
        obs = res["models"][m]["this_minus_final_AP_w_observed"]
        print(f"{m} minus Pipeline 1's final model, AP_w: {obs:+.4f} "
              f"(95% from resampling classes: {-d[2]:+.4f} to {-d[1]:+.4f}); "
              f"Pipeline 1 better in {100 * res['models'][m]['final_better_in']:.0f}% of resamples")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
