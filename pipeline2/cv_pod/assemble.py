"""On the Mac, after the pull: write the two result files the notebook reads.

    .venv/bin/python pipeline2/cv_pod/assemble.py

Reads  pipeline1/data/results/cv5/pod/<tag>/{metrics.json, oof_scores.parquet}  (pulled from the pod:
       bge-small, bge-large, bge-large-adapted), pod/encoders/<name>/adaptation.json, and the Mac's
       own stage-1 run in pipeline1/data/results/cv5/bge-small/.
Writes pipeline2/results/cv_handraise.json and pipeline2/results/encoder_adaptation.json
       (aggregates only).

`cv_handraise.json`:
  "bge-small", "bge-large", "bge-large-adapted": one metrics block each, all three built on the pod
      from the same masked tables with the same code, folds and settings. The naive models (TFIDF,
      QT, R) read no embedding; their rows come from the Mac run on the same classes and folds.
  "bge-large minus bge-small", "bge-large-adapted minus bge-large",
  "bge-large-adapted minus bge-small": {"AP_w": [difference, low, high]} for the final model on
      all classes out of fold (session bootstrap, both runs on the same resamples), plus the same
      for the old test and old validation + test classes, and the other models.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired import paired  # noqa: E402

CV = REPO / "pipeline1" / "data" / "results" / "cv5"
POD = CV / "pod"
OUT = REPO / "pipeline2" / "results"
ALL = "all classes (out-of-fold)"
SUBSETS = (ALL, "old test classes", "old validation + test classes")
FLEX = ("mlp_tcn_lr", "tcn", "mlp", "gbt")
NAIVE = ("TFIDF", "QT", "R")


def load(tag: str, root: Path = POD):
    d = root / tag
    if not (d / "metrics.json").exists():
        return None, None
    return json.loads((d / "metrics.json").read_text()), pd.read_parquet(d / "oof_scores.parquet")


def diff_block(a, b, note: str) -> dict:
    final = paired(a, b, "mlp_tcn_lr")
    block = {"AP_w": final[ALL]["AP_w"], "share_of_resamples_above_0": final[ALL]["share_of_resamples_above_0"],
             "sessions": final[ALL]["sessions"], "model": "mlp_tcn_lr", "resamples": 2000, "note": note}
    for name in SUBSETS[1:]:
        block[name] = {"AP_w": final[name]["AP_w"], "sessions": final[name]["sessions"],
                       "share_of_resamples_above_0": final[name]["share_of_resamples_above_0"]}
    block["other models"] = {m: {name: paired(a, b, m)[name]["AP_w"] for name in SUBSETS} for m in FLEX[1:]}
    return block


def fold0_check(ref_oof: pd.DataFrame) -> dict | None:
    """Outer fold 0's classes scored twice by fold-0 models: features from the strict fold-0
    encoder (never saw those classes) and from the transductive one (read their text)."""
    import pickle

    import numpy as np
    from sklearn.metrics import average_precision_score

    files = {"strict": POD / "bge-large-adapted-strict" / "fold_0.pkl",
             "transductive": POD / "bge-large-adapted" / "fold_0.pkl",
             "bge-large": POD / "bge-large" / "fold_0.pkl", "bge-small": POD / "bge-small" / "fold_0.pkl"}
    if not (files["strict"].exists() and files["transductive"].exists()):
        return None
    res = {k: pickle.loads(f.read_bytes()) for k, f in files.items() if f.exists()}
    rows = res["strict"]["rows"]
    for r in res.values():
        assert (r["rows"] == rows).all()
    sub = ref_oof.sort_values(["class_id", "t_s"]).reset_index(drop=True).iloc[rows]
    assert (sub["outer_fold"] == 0).all()
    y, cid = sub["y"].to_numpy(), sub["class_id"].to_numpy()
    ids = np.unique(cid)
    k = np.array([y[cid == c].sum() for c in ids], float)

    def per_class(p):
        return np.array([average_precision_score(y[cid == c], p[cid == c]) if kk else 0.0 for c, kk in zip(ids, k)])

    out = {"sessions": int(len(ids)), "positives": int(y.sum()), "resamples": 2000,
           "what": "outer fold 0's classes, scored by the fold-0 hand-raise models (trained on the other four folds)"}
    rng = np.random.default_rng(156)
    pick = rng.integers(0, len(ids), (2000, len(ids)))
    w = k[pick]
    for model in FLEX:
        ap = {name: per_class(r["held"][model]) for name, r in res.items()}
        block = {name: {"AP_w": float((k * a).sum() / k.sum()),
                        "AP_w_ci": [float(x) for x in np.quantile((w * a[pick]).sum(1) / w.sum(1), [0.025, 0.975])]}
                 for name, a in ap.items()}
        for a_name, b_name in (("transductive", "strict"), ("strict", "bge-large"), ("transductive", "bge-large")):
            if a_name in ap and b_name in ap:
                d = (w * (ap[a_name] - ap[b_name])[pick]).sum(1) / w.sum(1)
                block[f"{a_name}_minus_{b_name}".replace("-", "_")] = {
                    "AP_w": [float((k * (ap[a_name] - ap[b_name])).sum() / k.sum()),
                             float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
                    "share_of_resamples_above_0": float((d > 0).mean())}
        if model == "mlp_tcn_lr":
            out.update(block)
        else:
            out.setdefault("other models", {})[model] = block
    return out


def main() -> int:
    mac_m, mac_o = load("bge-small", CV)
    runs = {t: load(t) for t in ("bge-small", "bge-large", "bge-large-adapted")}
    # When the strict per-fold run is complete it is the headline "bge-large-adapted"; the
    # transductive run (one encoder that read every class) is kept beside it under its own name.
    strict = load("bge-large-adapted-strict")
    trans = runs["bge-large-adapted"]
    if strict[0] is not None:
        strict[0]["settings"]["tag"] = "bge-large-adapted"
        runs["bge-large-adapted"] = strict
        if trans[0] is not None:
            trans[0]["settings"]["tag"] = "bge-large-adapted-transductive"
            runs["bge-large-adapted-transductive"] = trans
    headline_protocol = "per fold" if strict[0] is not None else "transductive"
    out: dict = {}
    for tag, (m, _o) in runs.items():
        if m is None:
            continue
        m["settings"]["built"] = "on the rented GPU, from the second-pass-masked tables; MLP and TCN trained on CUDA"
        if tag.startswith("bge-large-adapted"):
            proto = "transductive" if tag.endswith("transductive") else headline_protocol
            m["settings"]["protocol"] = proto
            m["settings"]["protocol_note"] = (
                "TRANSDUCTIVE: one encoder, fine-tuned on the frames of all 446 classes (no hand-raise label or time), "
                "represents every class, including the ones each fold is scored on."
                if proto == "transductive" else "per fold: each outer fold's encoder was fine-tuned only on that fold's training classes.")
        if mac_m is not None:                       # embedding-free rows, same classes and folds
            for name in SUBSETS:
                for nv in NAIVE:
                    if nv in mac_m[name]["models"] and nv not in m[name]["models"]:
                        m[name]["models"][nv] = mac_m[name]["models"][nv]
            m["settings"]["naive_rows"] = "TFIDF, QT, R read no embedding: taken from the Mac run on the same classes and folds"
        out[tag] = m
    if "bge-small" in out and mac_m is not None:
        out["bge-small"]["settings"]["mac_run"] = {
            name: {k: mac_m[name]["models"]["mlp_tcn_lr"][k] for k in ("AP_w", "AP_w_ci", "raises_warned", "raises", "pct_warnings_right")}
            for name in SUBSETS}
    elif mac_m is not None:
        out["bge-small"] = mac_m
    o = {t: runs[t][1] for t in runs}
    same = "both rebuilt on the pod from the same masked tables, same folds, settings, code and hardware"
    if o["bge-large"] is not None and o["bge-small"] is not None:
        out["bge-large minus bge-small"] = diff_block(o["bge-large"], o["bge-small"], same)
    if o["bge-large-adapted"] is not None and o["bge-large"] is not None:
        out["bge-large-adapted minus bge-large"] = diff_block(o["bge-large-adapted"], o["bge-large"], same)
    if o["bge-large-adapted"] is not None and o["bge-small"] is not None:
        out["bge-large-adapted minus bge-small"] = diff_block(o["bge-large-adapted"], o["bge-small"], same)
    if o.get("bge-large-adapted-transductive") is not None:
        out["bge-large-adapted-transductive minus bge-large-adapted"] = diff_block(
            o["bge-large-adapted-transductive"], o["bge-large-adapted"],
            "the shortcut's effect: one encoder that read every class, against one encoder per fold that never read the scored classes")
        out["bge-large-adapted-transductive minus bge-large"] = diff_block(o["bge-large-adapted-transductive"], o["bge-large"], same)
    if o["bge-small"] is not None and mac_o is not None and "bge-large minus bge-small" in out:
        chk = paired(o["bge-small"], mac_o, "mlp_tcn_lr")
        out["bge-large minus bge-small"]["cross_check_pod_bge_small_minus_mac_bge_small"] = {
            name: chk[name]["AP_w"] for name in SUBSETS}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cv_handraise.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / "cv_handraise.json", "with", list(out))
    for k, v in out.items():
        if "minus" in k:
            d, lo, hi = v["AP_w"]
            print(f"  {k}: {d:+.4f} ({lo:+.4f} to {hi:+.4f}); above 0 in {v['share_of_resamples_above_0']:.0%}")
        else:
            r = v[ALL]["models"]["mlp_tcn_lr"]
            print(f"  {k}: AP_w {r['AP_w']:.4f} ({r['AP_w_ci'][0]:.4f}-{r['AP_w_ci'][1]:.4f}), "
                  f"{r['raises_warned']} of {r['raises']} raises warned, {100 * r['pct_warnings_right']:.1f}% of warnings right")

    # ---- encoder adaptation -------------------------------------------------------------
    enc = POD / "encoders"
    runs_a = {p.parent.name: json.loads(p.read_text()) for p in sorted(enc.glob("*/adaptation.json"))} if enc.exists() else {}
    if runs_a:
        used = "all_classes" if "all_classes" in runs_a and headline_protocol == "transductive" else None
        per_fold = [n for n in runs_a if n.startswith("fold_")]
        main_run = runs_a[used] if used else runs_a[sorted(per_fold)[0]]
        held = runs_a[sorted(per_fold)[0]] if per_fold else main_run          # an encoder that never saw its held-out classes
        doc = {
            "protocol": "transductive" if used else "per fold",
            "protocol_note": ("One encoder, adapted on the frames of all 446 classes (no hand-raise label, no raise time), "
                              "represents every class, including the classes each fold is scored on."
                              if used else "One encoder per outer fold, adapted only on that fold's training classes."),
            "base_model": main_run["base"], "pairs": main_run["pairs_trained_on"], "pairs_available": main_run["pairs_available"],
            "classes": main_run["classes_trained_on"],
            "pairs_per_fold": None if used else {n: runs_a[n]["pairs_trained_on"] for n in sorted(per_fold)},
            "classes_per_fold": None if used else {n: runs_a[n]["classes_trained_on"] for n in sorted(per_fold)},
            "pairs_all_classes": runs_a["all_classes"]["pairs_trained_on"] if "all_classes" in runs_a else None,
            "epochs": 1, "learning_rate": main_run["settings"]["lr"],
            "batch_size": main_run["settings"]["batch"], "settings": main_run["settings"],
            "pair_construction": "consecutive frames (i, i+1) of the same class from the masked, normalised frames table; "
                                 f"both at least {main_run['settings']['min_words_per_frame']} words, different text",
            "loss_curve": {"steps": [r["step"] for r in held["loss_curve"]],
                           "train": [r["train_loss"] for r in held["loss_curve"]],
                           "held_out": [r["heldout_loss"] for r in held["loss_curve"]]},
            "loss_curve_source": f"encoder `{sorted(per_fold)[0] if per_fold else used}`: trained without the classes of outer fold "
                                 f"{held['heldout_fold']} ({held['heldout_classes']} classes), which give the held-out loss",
            "retrieval": {"before": {k: held["retrieval_before"][k] for k in ("top1", "top10")},
                          "after": {k: held["retrieval_after"][k] for k in ("top1", "top10")},
                          "candidates": held["retrieval_before"]["candidates"], "sets": held["retrieval_before"]["sets"],
                          "task": "the true next frame among the candidates, on held-out classes the encoder never saw"},
            "encoders": {n: {"protocol": r["protocol"], "pairs": r["pairs_trained_on"], "classes": r["classes_trained_on"],
                             "steps": r["steps"], "train_seconds": r["train_seconds"],
                             "heldout_was_trained_on": r["heldout_was_trained_on"],
                             "retrieval_before": {k: r["retrieval_before"][k] for k in ("top1", "top10")},
                             "retrieval_after": {k: r["retrieval_after"][k] for k in ("top1", "top10")},
                             "final_train_loss": r["loss_curve"][-1]["train_loss"],
                             "final_heldout_loss": r["loss_curve"][-1]["heldout_loss"]} for n, r in runs_a.items()},
            "used_for_the_reported_result": used or sorted(per_fold),
            "weights": "on the pod under ~/oncue-cv/encoders/ (sentence-transformers format); trained on masked class "
                       "transcripts, so they stay private",
        }
        chk = fold0_check(o["bge-large"]) if o["bge-large"] is not None else None
        if chk:
            doc["strict_vs_transductive_fold0"] = chk
            d, lo, hi = chk["transductive_minus_strict"]["AP_w"]
            print(f"  fold 0: strict {chk['strict']['AP_w']:.4f}, transductive {chk['transductive']['AP_w']:.4f}, "
                  f"transductive minus strict {d:+.4f} ({lo:+.4f} to {hi:+.4f})")
        if "bge-large-adapted" in out:
            r = out["bge-large-adapted"][ALL]["models"]["mlp_tcn_lr"]
            doc["hand_raise_result"] = {"AP_w": r["AP_w"], "AP_w_ci": r["AP_w_ci"],
                                        **{k: out[k]["AP_w"] for k in out if k.startswith("bge-large-adapted minus")}}
        (OUT / "encoder_adaptation.json").write_text(json.dumps(doc, indent=1))
        print("wrote", OUT / "encoder_adaptation.json", "| protocol:", doc["protocol"], "| retrieval:", doc["retrieval"]["before"], "->", doc["retrieval"]["after"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
