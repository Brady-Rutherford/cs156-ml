"""Every result file the Final Pipeline's notebook, figure pack and paper read, in one place.

    from figures import results as R
    ev = R.get("hand_eval")          # the parsed file, or None after one printed line:
                                     # "pending: <what>, <file>"
    R.status()                       # one row per result: ready or pending, and when it was written

The files are written by the jobs in handtoken/, watson/, faces/, voices/ and talk/ and live under
pipeline3/private/ (git-ignored), next to the data they were computed from. Nothing here writes to
them. Every loader returns aggregates or per-moment numbers only: no text, no names, no images.
A few derived numbers are computed here because the notebook, the figures and the paper must
agree on them (the hand token's AP recomputed from the per-moment scores, the face-crop purges).

`P3_RESULTS_OVERRIDE='{"key": "/abs/path"}'` points a key at another file. It exists for testing
the cells on stand-in files and is never set when the notebook is stored.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

P3 = Path(__file__).resolve().parents[1]
REPO = P3.parent
for _p in (str(P3),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RUNS = "private/runs"
W = "private/runs/watson"
VO = "private/voices/pod/out/checks"
AE = "private/faces/ae_out"

# key: (what it is, path relative to pipeline3/). Folders end in "/".
FILES = {
    # --- the hand token (handtoken/)
    "ht_meta": ("the hand-token streams (counts)", "private/data/handtoken/meta.json"),
    "ht_split": ("the hand-token split", "private/data/handtoken/split.json"),
    "hand_config": ("the hand-token run's settings", f"{RUNS}/fold0/config.json"),
    "hand_log": ("the hand-token training log", f"{RUNS}/fold0/log.jsonl"),
    "hand_eval": ("the hand token against Pipeline 1 on fold 0", f"{RUNS}/fold0/evaluation.json"),
    "hand_sweep": ("the hand token at thresholds set on validation", f"{RUNS}/fold0/threshold_sweep.csv"),
    "hand_scores_test": ("the hand token's per-moment test scores", f"{RUNS}/fold0/scores_test.parquet"),
    "hand_scores_val": ("the hand token's per-moment validation scores", f"{RUNS}/fold0/scores_val.parquet"),
    "hand_scores_new13": ("the hand token's scores on the 13 newer classes", f"{RUNS}/fold0/scores_new13.parquet"),
    "frozen_config": ("the frozen-model run's settings", f"{RUNS}/fold0_frozen/config.json"),
    "frozen_log": ("the frozen-model training log", f"{RUNS}/fold0_frozen/log.jsonl"),
    "frozen_scores_test": ("the frozen model's per-moment test scores", f"{RUNS}/fold0_frozen/scores_test.parquet"),
    "frozen_eval": ("the frozen model against Pipeline 1 on fold 0", f"{RUNS}/fold0_frozen/evaluation.json"),
    "p1_oof": ("Pipeline 1's out-of-fold scores (bge-large)", "../pipeline1/data/results/cv5/pod/bge-large/oof_scores.parquet"),
    "live": ("the hand token reading the debate", f"{RUNS}/live/"),
    # --- Watson-GPT and the head-to-head (watson/)
    "watson_stats": ("Watson-GPT's training data (counts)", "private/data/watson/stats.json"),
    "watsonA_summary": ("Watson-GPT A's training summary", f"{W}/runs/watson/summary.json"),
    "watsonA_sft_log": ("Watson-GPT A's SFT log", f"{W}/runs/watson/sft/log_history.json"),
    "watsonA_dpo_log": ("Watson-GPT A's DPO log", f"{W}/runs/watson/dpo/log_history.json"),
    "watsonB_summary": ("Watson-GPT B's training summary", f"{W}/runs/watsonB/summary.json"),
    "watsonB_sft_log": ("Watson-GPT B's SFT log", f"{W}/runs/watsonB/sft/log_history.json"),
    "watsonB_dpo_log": ("Watson-GPT B's DPO log", f"{W}/runs/watsonB/dpo/log_history.json"),
    "h2h": ("the head-to-head of both models on both people's words", f"{W}/out/watson/head_to_head.json"),
    "debate_single": ("the 12 single-topic debate candidates", f"{W}/out/debate/summary.json"),
    "debate_single_rank": ("their ranking", f"{W}/out/debate/brady_b-vs-watson/ranking.json"),
    "debate_control_rank": ("the pretrained control's ranking", f"{W}/out/debate/base-vs-base/ranking.json"),
    "debate_segments": ("the three-topic debate candidates", f"{W}/out/debate/segments/summary.json"),
    "debate_segments_rank": ("their ranking", f"{W}/out/debate/segments/brady_b-vs-watson/ranking.json"),
    # --- faces (faces/, faces/ae/)
    "faces_index": ("the face snapshot index (counts per class)", "private/faces/index/"),
    "faces_build": ("the 48 px face cache (filters, split)", "private/faces/ae_data/build.json"),
    "faces_build_before": ("the face cache before the camera-off purge", "private/faces/ae_data/build_before_purge.json"),
    "camera_off": ("camera-off and reaction tiles", "private/faces/camera_off.csv"),
    "ae_recon": ("the autoencoder ladder's test reconstruction", f"{AE}/eval/recon_table.csv"),
    "ae_pca_linear": ("PCA against the linear autoencoder", f"{AE}/eval/pca_vs_linear.csv"),
    "ae_denoise": ("the denoising test", f"{AE}/eval/denoise.csv"),
    "ae_swap": ("the two-decoder swap", f"{AE}/eval/swap.json"),
    "ae_probe": ("the speaking probe", f"{AE}/eval/speaking_probe.csv"),
    "ae_runs": ("the autoencoder training logs", f"{AE}/runs/"),
    "ae_compare": ("48 px against 96 px models on main-stage faces", f"{AE}/compare/compare_table.csv"),
    "stack": ("stacking strip frames 2 s apart", f"{AE}/stack/summary.json"),
    "stack_gain": ("stacking gains, 2 s apart", f"{AE}/stack/gain_vs_n.csv"),
    "stack_dense": ("stacking consecutive 24 fps frames", f"{AE}/stack/dense/summary.json"),
    "stack_dense_gain": ("stacking gains, consecutive frames", f"{AE}/stack/dense/gain_vs_n.csv"),
    # --- voices (voices/)
    "clips_brady": ("my voice clips", "private/voices/clips/summary_brady.json"),
    "clips_watson": ("the professor's voice clips", "private/voices/clips/summary_watson.json"),
    "ft_data": ("my fine-tuning clips", "private/voices/ft/brady/summary.json"),
    "voice_summary": ("speaker similarity and word error rate", f"{VO}/summary.json"),
    "voice_accent": ("the accent check", f"{VO}/accent_summary.json"),
    "voice_ft": ("the voice fine-tune, checkpoint by checkpoint", "private/voices/pod/runs/ft/brady/r1/results.csv"),
    "voice_ft_prep": ("the voice fine-tune's settings", "private/voices/pod/runs/ft/brady/r1/prepared.json"),
    # --- talking faces (talk/)
    "a2f": ("our own audio-to-face model", "private/talk/a2f/conv_k128/evaluate.json"),
    "a2f_offset": ("the sound-picture offset", "private/talk/a2f/conv_k128/offset.json"),
    "replay": ("what motion each autoencoder keeps", "private/talk/replay/"),
    "lipsync": ("the pretrained lip-sync clips, before and after our projection", "private/talk/lipsync/projected/scores_summary.csv"),
}

_OVERRIDE = json.loads(os.environ.get("P3_RESULTS_OVERRIDE", "{}") or "{}")
_SAID = set()


def path(key: str) -> Path:
    if key in _OVERRIDE:
        return Path(_OVERRIDE[key])
    return (P3 / FILES[key][1]).resolve()


def rel(key: str) -> str:
    """The file as cited in the notebook: relative to pipeline3/."""
    if key in _OVERRIDE:
        return f"{FILES[key][1]} (override: {_OVERRIDE[key]})"
    return FILES[key][1]


def exists(key: str) -> bool:
    p = path(key)
    if FILES[key][1].endswith("/"):
        return p.is_dir() and any(p.iterdir())
    return p.is_file() and p.stat().st_size > 0


def pending(key: str, what: str | None = None) -> None:
    """One line, once per key and session."""
    if key in _SAID:
        return
    _SAID.add(key)
    print(f"pending: {what or FILES[key][0]}, {rel(key)}")


@lru_cache(maxsize=None)
def _read(key: str, mtime: float):
    p = path(key)
    if p.suffix == ".json":
        return json.loads(p.read_text())
    if p.suffix == ".jsonl":
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    if p.suffix == ".csv":
        return pd.read_csv(p)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    raise ValueError(p)


def get(key: str, quiet: bool = False):
    """The parsed file, or None (after one 'pending' line unless quiet)."""
    if not exists(key):
        if not quiet:
            pending(key)
        return None
    out = _read(key, path(key).stat().st_mtime)
    return out.copy() if isinstance(out, pd.DataFrame) else out


def status() -> pd.DataFrame:
    rows = []
    for key, (what, f) in FILES.items():
        ok = exists(key)
        when = pd.Timestamp(path(key).stat().st_mtime, unit="s", tz="UTC").tz_convert("Europe/Berlin").strftime("%d %b %H:%M") if ok else ""
        rows.append({"result": what, "file": rel(key), "state": "ready" if ok else "pending", "written (CET)": when})
    return pd.DataFrame(rows)


def sha(key: str) -> str | None:
    return hashlib.sha256(path(key).read_bytes()).hexdigest()[:12] if exists(key) else None


# ----------------------------------------------------------------------------- the hand token


def hand_moments(run: str = "fold0", split: str = "test") -> pd.DataFrame | None:
    """The run's counted moments of the split joined to Pipeline 1's out-of-fold scores of the
    same moments (class, time, label, hand logit z, log P(marker), Pipeline 1's final score).
    Refuses unless both hold exactly the same moments and labels, like handtoken/evaluate.py."""
    key = {"fold0": f"hand_scores_{split}", "fold0_frozen": f"frozen_scores_{split}"}[run]
    s, sp = get(key), get("ht_split")
    if s is None or sp is None or not exists("p1_oof"):
        if not exists("p1_oof"):
            pending("p1_oof")
        return None
    s = s[s["counted"]][["class_id", "t_s", "y", "z", "lp_now"]]
    o = pd.read_parquet(path("p1_oof"), columns=["class_id", "t_s", "y", "outer_fold", "p_mlp_tcn_lr"])
    want = {int(c) for c in sp[split]}
    o = o[o["class_id"].isin(want)]
    assert set(s["class_id"].unique()) == want, "the scores file holds other classes"
    m = o.merge(s, on=["class_id", "t_s"], how="outer", validate="one_to_one", suffixes=("", "_ht"), indicator=True)
    assert (m["_merge"] == "both").all(), "the two models were scored on different moments"
    assert (m["y"] == m["y_ht"]).all(), "labels differ"
    return m.drop(columns=["_merge", "y_ht"]).sort_values(["class_id", "t_s"]).reset_index(drop=True)


def hand_ap(run: str = "fold0", B: int = 2000) -> dict | None:
    """AP within a session, recomputed from the per-moment scores (handtoken.metrics), with every
    model's 95% interval and its paired difference from Pipeline 1's final model, all from the
    same 2,000 resamples of whole classes."""
    m = hand_moments(run)
    if m is None:
        return None
    from handtoken import metrics

    preds = {"p1": m["p_mlp_tcn_lr"].to_numpy(), "hand": m["z"].to_numpy(), "now": m["lp_now"].to_numpy()}
    out = metrics.paired_bootstrap(m["y"].to_numpy(), m["class_id"].to_numpy(), preds, "p1", B=B)
    out["_n"] = {"classes": int(m["class_id"].nunique()), "moments": int(len(m)), "positives": int(m["y"].sum()),
                 "random_ap_w": float(sum(g.y.sum() * g.y.mean() for _, g in m.groupby("class_id")) / m["y"].sum())}
    return out


def per_class_ap(run: str = "fold0") -> pd.DataFrame | None:
    """One row per test class with a raise: its positives and each model's AP (no class ids)."""
    m = hand_moments(run)
    if m is None:
        return None
    from sklearn.metrics import average_precision_score

    rows = []
    for _, g in m.groupby("class_id"):
        k = int(g["y"].sum())
        if k:
            rows.append({"raises (positive moments)": k, "base rate": g["y"].mean(),
                         "p1": average_precision_score(g["y"], g["p_mlp_tcn_lr"]),
                         "hand": average_precision_score(g["y"], g["z"]),
                         "now": average_precision_score(g["y"], g["lp_now"])})
    return pd.DataFrame(rows)


def hand_log(key: str = "hand_log") -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """(training rows, evaluation rows) of a hand-token log.jsonl."""
    rows = get(key)
    if rows is None:
        return None
    tr = pd.DataFrame([r for r in rows if "step" in r])
    ev = pd.DataFrame([r for r in rows if "eval" in r])
    return tr, ev


def live_runs() -> dict[str, list[dict]]:
    """{run folder: [one dict per debate candidate]} from runs/live/<run>/hand_*.json."""
    if not exists("live"):
        pending("live")
        return {}
    out = {}
    for d in sorted(p for p in path("live").iterdir() if p.is_dir()):
        files = sorted(d.glob("hand_*.json"))
        if files:
            out[d.name] = [json.loads(f.read_text()) | {"_file": f.name} for f in files]
    return out


# ----------------------------------------------------------------------------- faces


def face_purges() -> pd.DataFrame | None:
    """Snapshots per person: extracted, removed as another student's tile, removed as camera-off
    or reaction tiles, left. The extraction counts come from the index's meta files, what is left
    from the cache build, the camera-off removals from camera_off.csv; the other-student purge is
    the rest."""
    b, co = get("faces_build"), get("camera_off")
    if b is None or co is None or not exists("faces_index"):
        if not exists("faces_index"):
            pending("faces_index")
        return None
    extracted = {"brady": 0, "watson": 0}
    for f in path("faces_index").glob("*.meta.json"):
        c = json.loads(f.read_text()).get("crops", {})
        extracted["brady"] += int(c.get("brady_strip", 0))
        extracted["watson"] += int(c.get("watson_strip", 0))
    rows = []
    for p in ("brady", "watson"):
        left = int(b["camera_off"][p]["tiles"])
        cam = co[co["person"] == p]
        n_cam = int(len(cam))
        rows.append({"person": p, "snapshots extracted": extracted[p],
                     "another student's tile (name-label check)": extracted[p] - left - n_cam,
                     "camera off (profile picture)": int((cam["why"] == "camera off").sum()),
                     "reaction or round picture on a flat tile": int((cam["why"] != "camera off").sum()),
                     "of these, in a class dropped whole": int(cam["whole_class"].sum()),
                     "snapshots left": left,
                     "classes dropped whole": int(cam.loc[cam["whole_class"], "class_id"].nunique())})
    return pd.DataFrame(rows).set_index("person")


def ae_logs() -> dict[str, pd.DataFrame]:
    """{run name: one row per epoch} from ae_out/runs/<model>_k<k>/log.jsonl."""
    if not exists("ae_runs"):
        pending("ae_runs")
        return {}
    out = {}
    for d in sorted(path("ae_runs").iterdir()):
        f = d / "log.jsonl"
        if f.is_file():
            rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            rows = [r for r in rows if "epoch" in r]
            if rows:
                out[d.name] = pd.DataFrame(rows)
    return out


# ----------------------------------------------------------------------------- talking faces


def a2f() -> tuple[dict | None, bool]:
    """(our audio-to-face evaluation, provisional?). Provisional means the file is the same as
    the one computed on the purged bursts with the autoencoder trained before the purge."""
    d = get("a2f")
    if d is None:
        return None, False
    old = path("a2f").with_name("evaluate_purged_oldweights.json")
    prov = old.exists() and old.read_bytes() == path("a2f").read_bytes()
    return d, prov


def replay() -> dict[str, dict]:
    if not exists("replay"):
        pending("replay")
        return {}
    return {f.stem.removeprefix("motion_"): json.loads(f.read_text()) for f in sorted(path("replay").glob("motion_*.json"))}


def lipsync_scores() -> pd.DataFrame | None:
    """talk.lipsync score's summary: per person, lip-sync model and projector, the means over
    speech clips of sync, identity and how much mouth motion survives the projection."""
    return get("lipsync")


# ----------------------------------------------------------------------------- voices


def voice_table() -> pd.DataFrame | None:
    s = get("voice_summary")
    return None if s is None else pd.DataFrame(s["table"])


def voice_ft() -> pd.DataFrame | None:
    """results.csv, plus whether it covers every checkpoint the accent check has scored."""
    t = get("voice_ft")
    if t is None:
        return None
    t.attrs["checkpoints_scored_elsewhere"] = []
    acc = path("voice_accent").with_name("accent_summary_ft_r1.json")
    if acc.exists():
        tags = {g["tag"] for g in json.loads(acc.read_text()).get("generated", [])}
        steps = sorted({int(x.split("-s")[-1].split("@")[0]) for x in tags if "-ft-" in x})
        t.attrs["checkpoints_scored_elsewhere"] = [s for s in steps if s not in set(t["step"])]
    return t
