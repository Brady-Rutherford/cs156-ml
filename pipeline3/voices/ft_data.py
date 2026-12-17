"""Brady's fine-tuning set: about 100 minutes of his clean solo speech, cut on the Mac.

The same single-speaker rule and checks as `extract_clips.py` (margin 1.0 s from any other
speaker's event or word, trimmed own events, pauses at both ends, word confidence, speaking rate,
quiet cut edges, energy following the word times, level, clipping, SNR), with clips of 4-15 s,
then two whole-set checks (MFCC voice outliers, Brady-vs-Watson). What differs from the
zero-shot clips:

* Classes: every term, the last two terms first (current voice and microphone), then older terms
  by the most usable speech per class. The 10 test clips' classes (the zero-shot held-out set)
  are never used. 5% of the chosen classes (every 20th) are held out whole for validation.
* Audio: a class with `LOCAL_MIN_CLIPS` or more clips has its audio track fetched once (stream
  copy, ~80 MB for 100 minutes), cut locally and deleted; smaller classes are cut by seeking.
  Signed URLs and the cookie stay on the Mac.
* Resumable: each finished class writes parts/<class>.parquet; a rerun skips it. `status` prints
  progress. Kept clips go to ft/brady/wav/, the final index (train/val) to ft/brady/index.*.

    .venv/bin/python pipeline3/voices/extract_clips.py ft-plan [--person watson]   # selection only, numbers
    .venv/bin/python pipeline3/voices/extract_clips.py ft-cut               # resumable; ~30-40 min
    .venv/bin/python pipeline3/voices/extract_clips.py ft-status            # progress
    .venv/bin/python pipeline3/voices/extract_clips.py ft-finish            # whole-set checks, split, index

Printed: counts, minutes, class ids, scores. Never transcript text, URLs or the cookie.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from voices import audio  # noqa: E402
from voices import extract_clips as ec  # noqa: E402

FT_ROOT = ec.P3 / "private" / "voices" / "ft"
FT_DIR = FT_ROOT / "brady"
FT_CFG = ec.Config(min_s=4.0, target_s=9.0, min_words=8)
LOCAL_MIN_CLIPS = 6


def ft_dir(person: str) -> Path:
    return FT_ROOT / person


@dataclass(frozen=True)
class FTPlan:
    target_min: float = 150.0          # candidates to cut (about 2/3 survive the checks: ~100 min kept)
    recent_terms: int = 2
    max_class_min: float = 5.0         # spread: at most this much candidate speech per class
    val_every: int = 20                # every 20th chosen class is validation (5%)
    courses: tuple[str, ...] = ()      # Watson: his other course(s) besides CS156
    interleave: bool = False           # order classes alternately by course (spread), not by term
    match_train_min: float | None = None   # after the checks, trim train / val to these minutes
    match_val_min: float | None = None


# Brady's: as cut on 14 Dec. Watson's: the same amount as Brady's (136.0 train minutes including his
# quiet-room clips, 5.8 validation), from both of his courses, by quality and spread.
PLANS = {"brady": FTPlan(),
         "watson": FTPlan(target_min=170.0, recent_terms=1, max_class_min=10.0, val_every=20, courses=("IL18102",),
                          interleave=True, match_train_min=136.0, match_val_min=5.8)}


def test_classes(clips_dir: Path = ec.OUT_DIR, person: str = ec.BRADY) -> set[int]:
    """Classes of the person's zero-shot held-out (test) clips: never used for fine-tuning."""
    p = clips_dir / "index.parquet"
    if not p.exists():
        return set()
    df = pd.read_parquet(p, columns=["person", "split", "class_id"])
    return set(df.loc[(df["person"] == person) & (df["split"] == ec.HELDOUT), "class_id"].astype(int))


def select(plan: FTPlan = FTPlan(), cfg: ec.Config = FT_CFG, log=print, person: str = ec.BRADY) -> dict:
    """Classes and candidate clips, in cutting order, and the validation classes."""
    clips, _ = ec.candidates(person, cfg, brady_terms=99, watson_courses=plan.courses)
    banned = test_classes(person=person)
    cl = ec.class_table().set_index("class_id")
    by: dict[int, list] = {}
    for c in clips:
        if c.class_id not in banned:
            by.setdefault(c.class_id, []).append(c)
    for cid in by:                                   # best transcripts first, capped per class
        xs, kept, tot = sorted(by[cid], key=lambda c: (-c.mean_conf, c.start_s)), [], 0.0
        for c in xs:
            if tot + c.dur_s / 60 > plan.max_class_min and kept:
                continue
            kept.append(c)
            tot += c.dur_s / 60
        by[cid] = sorted(kept, key=lambda c: c.start_s)
    sem = {cid: int(cl.loc[cid, "semester_idx"]) for cid in by}
    mins = {cid: sum(c.dur_s for c in by[cid]) / 60 for cid in by}
    if plan.interleave:                              # alternate courses, richest classes first in each
        per = {}
        for cid in sorted(by, key=lambda c: (-mins[c], c)):
            per.setdefault(str(cl.loc[cid, "course_code"]), []).append(cid)
        queue = []
        while any(per.values()):
            for k in sorted(per):
                if per[k]:
                    queue.append(per[k].pop(0))
    else:
        recent = sorted(set(sem.values()), reverse=True)[:plan.recent_terms]
        first = sorted([c for c in by if sem[c] in recent], key=lambda c: (-mins[c], c))
        rest = sorted([c for c in by if sem[c] not in recent], key=lambda c: (-sem[c], -mins[c], c))
        queue = first + rest
    order, total = [], 0.0
    for cid in queue:
        if total >= plan.target_min:
            break
        order.append(cid)
        total += mins[cid]
    val = [cid for i, cid in enumerate(order) if i % plan.val_every == plan.val_every // 2]
    log(f"selected {len(order)} classes, {total:.1f} min of candidates ({sum(len(by[c]) for c in order)} clips); "
        f"{len(val)} validation classes; {len(banned)} test classes excluded")
    return {"order": order, "val": val, "clips": {cid: by[cid] for cid in order},
            "terms": {str(cl.loc[c, "term"]): 0 for c in order}, "minutes": round(total, 1),
            "courses": {str(k): int(v) for k, v in cl.loc[order, "course_code"].value_counts().items()}}


def _clip_to_json(c: ec.Clip) -> dict:
    return asdict(c)


def _clip_from_json(d: dict) -> ec.Clip:
    d = dict(d)
    d["words_abs"] = [tuple(x) for x in d["words_abs"]]
    return ec.Clip(**d)


def save_plan(sel: dict, plan: FTPlan, d: Path = FT_DIR) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    meta = {"plan": asdict(plan), "order": sel["order"], "val": sel["val"], "minutes": sel["minutes"]}
    (d / "plan.json").write_text(json.dumps(meta, indent=1))
    with open(d / "plan_clips.jsonl", "w") as f:
        for cid in sel["order"]:
            for c in sel["clips"][cid]:
                f.write(json.dumps(_clip_to_json(c), ensure_ascii=False, default=float) + "\n")
    return d / "plan.json"


def load_plan(d: Path = FT_DIR) -> tuple[dict, dict[int, list[ec.Clip]]]:
    meta = json.loads((d / "plan.json").read_text())
    clips: dict[int, list[ec.Clip]] = {}
    with open(d / "plan_clips.jsonl") as f:
        for line in f:
            c = _clip_from_json(json.loads(line))
            clips.setdefault(c.class_id, []).append(c)
    return meta, clips


def ft_clip_id(c: ec.Clip) -> str:
    return f"{c.person}ft_{c.class_id}_{int(round(c.start_s * 1000)):08d}"


def cut_class(cid: int, clips: list[ec.Clip], client, cfg: ec.Config = FT_CFG, d: Path = FT_DIR,
              check_offset: bool = False) -> pd.DataFrame:
    """Cut one class (download once if it has many clips), write kept WAVs, return its rows."""
    rec = ec.Recording(cid, client)
    tmp = d / "tmp" / f"{cid}.m4a"
    src = rec
    try:
        if len(clips) >= LOCAL_MIN_CLIPS:
            src = rec.download_audio(tmp)
            if check_offset:                              # the local file must sit on the same clock
                c = clips[0]
                a = rec.cut(c.speech_start_s, 3.0, 16000)
                b = src.cut(c.speech_start_s, 3.0, 16000)
                n = min(len(a), len(b))
                lag = int(np.argmax(np.correlate(a[:n], b[:n], "full"))) - (n - 1)
                if abs(lag) > 16 * 20:                    # more than 20 ms apart
                    raise RuntimeError(f"local audio is {lag / 16:.0f} ms off the URL's clock")
        rows = []
        for c in clips:
            r = ec.measure_clip(src, c, cfg)
            cid_ = ft_clip_id(c)
            row = {"clip_id": cid_, "class_id": int(cid), "reason": r["reason"], "start_s": c.start_s,
                   "end_s": c.end_s, "dur_s": round(c.dur_s, 3), "n_words": c.n_words, "mean_conf": c.mean_conf,
                   "rate_wps": c.rate_wps, "text": c.text,
                   **{k: r["q"].get(k) for k in ("active_dbfs", "peak_dbfs", "clip_share", "snr_db", "snr_open_db",
                                                 "edge_rel_db", "align_r0", "sec_active", "max_gap_s")}}
            if not r["reason"]:
                audio.write_wav(d / "wav" / f"{cid_}.wav", r["audio"], cfg.out_sr)
                row["file"] = f"wav/{cid_}.wav"
            rows.append(row)
        return pd.DataFrame(rows)
    finally:
        tmp.unlink(missing_ok=True)


def cut_all(client, cfg: ec.Config = FT_CFG, d: Path = FT_DIR, max_classes: int = 0, log=print) -> dict:
    meta, clips = load_plan(d)
    (d / "parts").mkdir(parents=True, exist_ok=True)
    todo = [c for c in meta["order"] if not (d / "parts" / f"{c}.parquet").exists()]
    if max_classes:
        todo = todo[:max_classes]
    t0 = time.monotonic()
    checked = any((d / "parts").glob("*.parquet"))
    for k, cid in enumerate(todo):
        t1 = time.monotonic()
        try:
            df = cut_class(cid, clips[cid], client, cfg, d, check_offset=not checked and len(clips[cid]) >= LOCAL_MIN_CLIPS)
            checked = checked or len(clips[cid]) >= LOCAL_MIN_CLIPS
        except Exception as exc:  # noqa: BLE001 - a class that fails is retried on the next run
            log(f"class {cid}: FAILED {ec.short_error(exc)}")
            continue
        tmp = d / "parts" / f"{cid}.parquet.part"
        df.to_parquet(tmp, index=False)
        tmp.replace(d / "parts" / f"{cid}.parquet")
        line = (f"{time.strftime('%H:%M:%S')} class {cid} [{k + 1}/{len(todo)}]: kept {int((df['reason'] == '').sum())}"
                f"/{len(df)} clips in {time.monotonic() - t1:.0f} s; {status_line(d)}")
        log(line)
        with open(d / "progress.log", "a") as f:
            f.write(line + "\n")
    return {"classes_cut": len(todo), "wall_s": round(time.monotonic() - t0, 1)}


def status_line(d: Path = FT_DIR) -> str:
    meta = json.loads((d / "plan.json").read_text()) if (d / "plan.json").exists() else {"order": []}
    parts = sorted((d / "parts").glob("*.parquet")) if (d / "parts").exists() else []
    kept = sum(float(pd.read_parquet(p, columns=["dur_s", "reason"]).query("reason == ''")["dur_s"].sum()) for p in parts)
    return f"{len(parts)}/{len(meta['order'])} classes done, {kept / 60:.1f} min kept so far"


def trim(final: pd.DataFrame, split: str, target_min: float) -> pd.DataFrame:
    """Drop clips of one split, lowest quality first (SNR with the gate open, then confidence),
    always from the class that holds the most minutes (keeps the spread), until target_min."""
    keep = final.copy()
    mask = keep["split"] == split
    while keep.loc[mask, "dur_s"].sum() / 60 > target_min:
        mins = keep[mask].groupby("class_id")["dur_s"].sum()
        g = keep[mask & (keep["class_id"] == mins.idxmax())]
        worst = g.sort_values(["snr_open_db", "mean_conf"]).index[0]
        keep = keep.drop(index=worst)
        mask = keep["split"] == split
    return keep


def finish(d: Path = FT_DIR, cfg: ec.Config = FT_CFG, clips_dir: Path = ec.OUT_DIR, log=print,
           person: str = ec.BRADY, plan: FTPlan | None = None) -> dict:
    """Whole-set checks on the kept clips, then the train/val index. Dropped clips' WAVs are
    deleted (they may hold someone else's voice). The voice check is mirrored per person: the other
    person's zero-shot clips are the other class."""
    plan = plan or PLANS.get(person, FTPlan())
    other = ec.WATSON if person == ec.BRADY else ec.BRADY
    meta, _ = load_plan(d)
    parts = [pd.read_parquet(p) for p in sorted((d / "parts").glob("*.parquet"))]
    df = pd.concat(parts, ignore_index=True)
    # a rerun (e.g. after classes were cut again): clips an earlier finish dropped have no WAV any more
    gone = (df["reason"] == "") & ~df["file"].map(lambda f: isinstance(f, str) and (d / f).exists())
    df.loc[gone, "reason"] = "removed by an earlier finish"
    kept = df[df["reason"] == ""].reset_index(drop=True)
    feats = np.stack([audio.mfcc_stats(audio.read_wav(d / f)[0], cfg.out_sr) for f in kept["file"]])
    wins = [audio.window_stats(audio.read_wav(d / f)[0], cfg.out_sr) for f in kept["file"]]
    cz, wz, bad = ec.voice_outliers(feats, wins, cfg)
    kept["voice_z"], kept["window_z"] = np.round(cz, 3), np.round(wz, 3)
    kept.loc[bad, "reason"] = "voice outlier"
    # the person against the other one: the other's zero-shot clips as the other class, folds by class
    idx = pd.read_parquet(clips_dir / "index.parquet")
    w = idx[(idx["person"] == other) & idx["split"].isin([ec.REF, ec.HELDOUT])]
    wf = np.stack([audio.mfcc_stats(audio.read_wav(clips_dir / f)[0], cfg.out_sr) for f in w["file"]])
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ok = ~bad
    X = np.vstack([feats[ok], wf])
    y = np.r_[np.zeros(ok.sum()), np.ones(len(wf))]
    g = np.r_[kept.loc[ok, "class_id"].to_numpy(), w["class_id"].to_numpy() + 10 ** 7]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))
    pr = cross_val_predict(model, X, y, groups=g, cv=GroupKFold(5), method="predict_proba")[:, 1]
    p_w = np.full(len(kept), np.nan)
    p_w[ok] = pr[:ok.sum()]
    kept["p_other"] = np.round(p_w, 4)
    kept.loc[ok & (p_w >= 0.5), "reason"] = "who-check"
    other_recall = float(np.mean(pr[ok.sum():] >= 0.5))
    for f in kept.loc[kept["reason"] != "", "file"]:
        (d / f).unlink(missing_ok=True)
    final = kept[kept["reason"] == ""].copy()
    final["split"] = np.where(final["class_id"].isin(meta["val"]), "val", "train")
    final["person"] = person
    before = {s_: round(float(final.loc[final["split"] == s_, "dur_s"].sum()) / 60, 1) for s_ in ("train", "val")}
    for s_, tgt in (("train", plan.match_train_min), ("val", plan.match_val_min)):
        if tgt is not None:
            trimmed = trim(final, s_, tgt)
            for f in final.loc[~final.index.isin(trimmed.index), "file"]:
                (d / f).unlink(missing_ok=True)      # passed every check, not needed for the matched amount
            final = trimmed
    near = ec.nearest_other(final.assign(n_words=final["n_words"]), cfg)
    cl = ec.class_table().set_index("class_id")
    final["term"] = [str(cl.loc[c, "term"]) for c in final["class_id"]]
    final["course"] = [str(cl.loc[c, "course_code"]) for c in final["class_id"]]
    final.to_parquet(d / "index.parquet", index=False)
    with open(d / "index.jsonl", "w") as f:
        for r in final[["clip_id", "split", "file", "dur_s", "n_words", "mean_conf", "snr_open_db", "text"]].to_dict("records"):
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
    drops = df.loc[df["reason"] != "", "reason"].str.split(":").str[0].value_counts().to_dict()
    drops.update(kept.loc[kept["reason"] != "", "reason"].value_counts().to_dict())
    summary = {
        "minutes": round(float(final["dur_s"].sum()) / 60, 1), "clips": int(len(final)),
        "classes": int(final["class_id"].nunique()),
        "by_split": {s: {"clips": int((final["split"] == s).sum()),
                         "minutes": round(float(final.loc[final["split"] == s, "dur_s"].sum()) / 60, 1),
                         "classes": int(final.loc[final["split"] == s, "class_id"].nunique())} for s in ("train", "val")},
        "by_term": {t: round(float(g["dur_s"].sum()) / 60, 1) for t, g in final.groupby("term")},
        "by_course": {t: {"minutes": round(float(g["dur_s"].sum()) / 60, 1), "classes": int(g["class_id"].nunique())}
                      for t, g in final.groupby("course")},
        "candidates": int(len(df)), "dropped": {str(k): int(v) for k, v in drops.items()},
        "minutes_before_trim": before, "trim_targets": {"train": plan.match_train_min, "val": plan.match_val_min},
        "trimmed_clips": int((kept["reason"] == "").sum() - len(final)),
        f"who_check_{other}_recall": round(other_recall, 3), "nearest_other_speaker_s": near,
        "dur_s": [round(float(final["dur_s"].min()), 1), round(float(final["dur_s"].max()), 1)],
        "mean_conf": [round(float(final["mean_conf"].min()), 3), round(float(final["mean_conf"].max()), 3)],
        "snr_open_db": [round(float(final["snr_open_db"].min()), 1), round(float(final["snr_open_db"].max()), 1)],
        "test_classes_excluded": sorted(test_classes(clips_dir, person)),
        "test_classes_used": sorted(set(final["class_id"]) & test_classes(clips_dir, person)),
    }
    (d / "summary.json").write_text(json.dumps(summary, indent=1))
    log(json.dumps(summary, indent=1))
    return summary


def main(cmd: str, argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog=f"extract_clips.py {cmd}")
    ap.add_argument("--person", default=ec.BRADY, choices=list(ec.PEOPLE))
    ap.add_argument("--target-min", type=float, default=None, help="candidates to cut (default: the person's plan)")
    ap.add_argument("--max-classes", type=int, default=0, help="ft-cut: stop after this many classes")
    ap.add_argument("--replan", action="store_true", help="ft-plan: overwrite an existing plan")
    args = ap.parse_args(argv)
    d = ft_dir(args.person)
    base = PLANS[args.person]
    plan = FTPlan(**{**asdict(base), "target_min": args.target_min if args.target_min is not None else base.target_min})
    args.target_min = plan.target_min
    if cmd == "ft-plan":
        if (d / "plan.json").exists() and not args.replan:
            meta = json.loads((d / "plan.json").read_text())
            if abs(meta["plan"]["target_min"] - args.target_min) > 1e-6:
                print("a plan with another target exists: --replan to replace it (cut classes are kept)")
                return 1
            print(f"plan exists: {len(meta['order'])} classes, {meta['minutes']} min of candidates")
            return 0
        sel = select(plan, person=args.person)
        save_plan(sel, plan, d)
        print(f"terms covered: {sorted(sel['terms'])}; classes by course: {sel['courses']}")
        return 0
    if cmd == "ft-cut":
        if not (d / "plan.json").exists():
            main("ft-plan", [f"--person={args.person}", f"--target-min={args.target_min}"])
        print(json.dumps(cut_all(ec.forum_client(), FT_CFG, d, args.max_classes)), flush=True)
        return 0
    if cmd == "ft-status":
        print(status_line(d))
        if (d / "progress.log").exists():
            print((d / "progress.log").read_text().strip().splitlines()[-1])
        return 0
    if cmd == "ft-finish":
        finish(d, person=args.person, plan=plan)
        return 0
    raise SystemExit(f"unknown {cmd}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
