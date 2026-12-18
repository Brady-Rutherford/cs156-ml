"""Dense bursts as training and replay material: every video frame (24 fps) of one person's
strip tile within t +- 0.6 s (written by faces/extract_crops.py --bursts), cropped with the
autoencoders' own crop rule, and the matching audio window when the audio pass has written it.

    ../.venv/bin/python -m talk.bursts status                  # what exists: bursts, audio, labels
    ../.venv/bin/python -m talk.bursts build                   # crops of every burst frame (cache)
    ../.venv/bin/python -m talk.bursts codes --ae conv_k64     # codes of every frame (cache)

Writes (all private): `private/talk/cache/bursts48.npz` (images uint8 (N, 48, 48, 3), and per
frame: burst number, frame number k, frame time) and `bursts.parquet` (one row per burst: class,
person, time, list, split, speaking label and its source, audio file and start, crop fill);
`codes_<ae>.npz` (codes per frame).

The crop: faces/ae/dataset.py's rule (square of 1.3 x face-box height, centre raised by 0.1 x
height, name label and speaking ring kept out), applied to a face box smoothed over time (moving
average of centre and height over +-3 frames, gaps interpolated). Per-frame detector boxes
jitter by a pixel or two at this size; one fixed box would hide real head movement.

Speaking label of a burst: the audio pass's own label when it exists ("self" = only this person
speaks, "none" = nobody); otherwise the crop index's `speaking` flag at the burst time (strip
index for the `stills` list, stage index for `pairs`).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C

CACHE = C.OUT / "cache"
SMOOTH_HALF = 3

# column names the audio pass may use (it is written by another worker; we read what is there)
WAV_COLS = ("wav", "audio_file", "wav_file", "audio", "file_wav", "audio_path")
T0_COLS = ("audio_t0_s", "wav_t0_s", "a_t0_s", "audio_start_s", "wav_start_s", "t0_s", "start_s")
WHO_COLS = ("audio_who", "who", "audio_status", "audio_label", "speaker", "audio_speaking", "speaking_audio",
            "speaking")      # the audio pass: own voice events during the burst (audio kept only
                             # when nobody else speaks, so False means nobody speaks)


def burst_key(cid, person, t_s) -> str:
    return f"{int(cid)}_{person}_{int(round(float(t_s) * 1000)):09d}"


# --------------------------------------------------------------------------- index


def read_parquets(d: Path) -> pd.DataFrame:
    fs = sorted(d.glob("*.parquet")) if d.exists() else []
    parts = [pd.read_parquet(f) for f in fs if f.stem.isdigit()]
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_frames_index(dense: Path = C.DENSE) -> pd.DataFrame:
    ix = read_parquets(dense / "index")
    if not len(ix):
        raise SystemExit(f"no dense burst index under {dense / 'index'}")
    ix["key"] = [burst_key(c, p, t) for c, p, t in zip(ix["class_id"], ix["person"], ix["t_s"], strict=True)]
    return ix


def speaking_labels(bursts: pd.DataFrame, faces: Path = C.FACES, stage: Path = C.STAGE) -> pd.DataFrame:
    """`spk_index` (bool or NA) and its source, from the strip and stage crop indexes."""
    out = bursts.copy()
    out["spk_index"] = pd.array([pd.NA] * len(out), dtype="boolean")
    out["spk_source"] = ""
    for d, src, extra in ((faces / "index", "strip", True), (stage / "index", "stage", False)):
        if not d.exists():
            continue
        cols = ["class_id", "t_s", "person", "speaking"] + (["source"] if extra else [])
        parts = [pd.read_parquet(f, columns=cols) for f in sorted(d.glob("*.parquet")) if f.stem.isdigit()]
        parts = [p for p in parts if len(p)]
        if not parts:
            continue
        ix = pd.concat(parts, ignore_index=True)
        if extra:
            ix = ix[ix["source"] == "strip"]
        ix["key"] = [burst_key(c, p, t) for c, p, t in zip(ix["class_id"], ix["person"], ix["t_s"], strict=True)]
        m = ix.drop_duplicates("key").set_index("key")["speaking"]
        hit = out["key"].map(m)
        fill = out["spk_index"].isna() & hit.notna()
        out.loc[fill, "spk_index"] = hit[fill].astype(bool).to_numpy()
        out.loc[fill, "spk_source"] = src
    return out


def _who_to_speaking(v) -> object:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return pd.NA
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    s = str(v).strip().lower()
    if s in ("self", "own", "person", "speaking", "true", "1", "yes", "brady", "watson", "speech"):
        return True
    if s in ("none", "nobody", "silent", "silence", "false", "0", "no", "quiet"):
        return False
    return pd.NA                                            # someone else, overlap, unknown


def find_audio(dense: Path = C.DENSE) -> pd.DataFrame:
    """Audio windows written for bursts, whatever layout the audio pass used: a table with a
    column of .wav paths (joined on class, person, time), or WAV files whose path names the
    person, the class (6 digits) and the burst time in ms (9 digits). Returns key, wav (absolute
    path), t0 (class-clock time of the first sample; NaN = unknown, taken as centred on the
    burst) and who (True = only this person speaks, False = nobody, NA = unknown)."""
    rows: list[dict] = []
    seen: set[str] = set()
    if dense.exists():
        tables = sorted((dense / "bursts").glob("*.parquet")) + sorted(
            f for f in dense.glob("*") if f.suffix in (".parquet", ".csv"))
        for f in tables:
            try:
                df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
            except Exception:  # noqa: BLE001
                continue
            wc = next((c for c in WAV_COLS if c in df.columns), None)
            if wc is None and "file" in df.columns and df["file"].astype(str).str.endswith(".wav").any():
                wc = "file"
            if wc is None or not {"class_id", "person", "t_s"} <= set(df.columns):
                continue
            df = df[df[wc].notna() & df[wc].astype(str).str.endswith(".wav")]
            if "audio" in df.columns:                     # the audio pass's own flag
                df = df[df["audio"].fillna(False).astype(bool)]
            tc = next((c for c in T0_COLS if c in df.columns), None)
            hc = next((c for c in WHO_COLS if c in df.columns), None)
            for d in df.to_dict("records"):
                key = burst_key(d["class_id"], d["person"], d["t_s"])
                p = Path(str(d[wc]))
                p = p if p.is_absolute() else (dense / p if (dense / p).exists() else f.parent / p)
                if key in seen or not p.exists():
                    continue
                t0 = float(d[tc]) if tc and pd.notna(d[tc]) else np.nan
                if np.isfinite(t0) and abs(t0) < 10 and float(d["t_s"]) > 20:
                    t0 = float(d["t_s"]) + t0                  # stored relative to the burst time
                rows.append({"key": key, "wav": str(p), "t0": t0,
                             "who": _who_to_speaking(d[hc]) if hc else pd.NA,
                             "speech_share": float(d["speech_share"]) if pd.notna(d.get("speech_share")) else np.nan,
                             "av_lag_s": float(d["av_lag_s"]) if pd.notna(d.get("av_lag_s")) else np.nan})
                seen.add(key)
        pat_c, pat_t = re.compile(r"(?<!\d)(\d{6})(?!\d)"), re.compile(r"(?<!\d)(\d{9})(?!\d)")
        for w in sorted(dense.rglob("*.wav")):
            parts = [s for s in w.relative_to(dense).parts]
            text = "/".join(parts)
            person = next((p for p in C.PEOPLE if p in text), None)
            cids, tms = pat_c.findall(text), pat_t.findall(text)
            if person is None or not cids or not tms:
                continue
            key = f"{int(cids[0])}_{person}_{tms[-1]}"
            if key in seen:
                continue
            t0, who = np.nan, pd.NA
            side = w.with_suffix(".json")
            if side.exists():
                try:
                    j = json.loads(side.read_text())
                    t0 = next((float(j[c]) for c in T0_COLS if c in j and j[c] is not None), np.nan)
                    who = next((_who_to_speaking(j[c]) for c in WHO_COLS if c in j), pd.NA)
                except Exception:  # noqa: BLE001
                    pass
            t_s = int(tms[-1]) / 1000
            if np.isfinite(t0) and abs(t0) < 10 and t_s > 20:
                t0 = t_s + t0
            rows.append({"key": key, "wav": str(w), "t0": t0, "who": who, "speech_share": np.nan,
                         "av_lag_s": np.nan})
            seen.add(key)
    return pd.DataFrame(rows, columns=["key", "wav", "t0", "who", "speech_share", "av_lag_s"])


def burst_table(dense: Path = C.DENSE, frames: pd.DataFrame | None = None) -> pd.DataFrame:
    ix = frames if frames is not None else load_frames_index(dense)
    g = ix.groupby("key", sort=False)
    b = g.agg(class_id=("class_id", "first"), person=("person", "first"), list=("list", "first"),
              t_s=("t_s", "first"), n_frames=("k", "size"), w=("w", "first"), h=("h", "first"),
              face_found=("face_h", lambda s: float(s.notna().mean()))).reset_index()
    sp = pd.read_csv(C.SPLIT_CSV) if C.SPLIT_CSV.exists() else pd.DataFrame(columns=["class_id", "split"])
    b["split"] = b["class_id"].map(sp.set_index("class_id")["split"]).fillna("none")
    b = speaking_labels(b)
    # the audio pass's label from the voice-event tables, for every burst it has seen (also those
    # whose audio was not kept because someone else spoke)
    lg = read_parquets(dense / "bursts")
    spk_log = pd.Series(pd.NA, index=b.index, dtype="boolean")
    if len(lg) and "speaking" in lg.columns:
        lg = lg[(lg["status"] == "written") & lg["speaking"].notna()]
        m = {burst_key(c, p, t): bool(s) for c, p, t, s in
             zip(lg["class_id"], lg["person"], lg["t_s"], lg["speaking"], strict=True)}
        spk_log = b["key"].map(m).astype("boolean")
    au = find_audio(dense)
    b = b.merge(au, on="key", how="left")
    b["has_audio"] = b["wav"].notna()
    who = b["who"].astype("boolean") if "who" in b else pd.Series(pd.NA, index=b.index, dtype="boolean")
    b["speaking"] = who.fillna(spk_log).fillna(b["spk_index"])
    b["label_source"] = np.where(who.notna() | spk_log.notna(), "voice_events", b["spk_source"])
    return b.sort_values(["person", "class_id", "t_s"]).reset_index(drop=True)


# --------------------------------------------------------------------------- crops


def smooth_boxes(f: pd.DataFrame, half: int = SMOOTH_HALF, mode: str = "smooth") -> pd.DataFrame:
    """One burst's frames (sorted by k) with face boxes smoothed over time: gaps interpolated,
    then a moving average of centre x, centre y and height over +-half frames (width follows the
    median aspect). mode='median': one box for the whole burst; 'frame': the detector's boxes."""
    f = f.sort_values("k").copy()
    if mode == "frame":
        return f
    cx = (f["face_x"] + f["face_w"] / 2).interpolate(limit_direction="both")
    cy = (f["face_y"] + f["face_h"] / 2).interpolate(limit_direction="both")
    fh = f["face_h"].interpolate(limit_direction="both")
    asp = float(np.nanmedian(f["face_w"] / f["face_h"])) if f["face_h"].notna().any() else 0.77
    if mode == "median":
        cx, cy, fh = (pd.Series(np.nanmedian(s), index=f.index) for s in (cx, cy, fh))
    else:
        win = 2 * half + 1
        cx, cy, fh = (s.rolling(win, center=True, min_periods=1).mean() for s in (cx, cy, fh))
    f["face_h"] = fh
    f["face_w"] = fh * asp
    f["face_x"] = cx - f["face_w"] / 2
    f["face_y"] = cy - fh / 2
    return f


def crop_burst(f: pd.DataFrame, dense: Path = C.DENSE, mode: str = "smooth") -> tuple[np.ndarray, pd.DataFrame]:
    """48 x 48 RGB crops of one burst's frames with the autoencoder crop rule. Returns the crops
    and the frame rows (sorted by k) with their crop fill."""
    import cv2

    from faces.ae import dataset as D
    f = smooth_boxes(f, mode=mode)
    if f["face_h"].isna().all():
        return np.zeros((0, D.RULE.size, D.RULE.size, 3), np.uint8), f.iloc[:0]
    # the label band: the burst's median start, never below h - 20 (dataset.label_top)
    ly = np.minimum(f["label_y0"].astype(float), f["h"].astype(float) - D.RULE.label_px)
    f["label_y0"] = float(np.nanmedian(ly))
    boxes = D.crop_boxes(f, D.RULE)
    out = np.zeros((len(f), D.RULE.size, D.RULE.size, 3), np.uint8)
    keep = np.ones(len(f), bool)
    for j, (ix, r) in enumerate(f.iterrows()):
        tile = cv2.imread(str(dense / r["file"]), cv2.IMREAD_COLOR)
        if tile is None:
            keep[j] = False
            continue
        b = boxes.loc[ix]
        out[j] = D.crop_image(tile, b["x0"], b["y0"], b["side"], float(r["label_y0"]), D.RULE)
    f = f.assign(fill=boxes["fill"].to_numpy())
    return out[keep], f[keep]


def build(dense: Path = C.DENSE, out: Path = CACHE, mode: str = "smooth", limit: int = 0) -> dict:
    """Crops of every burst frame into one preallocated array (memory: about 7 KB a frame)."""
    t0 = time.time()
    frames = load_frames_index(dense)
    bt = burst_table(dense, frames)
    if limit:
        bt = bt.groupby("person", group_keys=False).head(limit)
    by_key = dict(tuple(frames.groupby("key", sort=False)))
    n_max = int(sum(len(by_key[k]) for k in bt["key"]))
    from faces.ae.dataset import RULE
    images = np.zeros((n_max, RULE.size, RULE.size, 3), np.uint8)
    bid = np.zeros(n_max, np.int32)
    ks = np.zeros(n_max, np.int16)
    ts = np.zeros(n_max, np.float64)
    fill = np.zeros(len(bt))
    n = 0
    for i, r in enumerate(bt.itertuples()):
        x, f = crop_burst(by_key[r.key], dense, mode)
        if not len(x):
            continue
        m = len(x)
        images[n:n + m], bid[n:n + m] = x, i
        ks[n:n + m], ts[n:n + m] = f["k"].to_numpy(np.int16), f["frame_t_s"].to_numpy(np.float64)
        fill[i] = float(f["fill"].max())
        n += m
    bt["fill_max"] = fill
    bt["n_crops"] = np.bincount(bid[:n], minlength=len(bt))
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "bursts48.part.npz"
    np.savez_compressed(tmp, images=images[:n], burst=bid[:n], k=ks[:n], t=ts[:n],
                        meta=np.array(json.dumps({"mode": mode, "built": time.strftime("%Y-%m-%d %H:%M")})))
    tmp.replace(out / "bursts48.npz")
    bt.to_parquet(out / "bursts.parquet", index=False)
    for old in out.glob("codes_*.npz"):                 # codes of the old cache are stale
        old.unlink()
    return {"bursts": len(bt), "frames": n, "seconds": round(time.time() - t0, 1),
            "mb": round((out / "bursts48.npz").stat().st_size / 1e6, 1)}


def load_cache(cache: Path = CACHE) -> tuple[pd.DataFrame, dict]:
    p = cache / "bursts48.npz"
    if not p.exists():
        raise SystemExit("no burst cache: run `python -m talk.bursts build` first")
    z = np.load(p)
    bt = pd.read_parquet(cache / "bursts.parquet")
    return bt, {k: z[k] for k in ("images", "burst", "k", "t")}


def load_meta(cache: Path = CACHE) -> tuple[pd.DataFrame, dict]:
    """The burst table and the per-frame arrays without the images (small)."""
    z = np.load(cache / "bursts48.npz")
    return pd.read_parquet(cache / "bursts.parquet"), {k: z[k] for k in ("burst", "k", "t")}


def codes(spec: str, cache: Path = CACHE, allow_partial: bool = False, face: C.Face | None = None) -> np.ndarray:
    """Codes of every cached burst frame under autoencoder `spec`, computed once and cached.
    The two-decoder model's shared encoder needs no person."""
    p = cache / f"codes_{spec}.npz"
    src = cache / "bursts48.npz"
    face = face or C.Face(spec, allow_partial=allow_partial)
    sig = weights_signature(spec)
    if p.exists() and p.stat().st_mtime >= src.stat().st_mtime:
        z = np.load(p)
        if "sig" in z and str(z["sig"]) == sig:          # the same crops and the same weights
            return z["z"]
    imgs = np.load(src)["images"]
    z = face.encode(imgs)
    del imgs
    np.savez(p, z=z, sig=np.array(sig))
    return z


def weights_signature(spec: str) -> str:
    """Which weights a code cache came from: the run folder, file size and modification time."""
    name, _k = C.parse_spec(spec)
    f = C.RUNS / ("pca" if name == "pca" else spec) / ("pca.pt" if name == "pca" else "best.pt")
    st = f.stat() if f.exists() else None
    return f"{f}|{st.st_size if st else 0}|{int(st.st_mtime) if st else 0}"


# --------------------------------------------------------------------------- CLI


def status(dense: Path = C.DENSE) -> pd.DataFrame:
    bt = burst_table(dense)
    t = bt.assign(spk=bt["speaking"].fillna(False).astype(bool))
    tab = t.groupby(["person", "split"]).agg(bursts=("key", "size"), speaking=("spk", "sum"),
                                             with_audio=("has_audio", "sum"),
                                             speaking_with_audio=("spk", lambda s: int((s & t.loc[s.index, "has_audio"]).sum())))
    return tab


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    b = sub.add_parser("build")
    b.add_argument("--mode", default="smooth", choices=["smooth", "median", "frame"])
    b.add_argument("--limit", type=int, default=0, help="first N bursts per person (a test)")
    c = sub.add_parser("codes")
    c.add_argument("--ae", default="conv_k64")
    c.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args(argv)
    C.threads(2)
    if a.cmd == "status":
        print(status().to_string())
    elif a.cmd == "build":
        print(json.dumps(build(mode=a.mode, limit=a.limit), indent=1))
    elif a.cmd == "codes":
        z = codes(a.ae, allow_partial=a.allow_partial)
        print(f"{a.ae}: {z.shape[0]} frames x {z.shape[1]} codes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
