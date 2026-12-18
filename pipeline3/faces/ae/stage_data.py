"""Training arrays from the main-stage video (96 x 96 or 128 x 128): the higher-resolution ladder.

    ../.venv/bin/python -m faces.ae.stage_data --dry-run          # counts, face sizes, no image read
    ../.venv/bin/python -m faces.ae.stage_data --size 96          # private/faces/ae_data/stage96.npz

Reads `private/faces_stage_dense/` (every main-stage frame of the two people at 24 fps: 160 x 160
face-centred crops, one index row per frame) and writes a cache with the same keys as the strip
cache (`faces48.npz`), so train.py and evaluate.py use it unchanged.

* Crop: the strip cache's rule (square side 1.3 x face height, centre raised 0.1 x height, as
  in dataset.py). The extraction (talk/stagedense.py) saves the face box plus 30% of its size on
  every side, square, resized to 160 px, so the face box is 160 / 1.6 = 100 px high in every
  crop whoever it is (`face_w` in the index is in source-video pixels). The rule's square is then
  130 px at (15, 5) of each crop; resized by area averaging. (`--crop legacy` reproduces the first
  build of 15 Dec, which read face_w as crop pixels: mostly the whole 160 px crop, a tighter
  square for about a quarter of one person's frames. The meta records which.)
* Dropped: frames with a hand over the mouth or a drawn overlay (`overlay`), face score < 0.7,
  and anything the camera-off record (private/faces/camera_off.csv) covers: a class it drops
  whole, or within 4 s of a camera-off strip tile of that person.
* Thinning: consecutive frames 1/24 s apart are near copies. Every `thin`-th frame of each clip
  is kept (default 3, 8 per second); the report gives raw, kept and effective counts (seconds of
  video, clips).
* Split: by whole class where a person has at least 3 classes (brady). Otherwise (watson: one
  class) by time: each clip is cut into contiguous blocks of `block_s` seconds; every 5th block
  is test, the next one validation, the rest train, and frames within `gap_s` of a block edge
  are dropped, so no held-out frame has a near copy in training. His test is then the SAME
  session as his training: the meta says so, and so must any result that uses it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from faces import camera_off as CO

from .dataset import DATA_DIR, P3, PEOPLE, SPLITS

ROOT = P3 / "private" / "faces_stage_dense"


@dataclass(frozen=True)
class StageRule:
    size: int = 96
    side: float = 1.3            # as dataset.CropRule
    lift: float = 0.10
    aspect: float = 0.77         # face-box width / height (YuNet, measured on the strip crops)
    thin: int = 3
    min_score: float = 0.70
    min_class_split: int = 3     # a person with fewer classes is split by time blocks
    test_frac: float = 0.2
    val_frac: float = 0.15
    block_s: float = 5.0
    gap_s: float = 0.5
    crop: str = "rule"           # "rule" (the extraction's geometry) or "legacy" (first build)
    margin: float = 0.30         # the extraction's margin on each side of the face box


def load_index(root: Path = ROOT) -> pd.DataFrame:
    fs = sorted((root / "index").glob("*.parquet"))
    if not fs:
        raise SystemExit(f"no index under {root / 'index'}")
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    for c in ("person", "file"):
        df[c] = df[c].astype(object)
    df["class_id"] = df["class_id"].astype(int)
    df["clip"] = df["class_id"].astype(str) + "/" + (df["clip_start_s"] * 1000).round().astype(int).astype(str)
    return df.sort_values(["person", "class_id", "clip_start_s", "frame_t_s"], kind="stable").reset_index(drop=True)


def crop_box(src: int, face_w: float, rule: StageRule, face_h: float | None = None,
             cx: float | None = None, cy: float | None = None) -> tuple[float, float, float]:
    """(x0, y0, side) of the rule's square in a src x src face-centred crop. "rule": the face
    box is src / (1 + 2 margin) high in the crop (the extraction's square is 1.6 x the box's
    larger side, and the detector's boxes are taller than wide), centred. "legacy": the first
    build's reading, face_w taken as crop pixels."""
    if rule.crop == "rule":
        fh = src / (1 + 2 * rule.margin)
        side = rule.side * fh
        return src / 2 - side / 2, src / 2 - rule.lift * fh - side / 2, side
    fh = face_h if face_h and np.isfinite(face_h) else face_w / rule.aspect
    side = min(float(src), rule.side * fh)
    cx = src / 2 if cx is None else cx
    cy = (src / 2 if cy is None else cy) - rule.lift * fh
    return cx - side / 2, cy - side / 2, side


def crop_stage(img: np.ndarray, x0: float, y0: float, side: float, size: int) -> np.ndarray:
    """The square (float coordinates) as RGB uint8 size x size; pixels beyond the crop repeat
    its edge."""
    s = side / size
    M = np.array([[s, 0, x0 + 0.5 * s - 0.5], [0, s, y0 + 0.5 * s - 0.5]], np.float32)
    work = max(size, int(np.ceil(side)))
    if work != size:                                      # shrink by area: render at native first
        s2 = side / work
        M = np.array([[s2, 0, x0 + 0.5 * s2 - 0.5], [0, s2, y0 + 0.5 * s2 - 0.5]], np.float32)
    out = cv2.warpAffine(img, M, (work, work), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    if work != size:
        out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(out[..., ::-1])


def guard(df: pd.DataFrame, faces_dir: Path = P3 / "private" / "faces") -> np.ndarray:
    """True where the camera-off record covers the frame (stage: camera-off moments only)."""
    rec_path = faces_dir / "camera_off.csv"
    if not rec_path.exists():
        return np.zeros(len(df), bool)
    rec = pd.read_csv(rec_path)
    rec["flagged"] = rec["why"] == "camera off"
    whole = {(p, int(c)) for p, c in zip(rec.loc[rec["whole_class"].astype(bool), "person"],
                                        rec.loc[rec["whole_class"].astype(bool), "class_id"])}
    _, times = CO.windows(rec)
    return CO.hit(df["person"], df["class_id"], df["frame_t_s"], whole, times)


def split_frames(df: pd.DataFrame, rule: StageRule, seed: int = 0) -> tuple[pd.Series, dict]:
    """A split per frame ('train' / 'val' / 'test', or 'gap' to drop) and how each person was
    split."""
    split = pd.Series("train", index=df.index, dtype=object)
    how: dict = {}
    rng = np.random.default_rng(seed)
    for p, g in df.groupby("person"):
        classes = np.array(sorted(g["class_id"].unique()))
        if len(classes) >= rule.min_class_split:
            order = rng.permutation(classes)
            n_test = max(1, int(round(rule.test_frac * len(classes))))
            n_val = max(1, int(round(rule.val_frac * len(classes))))
            test, val = set(order[:n_test]), set(order[n_test:n_test + n_val])
            split[g.index[g["class_id"].isin(test)]] = "test"
            split[g.index[g["class_id"].isin(val)]] = "val"
            how[p] = {"by": "class", "test_classes": sorted(int(c) for c in test),
                      "val_classes": sorted(int(c) for c in val), "classes": len(classes)}
            continue
        def lab(b):                                         # every 5th block test, next val
            return "test" if b % 5 == 2 else ("val" if b % 5 == 4 else "train")

        offset = 0
        for _, c in g.groupby("clip"):
            rel = c["frame_t_s"].to_numpy(float) - c["frame_t_s"].min()
            blk = np.floor(rel / rule.block_s).astype(int)
            last = int(blk.max())
            pos = rel - blk * rule.block_s                     # time within its block
            out = []
            for b_, t_in in zip(blk, pos):
                me = lab(b_ + offset)
                near_prev = b_ > 0 and t_in < rule.gap_s and lab(b_ - 1 + offset) != me
                near_next = b_ < last and rule.block_s - t_in < rule.gap_s and lab(b_ + 1 + offset) != me
                out.append("gap" if near_prev or near_next else me)
            split[c.index] = out
            offset += last + 1                                 # blocks keep counting across clips
        how[p] = {"by": "time blocks within one session" if g["class_id"].nunique() == 1 else "time blocks",
                  "classes": int(g["class_id"].nunique()), "block_s": rule.block_s, "gap_s": rule.gap_s,
                  "note": "held-out frames come from the same session as the training frames"}
    return split, how


def build(root: Path = ROOT, out: Path | None = None, rule: StageRule = StageRule(), seed: int = 0,
          dry_run: bool = False) -> dict:
    df = load_index(root)
    n_raw = df.groupby("person").size().to_dict()
    drop = {
        "camera_off_guard": guard(df),
        "low_score": df["face_score"].fillna(0).to_numpy() < rule.min_score,
        "hand_over_mouth": df.get("hand_over_mouth", pd.Series(False, index=df.index)).fillna(False).astype(bool).to_numpy(),
        "overlay": df.get("overlay", pd.Series(False, index=df.index)).fillna(False).astype(bool).to_numpy(),
    }
    bad = np.zeros(len(df), bool)
    dropped = {}
    for k, m in drop.items():
        dropped[k] = {p: int((m & ~bad)[df["person"].to_numpy() == p].sum()) for p in PEOPLE}
        bad |= m
    df = df[~bad].copy()
    df["split"], how = split_frames(df, rule, seed)
    gap = df["split"] == "gap"
    dropped["block_edges"] = {p: int((gap & (df["person"] == p)).sum()) for p in PEOPLE}
    df = df[~gap]
    kept = df[(df["k"] % rule.thin) == 0].copy()                      # every thin-th frame of a clip
    face_px = kept["face_w"].to_numpy(float) / rule.aspect           # source-video pixels
    native = np.minimum(160.0, rule.side * face_px)               # the rule's square, source px
    rep = {
        "rule": asdict(rule), "seed": seed, "split_by": how, "raw_frames": n_raw, "dropped": dropped,
        "frames_after_filters": df.groupby("person").size().to_dict(),
        "cached": {p: {s: int(((kept["person"] == p) & (kept["split"] == s)).sum()) for s in SPLITS} for p in PEOPLE},
        "effective": {p: {"clips": int(kept.loc[kept["person"] == p, "clip"].nunique()),
                          "seconds_of_video": round(float(df.loc[df["person"] == p].shape[0] / 24.0), 1),
                          "classes": int(kept.loc[kept["person"] == p, "class_id"].nunique())} for p in PEOPLE},
        "face_w_px": {p: [round(float(v), 1) for v in kept.loc[kept["person"] == p, "face_w"].quantile([.1, .5, .9])]
                      for p in PEOPLE if (kept["person"] == p).any()},
        "native_crop_px": [round(float(v), 1) for v in np.quantile(native, [.1, .5, .9])] if len(native) else [],
        "supports_128": bool(len(native) and np.quantile(native, 0.25) >= 128),
        "crop": rule.crop,
    }
    if dry_run:
        return rep
    t0 = time.time()
    images = np.zeros((len(kept), rule.size, rule.size, 3), np.uint8)
    fill = np.zeros(len(kept), np.float32)
    for i, r in enumerate(kept.itertuples()):
        img = cv2.imread(str(root / r.file), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"frame missing: row {i}")
        src = img.shape[0]
        x0, y0, side = crop_box(src, float(r.face_w), rule)
        images[i] = crop_stage(img, x0, y0, side, rule.size)
        fill[i] = max(0.0, -x0, -y0, x0 + side - src, y0 + side - src) / side
    if rule.crop == "rule":                                        # as the strip cache's rule
        half_w = rule.aspect / (2 * rule.side)
        face_box = (0.5 - half_w, 0.5 + (rule.lift - 0.5) / rule.side,
                    0.5 + half_w, 0.5 + (rule.lift + 0.5) / rule.side)
    else:
        med_w = float(np.median(kept["face_w"])) if len(kept) else 100.0
        med_side = min(160.0, rule.side * med_w / rule.aspect)
        half_w = med_w / (2 * med_side)
        fh = med_w / rule.aspect
        top = 0.5 + (rule.lift * fh - fh / 2) / med_side
        face_box = (0.5 - half_w, top, 0.5 + half_w, top + fh / med_side)
    meta = dict(rep, people=list(PEOPLE), splits=list(SPLITS), face_box=face_box, source="main stage, 24 fps",
                built=time.strftime("%Y-%m-%d %H:%M"))
    out = out or DATA_DIR / f"stage{rule.size}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(
        tmp, images=images, person=kept["person"].map({p: i for i, p in enumerate(PEOPLE)}).to_numpy(np.int8),
        class_id=kept["class_id"].to_numpy(np.int32),
        split=kept["split"].map({s: i for i, s in enumerate(SPLITS)}).to_numpy(np.int8),
        t_s=kept["frame_t_s"].to_numpy(np.float32), speaking=kept["speaking"].fillna(False).astype(bool).to_numpy(),
        ring=np.zeros(len(kept), bool), face_px=face_px.astype(np.float32), crop_px=native.astype(np.float32),
        fill=fill, sharp_face=kept["sharp_face"].to_numpy(np.float32),
        clip=kept["clip"].astype(str).to_numpy(), meta=np.array(json.dumps(meta, default=float)))
    tmp.replace(out)
    rep["npz_mb"] = round(out.stat().st_size / 1e6, 1)
    rep["seconds"] = round(time.time() - t0, 1)
    out.with_name(out.stem + "_build.json").write_text(json.dumps(rep, indent=1, default=float))
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--thin", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop", choices=["rule", "legacy"], default="rule")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    rep = build(a.root, a.out, StageRule(size=a.size, thin=a.thin, crop=a.crop), a.seed, a.dry_run)
    print(json.dumps(rep, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
