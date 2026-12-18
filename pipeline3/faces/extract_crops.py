"""Colour crops of exactly two people, Brady and Watson, from Forum class recordings.

Each class recording is streamed once (ffmpeg, video only, never stored) at one frame every
`--every` seconds. Every frame lives in memory only. From each frame this keeps:

* **Brady's strip tile**: the tile pipeline 1 identified by his name label (`ncc_me == 1` in
  `hand_tiles`), cropped in colour at native size.
* **Watson's strip tile**: the leftmost strip tile, in the time spans where the speaking ring
  shows that the leftmost tile is the professor (`watson_spans`). Forum logs every
  participant's microphone except the professor's, so a ring on a single tile with no logged
  voice event nearby is the professor speaking. Checked per 5-minute window, so a reorder of
  the strip would drop the window instead of saving someone else.
* **Main-stage faces** (`--stage-only`, a separate run written to `private/faces_stage/`;
  keyframes only by default, about one every 10 s). A stage face of at least
  `--min-stage-px` pixels is kept only when all of these hold:
  (1) the person's reference tile is found IN THAT FRAME by their name label (templates
  learnt from the class's own strip crops), so a reordered strip cannot lend another
  person's tile; (2) the stage face, with its surroundings and scaled down, matches that
  tile better than every other tile by >= 0.10 (colour normalised cross-correlation);
  (3) its SFace embedding is >= 0.60 cosine to the person's confident stage references from
  the same class (never itself) and >= 0.25 above the other person's; (4) its roll and yaw
  agree with the face in the person's tile at the same moment (same video feed).
  Everything else is dropped in memory. Validated on one CS156 class, 15 Dec 2026.

* **Dense bursts** (`--bursts LIST.csv ...`): one person's strip tile in EVERY frame (24 fps)
  of t +- 0.6 s, JPEG 95, under `private/faces_dense/<person>/<class_id>/<t_ms>/f_<k>.jpg`,
  for multi-frame fusion. The box is pipeline 1's stored box, which must be the same at the
  scan samples just before and after the burst; every frame must carry the person's name
  label (frames that fail are never written; more than 2 drop the burst). Then an audio pass
  writes `<t_ms>/audio.wav` (mono 24 kHz 16-bit, t +- 1.0 s, cut to the sample from the stream
  timestamps) only when nobody else speaks within that window +- 0.5 s (the voice clips' rule).
  Lists: `--make-burst-lists` (pairs with a stage face; stills from the cleaned strip index),
  `--make-speaking-stills` (speaking-alone moments). Indexes: `faces_dense/index/<cid>.parquet`
  (one row per frame) and `faces_dense/bursts/<cid>.parquet` (one row per burst: status, audio).

Nothing about other people is written: no crop, no embedding, no name, no audio with another
voice in it. Crops are JPEG
(quality 92) at native resolution under `private/faces/<person>/<class_id>/`, with one
parquet index per class under `private/faces/index/`. A class whose index exists is skipped,
so the run can be stopped and restarted.

Usage (from the repo root):

    .venv/bin/python pipeline3/faces/extract_crops.py --watson-classes --workers 4
    .venv/bin/python pipeline3/faces/extract_crops.py --brady-extra 40 --seed 0 --workers 4
    .venv/bin/python pipeline3/faces/extract_crops.py --watson-classes --course CS156 \
        --stage-only --workers 1                                   # main-stage faces
    .venv/bin/python pipeline3/faces/extract_crops.py --make-burst-lists       # dense bursts
    .venv/bin/python pipeline3/faces/extract_crops.py --bursts \
        pipeline3/private/faces_dense/lists/pairs.csv pipeline3/private/faces_dense/lists/stills.csv
    .venv/bin/python pipeline3/faces/extract_crops.py <class_id> --list   # the plan only

Signed URLs, cookies, names and user ids are never printed or written.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing
import re
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
P1_DIR = REPO / "pipeline1"
TABLES_DIR = P1_DIR / "data" / "tables"
OUT_DIR = REPO / "pipeline3" / "private" / "faces"
STAGE_OUT_DIR = REPO / "pipeline3" / "private" / "faces_stage"
MODELS_DIR = REPO / "pipeline3" / "private" / "models"
YUNET_FILE = "face_detection_yunet_2023mar.onnx"
SFACE_FILE = "face_recognition_sface_2021dec.onnx"

BRADY, WATSON = "brady", "watson"
PEOPLE = (BRADY, WATSON)
STRIP, STAGE = "strip", "stage"

log = logging.getLogger("faces")


# --------------------------------------------------------------------------- settings


@dataclass(frozen=True)
class Config:
    every_s: float = 2.0             # one frame every 2 s of video
    jpeg_quality: int = 92
    ring_min: float = 0.30           # border share of a ringed tile (pipeline 1's border_min)
    left_x0_max: int = 12            # the leftmost tile starts within 12 px of the frame edge
    voice_pad_s: float = 1.0         # "no logged voice event" = none within this many seconds
    # Watson's tile: class-level and window-level ring evidence
    w_min_quiet: int = 200           # class needs this many quiet single-ring frames ...
    w_class_share: float = 0.90      # ... with the leftmost tile ringed in this share
    w_window_s: float = 300.0
    w_window_min: int = 10           # a window with this much evidence is judged on it ...
    w_window_share: float = 0.60     # ... and kept when the leftmost share reaches this
    w_pad_s: float = 60.0            # keep this far before the first / after the last evidence
    # Brady's tile: pipeline 1's ring check on read frames
    b_track_min: float = 0.90
    # strip tiles
    tile_upscale: int = 3            # YuNet runs on the tile scaled up 3x
    tile_det_score: float = 0.5
    skip_hand_icon: bool = False     # the corner icon is flagged in the index, not dropped
    # stage faces (only in --stage-only runs; thresholds validated on one CS156 class, 15 Dec)
    stage: bool = False
    keyframes: bool = False          # decode keyframes only (about one every 10 s)
    stage_min_px: int = 48           # face width in full-frame pixels
    stage_det_scale: float = 0.5     # YuNet runs on the stage at half size
    stage_det_score: float = 0.7
    stage_margin: float = 0.30       # crop = face box + 30% of its size on every side
    match_strip_face_px: tuple[float, float] = (8.0, 30.0)   # face width range in the strip
    match_pre_margin: float = 0.05   # kept in memory only when the match beats others by this
    match_ref_margin: float = 0.15   # a confident reference
    match_margin: float = 0.10       # attributed (together with the SFace and pose checks)
    match_min_ncc: float = 0.60
    sface_min: float = 0.60          # cosine to the person's reference centroid
    sface_gap: float = 0.25          # ... and this much above the other person's centroid
    min_refs: int = 5
    pose_max_roll: float = 6.0       # stage face and the person's strip-tile face: same roll ...
    pose_max_yaw: float = 0.25       # ... and the same yaw (nose offset / eye distance)
    # name-label check of the reference tile (same rule as faces/ae/dataset.py)
    label_px: int = 20
    label_min: float = 0.80
    label_width_tol: float = 0.20
    label_min_crops: int = 30
    # tile consistency (a crop unlike the person's other crops in the class is dropped)
    consistency_min: float = -1.0    # off until measured; see README
    log_every_s: float = 900.0


CFG = Config()


# --------------------------------------------------------------------------- small helpers


def inside(t: np.ndarray, spans: Iterable[tuple[float, float]]) -> np.ndarray:
    """Bool mask: t falls inside any [a, b] span (spans may overlap)."""
    t = np.asarray(t, dtype=float)
    sp = sorted((float(a), float(b)) for a, b in spans)
    if not sp:
        return np.zeros(len(t), bool)
    a = np.array([s[0] for s in sp])
    b = np.maximum.accumulate(np.array([s[1] for s in sp]))
    k = np.searchsorted(a, t, side="right") - 1
    return (k >= 0) & (t <= b[np.clip(k, 0, None)])


def merge_spans(spans: Iterable[tuple[float, float]], gap: float = 0.0) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted((float(a), float(b)) for a, b in spans):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def subtract_spans(spans, cut) -> list[tuple[float, float]]:
    out = []
    cut = merge_spans(cut)
    for a, b in spans:
        cur = a
        for c, d in cut:
            if d <= cur or c >= b:
                continue
            if c > cur:
                out.append((cur, c))
            cur = max(cur, d)
        if cur < b:
            out.append((cur, b))
    return out


def lapvar(img: np.ndarray) -> float:
    """Sharpness: variance of the Laplacian of the grey image (NaN when empty)."""
    if img is None or img.size == 0 or min(img.shape[:2]) < 3:
        return float("nan")
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def short_error(exc: BaseException, limit: int = 160) -> str:
    """Exception text safe to print: URL query strings removed, then truncated."""
    import re

    text = f"{type(exc).__name__}: {exc}"
    text = re.sub(r"((?:https?|s3)://[^\s'\"<>?#]+)\?[^\s'\"<>#]*", r"\1?<redacted>", text)
    text = re.sub(r"https?://\S+", "<url>", text)
    return text[:limit]


# --------------------------------------------------------------------------- pipeline 1 data


def _oncue():
    """pipeline1's package (imported, never edited)."""
    if str(P1_DIR) not in sys.path:
        sys.path.insert(0, str(P1_DIR))
    import oncue  # noqa: F401
    from oncue import config, events, hands

    return hands, config, events


def hand_tiles_path(cid: int, tables_dir: Path = TABLES_DIR) -> Path:
    return tables_dir / "hand_tiles" / f"{int(cid)}.parquet"


@dataclass
class ClassData:
    class_id: int
    tiles: pd.DataFrame                       # hand_tiles rows with tile_idx >= 0
    voice: pd.DataFrame                       # this class's voice events
    breakouts: list[tuple[float, float]]
    T_end: float
    tile_status: str | None = None
    track_valid_share: float = float("nan")
    people: tuple[str, ...] = PEOPLE


TILE_COLS = ["pts_s", "tile_idx", "x0", "x1", "y0", "y1", "border", "ncc_me", "frac_hand_s1",
             "overlay"]


def breakout_spans(segments: pd.DataFrame | None, T_end: float) -> list[tuple[float, float]]:
    """[start, next segment start) of every breakout segment (pipeline 1's rule)."""
    if segments is None or not len(segments):
        return []
    s = segments.sort_values("start_s")
    starts = s["start_s"].to_numpy(float)
    ends = np.r_[starts[1:], T_end]
    return [(float(a), float(b)) for a, b, k in zip(starts, ends, s["seg_type"], strict=True)
            if k == "breakout"]


def load_class(cid: int, people: tuple[str, ...] = PEOPLE, tables_dir: Path = TABLES_DIR
               ) -> ClassData:
    cid = int(cid)
    ht = pd.read_parquet(hand_tiles_path(cid, tables_dir), columns=TILE_COLS)
    ht = ht[ht["tile_idx"] >= 0].reset_index(drop=True)
    voice = pd.read_parquet(tables_dir / "voice.parquet",
                            filters=[("class_id", "==", cid)])
    segs = pd.read_parquet(tables_dir / "segments.parquet", filters=[("class_id", "==", cid)])
    classes = pd.read_parquet(tables_dir / "classes.parquet")
    row = classes[classes["class_id"] == cid]
    T_end = float(row["T_end_s"].iloc[0]) if len(row) and pd.notna(row["T_end_s"].iloc[0]) \
        else float(ht["pts_s"].max() if len(ht) else 0.0)
    status = row["tile_status"].iloc[0] if len(row) else None
    qc_path = tables_dir / "hand_qc.parquet"
    share = float("nan")
    if qc_path.exists():
        qc = pd.read_parquet(qc_path, columns=["class_id", "track_valid_share", "tile_status"])
        q = qc[qc["class_id"] == cid]
        if len(q):
            share = float(q["track_valid_share"].iloc[0]) if pd.notna(
                q["track_valid_share"].iloc[0]) else float("nan")
            if status is None or pd.isna(status):
                status = q["tile_status"].iloc[0]
    return ClassData(cid, ht, voice, breakout_spans(segs, T_end), T_end,
                     None if status is None or pd.isna(status) else str(status), share, people)


# --------------------------------------------------------------------------- who is where


def brady_allowed(tile_status: str | None, track_valid_share: float, cfg: Config = CFG
                  ) -> tuple[bool, str]:
    """Brady's tile is used when pipeline 1 located it and its ring check (on frames where his
    tile was read) did not fail. A NaN check (he never spoke alone) is accepted: the label
    match itself had 0 wrong tiles in the pilot."""
    if tile_status not in ("located", "unlocated"):
        return False, f"tile_status={tile_status}"
    if not math.isnan(track_valid_share) and track_valid_share < cfg.b_track_min:
        return False, f"ring_check={track_valid_share:.2f}"
    return True, "ok"


def watson_spans(tiles: pd.DataFrame, voice: pd.DataFrame, cfg: Config = CFG
                 ) -> tuple[list[tuple[float, float]], dict]:
    """Time spans in which the leftmost strip tile is Watson's, with the evidence.

    Evidence frames ("quiet rings"): exactly one tile carries the speaking ring and no logged
    voice event (students' and Brady's microphones; Forum never logs the professor's) lies
    within ±voice_pad_s. The professor is then the one speaking. The class is accepted when
    the leftmost tile carries >= w_class_share of these rings (n >= w_min_quiet). Each
    w_window_s window is then judged on its own evidence (>= w_window_share leftmost when it
    has >= w_window_min frames); a window without enough evidence is kept only when its
    nearest judged windows on both sides were kept. Spans start w_pad_s before the first
    and end w_pad_s after the last leftmost quiet ring. This does not use the diarized
    professor turns, which are doubtful in some classes."""
    info: dict = {"n_quiet": 0, "share_left": float("nan"), "n_windows": 0, "n_windows_kept": 0,
                  "n_windows_bad": 0, "reason": ""}
    t = tiles[tiles["tile_idx"] >= 0]
    rung = t[t["border"].fillna(0).to_numpy(float) >= cfg.ring_min]
    n_rung = rung.groupby("pts_s")["tile_idx"].transform("size")
    one = rung[n_rung.to_numpy() == 1]
    logged = voice[voice["role"] != "prof"] if len(voice) else voice
    spans = list(zip(logged["start_s"] - cfg.voice_pad_s, logged["end_s"] + cfg.voice_pad_s,
                     strict=True)) if len(logged) else []
    quiet = one[~inside(one["pts_s"].to_numpy(float), spans)]
    left = (quiet["x0"].to_numpy() <= cfg.left_x0_max) & (quiet["ncc_me"].fillna(0).to_numpy() < 1)
    info["n_quiet"] = int(len(quiet))
    if len(quiet) < cfg.w_min_quiet:
        info["reason"] = f"too few quiet rings ({len(quiet)})"
        return [], info
    share = float(left.mean())
    info["share_left"] = round(share, 4)
    if share < cfg.w_class_share:
        info["reason"] = f"leftmost tile ringed in only {share:.0%} of quiet rings"
        return [], info
    tq = quiet["pts_s"].to_numpy(float)
    t_end = float(t["pts_s"].max()) if len(t) else 0.0
    n_win = int(t_end // cfg.w_window_s) + 1
    win = (tq // cfg.w_window_s).astype(int)
    n = np.bincount(win, minlength=n_win)
    nl = np.bincount(win, weights=left.astype(float), minlength=n_win)
    status = np.where(n < cfg.w_window_min, 0,
                      np.where(nl >= cfg.w_window_share * np.maximum(n, 1), 1, -1))
    kept = status.copy()
    judged = np.flatnonzero(status != 0)
    for i in np.flatnonzero(status == 0):
        before, after = judged[judged < i], judged[judged > i]
        sides = [status[before[-1]]] if len(before) else []
        sides += [status[after[0]]] if len(after) else []
        kept[i] = 1 if sides and all(s == 1 for s in sides) else -1
    first, last = float(tq[left].min()), float(tq[left].max())
    lo, hi = first - cfg.w_pad_s, last + cfg.w_pad_s
    out = []
    for i in np.flatnonzero(kept == 1):
        a, b = max(lo, i * cfg.w_window_s), min(hi, (i + 1) * cfg.w_window_s)
        if b > a:
            out.append((a, b))
    out = merge_spans(out)
    info.update(n_windows=int(n_win), n_windows_kept=int((kept == 1).sum()),
                n_windows_bad=int((status == -1).sum()), reason="ok" if out else "no window kept",
                first_s=round(first, 1), last_s=round(last, 1))
    return out, info


def speaking_spans(voice: pd.DataFrame, person: str) -> list[tuple[float, float]]:
    """Voice events of the person: Brady's own (logged by Forum, main room) or the professor's
    (diarized from the transcript: `inferred`)."""
    if not len(voice):
        return []
    if person == BRADY:
        v = voice[(voice["role"] == "me") & voice["room_main"].astype(bool)]
    else:
        v = voice[voice["role"] == "prof"]
    return list(zip(v["start_s"].astype(float), v["end_s"].astype(float), strict=True))


class TileIndex:
    """Stored strip tiles by sample time (pipeline 1 sampled at 2 fps on the same clock)."""

    def __init__(self, tiles: pd.DataFrame):
        self.by_key: dict[int, dict[str, np.ndarray]] = {}
        if not len(tiles):
            return
        tiles = tiles.sort_values(["pts_s", "tile_idx"], kind="stable")
        keys = np.round(tiles["pts_s"].to_numpy(float) * 2).astype(np.int64)
        cols = {c: tiles[c].to_numpy() for c in TILE_COLS if c != "pts_s"}
        cut = np.flatnonzero(np.diff(keys)) + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(keys)], strict=True):
            self.by_key[int(keys[a])] = {c: v[a:b] for c, v in cols.items()}

    def at(self, t: float) -> dict[str, np.ndarray] | None:
        k = round(t * 2)
        for d in (0, -1, 1):
            g = self.by_key.get(k + d)
            if g is not None:
                return g
        return None

    def covered_spans(self, merge_gap_s: float = 120.0) -> list[tuple[float, float]]:
        """Where the strip was seen (gaps up to merge_gap_s bridged)."""
        if not self.by_key:
            return []
        t = np.array(sorted(self.by_key)) / 2.0
        return merge_spans([(x, x + 0.5) for x in t], gap=merge_gap_s)


# --------------------------------------------------------------------------- pixels


class Models:
    """YuNet (detection) and SFace (embeddings), one set per process."""

    def __init__(self, models_dir: Path = MODELS_DIR, need_sface: bool = True):
        y = models_dir / YUNET_FILE
        if not y.exists():
            raise FileNotFoundError(f"missing model {y.name} in {models_dir}")
        self.yunet = cv2.FaceDetectorYN.create(str(y), "", (320, 320), 0.5, 0.3, 500)
        self.sface = None
        if need_sface:
            s = models_dir / SFACE_FILE
            if not s.exists():
                raise FileNotFoundError(f"missing model {s.name} in {models_dir}")
            self.sface = cv2.FaceRecognizerSF.create(str(s), "")

    def detect(self, img: np.ndarray, scale: float = 1.0, score: float = 0.5) -> np.ndarray:
        """YuNet faces (n, 15) in `img` coordinates: x, y, w, h, 5 landmarks, score."""
        if img.size == 0 or min(img.shape[:2]) < 8:
            return np.zeros((0, 15), np.float32)
        small = img if scale == 1 else cv2.resize(img, None, fx=scale, fy=scale,
                                                  interpolation=cv2.INTER_AREA if scale < 1
                                                  else cv2.INTER_CUBIC)
        self.yunet.setInputSize((small.shape[1], small.shape[0]))
        self.yunet.setScoreThreshold(score)
        _, faces = self.yunet.detect(small)
        if faces is None:
            return np.zeros((0, 15), np.float32)
        faces = faces.astype(np.float32).copy()
        faces[:, :14] /= scale
        return faces

    def embed(self, frame: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        e = self.sface.feature(self.sface.alignCrop(frame, face_row)).ravel().astype(np.float32)
        return e / max(float(np.linalg.norm(e)), 1e-9)


LABEL_SEARCH_FRAC = 0.40         # the name sits in the bottom 40% of a tile
LABEL_DEFAULT_FRAC = 0.22        # fallback band when no label text is found
LABEL_S_MAX, LABEL_V_MIN = 40, 225


def label_band_top(tile: np.ndarray) -> tuple[int, str]:
    """First row of the name-label band in a strip tile (rows >= it hold the label), and how
    it was found. The label is near-white text near the bottom: the lowest run of rows with
    white text (1-row gaps bridged) inside the bottom 40%, 1 px of margin above it."""
    h, w = tile.shape[:2]
    y_from = int(h * (1 - LABEL_SEARCH_FRAC))
    region = tile[y_from:h, 2:max(3, w - 2)]
    hsv = cv2.cvtColor(np.ascontiguousarray(region), cv2.COLOR_BGR2HSV)
    white = (hsv[..., 1] < LABEL_S_MAX) & (hsv[..., 2] > LABEL_V_MIN)
    rows = white.sum(axis=1) >= 2
    idx = np.flatnonzero(rows)
    default = h - round(LABEL_DEFAULT_FRAC * h)
    if not len(idx):
        return default, "default"
    bottom = int(idx[-1])
    top = bottom
    while top - 1 >= 0 and (rows[top - 1] or (top - 2 >= 0 and rows[top - 2])):
        top -= 1
    if bottom - top + 1 > 0.25 * h:          # too tall for one line of text: video content
        return default, "default"
    return max(0, y_from + top - 1), "measured"


def tile_descriptor(tile: np.ndarray, label_y0: int) -> np.ndarray:
    """Tiny colour summary of a tile above its label (12 x 9, Lab), zero-mean, unit norm."""
    top = tile[:max(4, label_y0)]
    small = cv2.resize(top, (12, 9), interpolation=cv2.INTER_AREA)
    v = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32).ravel()
    v -= v.mean()
    return v / max(float(np.linalg.norm(v)), 1e-6)


def strip_match(template: np.ndarray, face_w: float, band: np.ndarray, spans: np.ndarray,
                face_px: tuple[float, float], n_scales: int = 12) -> np.ndarray:
    """Best normalised cross-correlation of `template` (a stage face with its surroundings),
    scaled so the face is face_px[0]..face_px[1] pixels wide, inside each strip tile span.
    Returns one score per tile (-1 when the template never fits)."""
    out = np.full(len(spans), -1.0)
    h, w = template.shape[:2]
    bh = band.shape[0]
    lo, hi = face_px
    hi = min(hi, (bh - 1) * face_w / max(h, 1))
    if hi < lo:
        return out
    for fw in np.geomspace(lo, hi, n_scales):
        s = fw / face_w
        th, tw = round(h * s), round(w * s)
        if th < 4 or tw < 4 or th >= bh:
            continue
        tm = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
        if float(tm.std()) < 2.0:
            continue
        r = cv2.matchTemplate(band, tm, cv2.TM_CCOEFF_NORMED)
        colmax = r.max(axis=0)
        for i, (a, b) in enumerate(spans):
            a2, b2 = int(a), int(b) - tw + 1
            if b2 > a2:
                m = float(colmax[a2:b2].max())
                if m > out[i]:
                    out[i] = m
    return out


def crop_box(face: np.ndarray, margin: float, bounds: tuple[int, int, int, int]
             ) -> tuple[int, int, int, int]:
    """Square box around a face (x, y, w, h) with `margin` of its size on each side,
    clipped to bounds (x0, y0, x1, y1). Returns (x0, y0, x1, y1)."""
    x, y, w, h = (float(v) for v in face[:4])
    side = max(w, h) * (1 + 2 * margin)
    cx, cy = x + w / 2, y + h / 2
    bx0, by0, bx1, by1 = bounds
    x0, y0 = int(round(max(bx0, cx - side / 2))), int(round(max(by0, cy - side / 2)))
    x1, y1 = int(round(min(bx1, cx + side / 2))), int(round(min(by1, cy + side / 2)))
    return x0, y0, x1, y1


def boxes_overlap(a: tuple[int, int, int, int], face: np.ndarray) -> bool:
    x, y, w, h = (float(v) for v in face[:4])
    return not (x + w <= a[0] or x >= a[2] or y + h <= a[1] or y >= a[3])


def face_pose(row: np.ndarray) -> tuple[float, float]:
    """(roll in degrees, yaw proxy = nose offset from the eye midpoint / eye distance) from
    YuNet's landmarks (columns 4-9: right eye, left eye, nose tip); NaN when degenerate."""
    rex, rey, lex, ley, nx = (float(v) for v in row[4:9])
    d = math.hypot(lex - rex, ley - rey)
    if d < 1e-3:
        return float("nan"), float("nan")
    return math.degrees(math.atan2(ley - rey, lex - rex)), (nx - (rex + lex) / 2) / d


def _text_mask(band: np.ndarray) -> np.ndarray:
    """White label text (low saturation, high value), blurred by 1 px (as faces/ae/dataset.py)."""
    hsv = cv2.cvtColor(np.ascontiguousarray(band), cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] < LABEL_S_MAX) & (hsv[..., 2] > LABEL_V_MIN)).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), 1.0)


def _text_width(m: np.ndarray, thr: float = 0.35) -> int:
    cols = np.flatnonzero(m.max(0) >= thr)
    return int(cols[-1] - cols[0] + 1) if len(cols) else 0


class LabelTemplates:
    """Each person's name label in one class, learnt from that class's strip crops (already
    written and label-checked), per tile geometry. `owner` finds, in a live frame, the one
    tile that carries the person's label, so a reordered strip can never lend another
    person's tile as the reference for a stage face. Pixels only: no text is read."""

    def __init__(self, cfg: Config = CFG):
        self.cfg = cfg
        self.t: dict[tuple[str, int, int], tuple[np.ndarray, int]] = {}

    @classmethod
    def from_crops(cls, cid: int, faces_dir: Path = OUT_DIR, cfg: Config = CFG,
                   per_group: int = 150) -> LabelTemplates:
        lt = cls(cfg)
        p = index_path(cid, faces_dir)
        if not p.exists():
            return lt
        idx = pd.read_parquet(p, columns=["person", "source", "file", "w", "h"])
        idx = idx[idx["source"] == STRIP]
        for (person, w, h), g in idx.groupby(["person", "w", "h"]):
            if len(g) < cfg.label_min_crops:
                continue
            files = g["file"].to_numpy()[np.unique(np.linspace(0, len(g) - 1,
                                                               min(len(g), per_group)).astype(int))]
            masks = []
            for f in files:
                tile = cv2.imread(str(faces_dir / f), cv2.IMREAD_COLOR)
                if tile is not None and tile.shape[0] > cfg.label_px:
                    masks.append(_text_mask(tile[-cfg.label_px:]))
            lt.add(str(person), int(w), int(h), masks)
        return lt

    def add(self, person: str, w: int, h: int, masks: list[np.ndarray]) -> None:
        if len(masks) < max(5, self.cfg.label_min_crops // 2):
            return
        ref = np.mean(np.stack(masks), 0)
        if ref.max() <= 0:
            return
        rows = np.flatnonzero(ref.max(1) >= 0.3 * ref.max())
        cols = np.flatnonzero(ref.max(0) >= 0.3 * ref.max())
        tpl = ref[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].astype(np.float32)
        if float(tpl.std()) == 0:
            return
        self.t[(person, w, h)] = (tpl, max(1, int(np.median([_text_width(m) for m in masks]))))

    def people(self) -> set[str]:
        return {k[0] for k in self.t}

    def score(self, tile: np.ndarray, person: str) -> tuple[bool, float]:
        h, w = tile.shape[:2]
        keys = [k for k in self.t if k[0] == person and abs(k[1] - w) <= 2 and abs(k[2] - h) <= 2]
        if not keys or h <= self.cfg.label_px:
            return False, float("nan")
        tpl, ref_w = self.t[min(keys, key=lambda k: abs(k[1] - w) + abs(k[2] - h))]
        m = _text_mask(tile[-self.cfg.label_px:])
        if m.max() <= 0 or tpl.shape[0] > m.shape[0]:
            return False, 0.0
        width = _text_width(m) / ref_w
        if tpl.shape[1] > m.shape[1]:
            m = np.pad(m, ((0, 0), (0, tpl.shape[1] - m.shape[1])))
        s = float(cv2.matchTemplate(m, tpl, cv2.TM_CCOEFF_NORMED).max())
        return (s >= self.cfg.label_min and abs(width - 1) <= self.cfg.label_width_tol), s

    def owner(self, frame: np.ndarray, g: dict, person: str) -> tuple[int, float]:
        """Index of the only tile carrying the person's label in this frame, else -1."""
        hits, best = [], float("nan")
        H, W = frame.shape[:2]
        for k in range(len(g["x0"])):
            x0, x1 = max(0, int(g["x0"][k])), min(W, int(g["x1"][k]))
            y0, y1 = max(0, int(g["y0"][k])), min(H, int(g["y1"][k]))
            ok, s = self.score(frame[y0:y1, x0:x1], person)
            if ok:
                hits.append(k)
                best = s
        return (hits[0], best) if len(hits) == 1 else (-1, float("nan"))


# --------------------------------------------------------------------------- one class


@dataclass
class Crop:
    person: str
    source: str
    t: float
    jpeg: bytes
    rec: dict
    desc: np.ndarray | None = None
    emb: np.ndarray | None = None


@dataclass
class ClassResult:
    class_id: int
    rows: list[dict] = field(default_factory=list)
    images: list[tuple[str, bytes]] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


class ClassExtractor:
    """All per-frame work for one class; `finish` attributes stage faces and returns what may
    be written (only Brady's and Watson's crops)."""

    def __init__(self, data: ClassData, models: Models, cfg: Config = CFG,
                 labels: LabelTemplates | None = None):
        self.d, self.m, self.cfg = data, models, cfg
        self.labels = labels
        self.tiles = TileIndex(data.tiles)
        ok_b, why_b = brady_allowed(data.tile_status, data.track_valid_share, cfg)
        self.brady_ok = ok_b and BRADY in data.people
        if WATSON in data.people:
            self.w_spans, self.w_info = watson_spans(data.tiles, data.voice, cfg)
        else:
            self.w_spans, self.w_info = [], {"reason": "not a Watson class"}
        self.speak = {p: speaking_spans(data.voice, p) for p in PEOPLE}
        self.crops: list[Crop] = []
        self.n = {"frames": 0, "no_strip": 0, "breakout": 0, "stage_faces": 0,
                  "stage_large": 0, "stage_kept_mem": 0, "stage_overlap": 0, "overlay": 0}
        self.meta = {"brady": {"allowed": self.brady_ok, "reason": why_b if BRADY in data.people
                               else "not requested"},
                     "watson": dict(self.w_info, spans_s=round(sum(b - a for a, b in self.w_spans)))}

    # .................................................................. per frame
    def _enc(self, img: np.ndarray) -> bytes:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return buf.tobytes()

    def _speaking(self, person: str, t: float) -> bool:
        return bool(inside([t], self.speak[person])[0])

    def _tile_crop(self, person: str, t: float, frame: np.ndarray, g: dict, k: int) -> None:
        cfg = self.cfg
        if bool(g["overlay"][k]):
            self.n["overlay"] += 1                 # the raise animation covers the whole tile
            return
        hand = float(np.nan_to_num(g["frac_hand_s1"][k])) >= 0.10
        if hand and cfg.skip_hand_icon:
            return
        x0, x1, y0, y1 = (int(g[c][k]) for c in ("x0", "x1", "y0", "y1"))
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 16 or y1 - y0 < 12:
            return
        tile = np.ascontiguousarray(frame[y0:y1, x0:x1])
        ly, lsrc = label_band_top(tile)
        f = self.m.detect(tile, float(cfg.tile_upscale), cfg.tile_det_score)
        rec = dict(x=x0, y=y0, w=x1 - x0, h=y1 - y0, label_y0=ly, label_src=lsrc,
                   hand_icon=hand, tile_idx=int(k), n_tiles=len(g["x0"]),
                   ring=bool(np.nan_to_num(g["border"][k]) >= cfg.ring_min),
                   sharp=lapvar(tile[:ly]))
        if len(f):
            j = int(np.argmax(f[:, 14]))
            fx, fy, fw, fh = (float(v) for v in f[j, :4])
            rec.update(face_x=fx, face_y=fy, face_w=fw, face_h=fh, face_score=float(f[j, 14]))
            a, b = max(0, int(fx)), max(0, int(fy))
            rec["sharp_face"] = lapvar(tile[b:int(fy + fh), a:int(fx + fw)])
        self.crops.append(Crop(person, STRIP, t, self._enc(tile), rec,
                               desc=tile_descriptor(tile, ly)))

    def _tile_pose(self, frame: np.ndarray, g: dict, k: int) -> tuple[float, float]:
        """Pose of the face in strip tile k (YuNet on the tile scaled up), NaN if none."""
        H, W = frame.shape[:2]
        x0, x1 = max(0, int(g["x0"][k])), min(W, int(g["x1"][k]))
        y0, y1 = max(0, int(g["y0"][k])), min(H, int(g["y1"][k]))
        f = self.m.detect(np.ascontiguousarray(frame[y0:y1, x0:x1]), float(self.cfg.tile_upscale),
                          self.cfg.tile_det_score)
        if not len(f):
            return float("nan"), float("nan")
        return face_pose(f[int(np.argmax(f[:, 14]))])

    def _stage(self, t: float, frame: np.ndarray, g: dict, who: dict[str, int],
               extra: dict[str, dict] | None = None) -> None:
        cfg = self.cfg
        if not who:
            return
        extra = extra or {}
        H, W = frame.shape[:2]
        y_from = int(np.max(g["y1"])) + 4
        if y_from >= H - cfg.stage_min_px:
            return
        faces = self.m.detect(frame[y_from:], cfg.stage_det_scale, cfg.stage_det_score)
        if not len(faces):
            return
        faces[:, 1] += y_from
        faces[:, 5:14:2] += y_from                 # landmark y: columns 5, 7, 9, 11, 13
        self.n["stage_faces"] += len(faces)
        large = np.flatnonzero(faces[:, 2] >= cfg.stage_min_px)
        if not len(large):
            return
        self.n["stage_large"] += len(large)
        sy0, sy1 = int(np.min(g["y0"])), int(np.max(g["y1"]))
        band = cv2.GaussianBlur(frame[sy0:sy1], (0, 0), 0.7)
        spans = np.c_[g["x0"], g["x1"]]
        for i in large:
            f = faces[i]
            x, y, w, h = (float(v) for v in f[:4])
            cx, cy = x + w / 2, y + h / 2 + 0.15 * h
            ex0, ex1 = int(max(0, cx - 1.1 * w)), int(min(W, cx + 1.1 * w))
            ey0, ey1 = int(max(y_from, cy - 1.2 * h)), int(min(H, cy + 1.2 * h))
            tmpl = cv2.GaussianBlur(frame[ey0:ey1, ex0:ex1], (0, 0), 0.7)
            scores = strip_match(tmpl, w, band, spans, cfg.match_strip_face_px)
            order = np.argsort(-scores)
            best = int(order[0])
            second = float(scores[order[1]]) if len(order) > 1 else -1.0
            margin = float(scores[best]) - second
            person = next((p for p, k in who.items() if k == best), None)
            if (person is None or margin < cfg.match_pre_margin
                    or scores[best] < cfg.match_min_ncc):
                continue                                   # dropped here, in memory
            box = crop_box(f, cfg.stage_margin, (0, y_from, W, H))
            if any(boxes_overlap(box, faces[j]) for j in range(len(faces)) if j != i):
                self.n["stage_overlap"] += 1
                continue                                   # another face inside the crop
            x0, y0, x1, y1 = box
            crop = np.ascontiguousarray(frame[y0:y1, x0:x1])
            rec = dict(x=x0, y=y0, w=x1 - x0, h=y1 - y0, face_x=x - x0, face_y=y - y0,
                       face_w=w, face_h=h, face_score=float(f[14]), tile_idx=best,
                       n_tiles=len(spans), match_ncc=float(scores[best]), match_margin=margin,
                       sharp=lapvar(crop),
                       sharp_face=lapvar(frame[max(0, int(y)):int(y + h), max(0, int(x)):int(x + w)]),
                       ring=bool(np.nan_to_num(g["border"][best]) >= cfg.ring_min))
            roll, yaw = face_pose(f)
            ex = extra.get(person, {})
            rec.update(label_score=ex.get("label_score", float("nan")),
                       pose_droll=abs(roll - ex.get("roll", float("nan"))),
                       pose_dyaw=abs(yaw - ex.get("yaw", float("nan"))))
            emb = self.m.embed(frame, f) if self.m.sface is not None else None
            self.crops.append(Crop(person, STAGE, t, self._enc(crop), rec, emb=emb))
            self.n["stage_kept_mem"] += 1

    def process(self, t: float, frame: np.ndarray) -> None:
        self.n["frames"] += 1
        if inside([t], self.d.breakouts)[0]:
            self.n["breakout"] += 1
            return
        g = self.tiles.at(t)
        if g is None:
            self.n["no_strip"] += 1
            return
        who: dict[str, int] = {}
        if self.cfg.stage:
            # stage-only run: each person's reference tile is the one tile in THIS frame that
            # carries their name label; pipeline 1's stored tile choice is not trusted here
            extra: dict[str, dict] = {}
            for p in self.d.people:
                if self.labels is None or p not in self.labels.people():
                    continue
                k, s = self.labels.owner(frame, g, p)
                if k >= 0:
                    who[p] = k
                    extra[p] = {"label_score": s}
            if len(set(who.values())) < len(who):              # one tile, two labels: neither
                who, extra = {}, {}
            self.n["label_checked"] = self.n.get("label_checked", 0) + bool(who)
            for p, k in who.items():
                extra[p]["roll"], extra[p]["yaw"] = self._tile_pose(frame, g, k)
            self._stage(t, frame, g, who, extra)
            return
        if self.brady_ok:
            me = np.flatnonzero(np.nan_to_num(g["ncc_me"]) >= 1)
            if len(me) == 1:
                who[BRADY] = int(me[0])
        if self.w_spans and inside([t], self.w_spans)[0]:
            k = int(np.argmin(g["x0"]))
            if g["x0"][k] <= self.cfg.left_x0_max and who.get(BRADY) != k:
                who[WATSON] = k
        for person, k in who.items():
            self._tile_crop(person, t, frame, g, k)

    # .................................................................. end of class
    def _attribute_stage(self) -> dict:
        """Keep a stage face only when (1) its strip match points to the person's label-checked
        tile with a clear margin, (2) SFace agrees with the person's confident references from
        this class (a reference is compared with the others, never with itself) and is clearly
        further from the other person, and (3) its pose (roll, yaw) agrees with the face in
        the person's tile at the same moment (same video feed)."""
        cfg = self.cfg
        stage = [c for c in self.crops if c.source == STAGE]
        info: dict = {}
        sums: dict[str, tuple[np.ndarray, int]] = {}
        for p in PEOPLE:
            refs = [c for c in stage if c.person == p and c.emb is not None
                    and c.rec["match_margin"] >= cfg.match_ref_margin]
            info[f"{p}_refs"] = len(refs)
            if len(refs) >= cfg.min_refs:
                sums[p] = (np.sum(np.stack([c.emb for c in refs]), axis=0), len(refs))
                for c in refs:
                    c.rec["is_ref"] = True

        def cos(e: np.ndarray, p: str, own: bool) -> float:
            s, n = sums[p]
            if own:
                s = s - e
            return float(e @ s / max(float(np.linalg.norm(s)), 1e-9))

        keep = []
        for c in stage:
            ok = False
            if c.person in sums and c.emb is not None and c.rec["match_margin"] >= cfg.match_margin:
                sim = cos(c.emb, c.person, own=bool(c.rec.get("is_ref")))
                other = [cos(c.emb, p, own=False) for p in sums if p != c.person]
                c.rec["sface_sim"] = sim
                c.rec["sface_other"] = max(other) if other else float("nan")
                pose_ok = (c.rec.get("pose_droll", np.nan) <= cfg.pose_max_roll
                           and c.rec.get("pose_dyaw", np.nan) <= cfg.pose_max_yaw)
                ok = (sim >= cfg.sface_min and all(sim - o >= cfg.sface_gap for o in other)
                      and bool(pose_ok))
            c.rec.pop("is_ref", None)
            if ok:
                keep.append(c)
        info["stage_candidates"] = len(stage)
        info["stage_kept"] = len(keep)
        dropped = {id(c) for c in stage} - {id(c) for c in keep}
        self.crops = [c for c in self.crops if id(c) not in dropped]
        return info

    def _consistency(self) -> dict:
        """Each strip crop's similarity to the median look of that person's tile in the class."""
        info = {}
        for p in PEOPLE:
            cs = [c for c in self.crops if c.person == p and c.source == STRIP]
            if not cs:
                continue
            D = np.stack([c.desc for c in cs])
            ref = np.median(D, axis=0)
            ref = ref / max(float(np.linalg.norm(ref)), 1e-9)
            s = D @ ref
            for c, v in zip(cs, s, strict=True):
                c.rec["consistency"] = float(v)
            low = s < self.cfg.consistency_min
            info[f"{p}_consistency_q05"] = round(float(np.quantile(s, 0.05)), 3)
            info[f"{p}_dropped_inconsistent"] = int(low.sum())
        drop = {id(c) for c in self.crops if c.source == STRIP
                and c.rec.get("consistency", 1.0) < self.cfg.consistency_min}
        self.crops = [c for c in self.crops if id(c) not in drop]
        return info

    def finish(self) -> ClassResult:
        res = ClassResult(self.d.class_id)
        self.meta["stage"] = self._attribute_stage() if self.cfg.stage else {}
        self.meta["consistency"] = self._consistency()
        cid = self.d.class_id
        for c in sorted(self.crops, key=lambda c: (c.person, c.source, c.t)):
            name = f"{c.source}_{round(c.t * 1000):09d}.jpg"
            rel = f"{c.person}/{cid}/{name}"
            row = {"class_id": cid, "t_s": round(c.t, 3), "person": c.person,
                   "source": c.source, "file": rel,
                   "speaking": self._speaking(c.person, c.t), **c.rec}
            res.rows.append(row)
            res.images.append((rel, c.jpeg))
        self.meta["counts"] = dict(self.n)
        self.meta["crops"] = {f"{p}_{s}": sum(1 for r in res.rows if r["person"] == p
                                              and r["source"] == s)
                              for p in PEOPLE for s in (STRIP, STAGE)}
        res.meta = self.meta
        return res


INDEX_COLS = ["class_id", "t_s", "person", "source", "file", "x", "y", "w", "h", "face_x",
              "face_y", "face_w", "face_h", "face_score", "label_y0", "label_src", "hand_icon",
              "ring", "speaking", "sharp", "sharp_face", "tile_idx", "n_tiles", "match_ncc",
              "match_margin", "sface_sim", "sface_other", "label_score", "pose_droll",
              "pose_dyaw", "consistency"]


def index_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in INDEX_COLS:
        if c not in df:
            df[c] = np.nan
    df = df[INDEX_COLS]
    for c in ("class_id", "x", "y", "w", "h", "tile_idx", "n_tiles"):
        df[c] = df[c].astype("Int64")
    for c in ("hand_icon", "ring", "speaking"):
        df[c] = df[c].astype("boolean")
    for c in ("person", "source", "file", "label_src"):
        df[c] = df[c].astype("string")
    return df


def index_path(cid: int, out_dir: Path = OUT_DIR) -> Path:
    return out_dir / "index" / f"{int(cid)}.parquet"


def write_result(res: ClassResult, out_dir: Path = OUT_DIR) -> Path:
    """Write the crops, then the index (its presence marks the class as done)."""
    cid = res.class_id
    for p in PEOPLE:                                   # leftovers of a crashed run
        shutil.rmtree(out_dir / p / str(cid), ignore_errors=True)
    for rel, data in res.images:
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    idx = index_path(cid, out_dir)
    idx.parent.mkdir(parents=True, exist_ok=True)
    (idx.parent / f"{cid}.meta.json").write_text(json.dumps(res.meta, indent=1, default=float))
    tmp = idx.with_suffix(".tmp")
    index_frame(res.rows).to_parquet(tmp, index=False)
    tmp.replace(idx)
    return idx


# --------------------------------------------------------------------------- streaming


def stream_spans(data: ClassData, tiles: TileIndex, cfg: Config = CFG) -> list[tuple[float, float]]:
    """Stretches worth decoding: where the strip was seen, minus breakouts."""
    cov = tiles.covered_spans()
    spans = subtract_spans(cov, data.breakouts)
    return [(a, b) for a, b in spans if b - a >= cfg.every_s]


def real_frames(cid: int, spans: list[tuple[float, float]], cfg: Config = CFG,
                stats: dict | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Full frames at 1/every_s fps (or keyframes only, `cfg.keyframes`: the recordings have one
    every ~10.4 s, and they are the sharpest frames) over the given spans, streamed with
    pipeline 1's ffmpeg reader (`-an`, `-copyts`, showinfo times, fresh signed URL on every
    (re)start, resume 2 s back). Frames are yielded one at a time and never written."""
    hands, _config, _events = _oncue()

    class KeyframeReader(hands.FfmpegStripReader):
        def command(self, url: str, t_from: float) -> list[str]:
            cmd = super().command(url, t_from)
            i = cmd.index("-i")
            cmd[i:i] = ["-skip_frame", "nokey"]          # decode keyframes only
            j = cmd.index("-f")
            cmd[j:j] = ["-fps_mode", "passthrough"]      # one output frame per decoded frame
            return cmd

    client = hands._forum_client()
    src = hands._sources(cid, client)
    m = src["media"]
    W, H = int(m["width"]), int(m["height"])
    for a, b in spans:
        cls = KeyframeReader if cfg.keyframes else hands.FfmpegStripReader
        reader = cls(
            src["url_fn"], width=W, strip_y=0, strip_h=H,
            fps=None if cfg.keyframes else 1.0 / cfg.every_s,
            a_start=float(m.get("a_start") or 0.0), fmt_start=m.get("fmt_start"),
            start_s=float(a), end_s=float(b), hwaccel=None)
        yield from reader
        if stats is not None:
            stats["restarts"] = stats.get("restarts", 0) + reader.restarts


def extract_class(cid: int, people: tuple[str, ...] = PEOPLE, cfg: Config = CFG,
                  frames: Iterable[tuple[float, np.ndarray]] | None = None,
                  out_dir: Path = OUT_DIR, tables_dir: Path = TABLES_DIR,
                  models: Models | None = None, write: bool = True,
                  labels_dir: Path = OUT_DIR) -> dict:
    """Extract one class and write it. Returns a summary of numbers only. A stage run
    (`cfg.stage`) learns each person's name label from the class's strip crops in
    `labels_dir` and writes stage faces only."""
    t0 = time.time()
    data = load_class(cid, people, tables_dir)
    labels = LabelTemplates.from_crops(cid, labels_dir, cfg) if cfg.stage else None
    ex = ClassExtractor(data, models or Models(need_sface=cfg.stage), cfg, labels)
    spans = stream_spans(data, ex.tiles, cfg)
    stats: dict = {}
    if cfg.stage:
        ex.meta["labels"] = {p: sum(1 for k in labels.t if k[0] == p) for p in PEOPLE}
        if not labels.people() & set(people):
            spans = []                                    # no label to check a tile against
    elif not ex.brady_ok and not ex.w_spans:
        spans = []                                        # nobody to crop: nothing to stream
    src = frames if frames is not None else (real_frames(cid, spans, cfg, stats) if spans else [])
    last_log, t_min, t_max = time.time(), math.inf, -math.inf
    for t, frame in src:
        ex.process(float(t), frame)
        t_min, t_max = min(t_min, t), max(t_max, t)
        if time.time() - last_log >= cfg.log_every_s / 10:
            last_log = time.time()
            log.info("class %s: video %.0f s, %d crops so far", cid, t, len(ex.crops))
    res = ex.finish()
    wall = time.time() - t0
    video_s = sum(b - a for a, b in spans) if frames is None else (
        (t_max - t_min + cfg.every_s) if math.isfinite(t_min) else 0.0)
    res.meta["run"] = {"wall_s": round(wall, 1), "video_s": round(video_s, 1),
                       "x_realtime": round(video_s / wall, 2) if wall > 0 else None,
                       "restarts": stats.get("restarts", 0), "every_s": cfg.every_s,
                       "keyframes": cfg.keyframes, "stage_only": cfg.stage,
                       "people": list(people), "finished": time.strftime("%Y-%m-%d %H:%M")}
    if write:
        write_result(res, out_dir)
    return {"class_id": int(cid), **res.meta["crops"], **res.meta["run"],
            "watson": res.meta["watson"].get("reason"), "brady": res.meta["brady"]["reason"],
            "stage": res.meta.get("stage", {})}


# --------------------------------------------------------------------------- class selection


def scanned_ids(tables_dir: Path = TABLES_DIR) -> set[int]:
    d = tables_dir / "hand_tiles"
    return {int(p.stem) for p in d.glob("*.parquet") if p.stem.isdigit()} if d.exists() else set()


def watson_class_ids(classes: pd.DataFrame, teacher_of: Callable[[int], object],
                     anchor_course: str = "CS156", scanned: set[int] | None = None) -> list[int]:
    """Scanned classes taught by the teacher of `anchor_course` (the most common teacher id
    among its classes), across all of that teacher's courses. Ids stay in memory."""
    cs = classes[classes["course_code"] == anchor_course]
    tids = pd.Series([teacher_of(int(c)) for c in cs["class_id"]]).dropna()
    if not len(tids):
        return []
    tid = tids.astype(str).value_counts().index[0]
    out = [int(c) for c in classes["class_id"]
           if (x := teacher_of(int(c))) is not None and str(x) == tid]
    if scanned is not None:
        out = [c for c in out if c in scanned]
    return sorted(out)


def brady_extra_ids(classes: pd.DataFrame, n: int, seed: int = 0, exclude: Iterable[int] = (),
                    scanned: set[int] | None = None, qc: pd.DataFrame | None = None,
                    cfg: Config = CFG) -> list[int]:
    """`n` classes for Brady only, spread over semesters (round-robin) and, within a semester,
    over courses (round-robin), drawn reproducibly with `seed`. Only classes whose tile
    tracking passed pipeline 1's QA (tile_status located, ring check >= b_track_min or not
    measurable) and that were scanned."""
    c = classes.copy()
    if qc is not None and "track_valid_share" in qc:
        c = c.merge(qc[["class_id", "track_valid_share"]], on="class_id", how="left",
                    suffixes=("", "_qc"))
    share = c["track_valid_share"] if "track_valid_share" in c else pd.Series(np.nan, c.index)
    ok = (c["tile_status"] == "located") & (share.isna() | (share >= cfg.b_track_min))
    ok &= ~c["class_id"].isin(list(exclude))
    if scanned is not None:
        ok &= c["class_id"].isin(list(scanned))
    c = c[ok.fillna(False).astype(bool)].sort_values("class_id")
    rng = np.random.default_rng(seed)
    order_key = "semester_idx" if "semester_idx" in c else "term"
    terms = (c.groupby("term", dropna=False)[order_key].min().sort_values().index.tolist())
    pools: dict = {}
    for term in terms:
        ct = c[c["term"] == term] if pd.notna(term) else c[c["term"].isna()]
        courses = sorted(ct["course_code"].dropna().unique().tolist())
        rng.shuffle(courses)
        pools[term] = [[int(x) for x in rng.permutation(
            ct.loc[ct["course_code"] == k, "class_id"].to_numpy())] for k in courses]
    picked: list[int] = []
    turn = dict.fromkeys(terms, 0)
    while len(picked) < n and any(any(p) for p in pools.values()):
        for term in terms:
            if len(picked) >= n:
                break
            lists = pools[term]
            for _ in range(len(lists)):
                k = turn[term] % len(lists)
                turn[term] += 1
                if lists[k]:
                    picked.append(lists[k].pop(0))
                    break
    return picked


def teacher_lookup() -> Callable[[int], object]:
    _hands, _config, events = _oncue()
    cache: dict[int, object] = {}

    def teacher_of(cid: int):
        if cid not in cache:
            cache[cid] = (events.read_raw(cid, "class") or {}).get("teacher-user-id")
        return cache[cid]

    return teacher_of


# --------------------------------------------------------------------------- dense bursts
#
# A burst is one person's strip tile in EVERY frame (24 fps) of t +- 0.6 s, for multi-frame
# fusion tests. The tile box is the one pipeline 1's 2 fps scan stored for that person at the
# samples around the burst (they must agree: otherwise the strip was reordering), and every
# frame must carry the person's name label (`LabelTemplates`, learnt from the class's cleaned
# strip crops). Frames that fail the label check are never written; a burst with more than
# `max_label_fail` of them is dropped whole.

DENSE_DIR = REPO / "pipeline3" / "private" / "faces_dense"
BURST_LOG_COLS = ["class_id", "person", "list", "t_s", "status", "n_frames", "n_label_fail",
                  "n_written", "seconds"]
DENSE_COLS = ["class_id", "person", "list", "t_s", "frame_t_s", "k", "file", "x", "y", "w",
              "h", "label_y0", "label_score", "face_x", "face_y", "face_w", "face_h",
              "face_score", "sharp", "sharp_face"]


@dataclass(frozen=True)
class BurstConfig:
    half_s: float = 0.6              # t +- 0.6 s: 29 frames at 24 fps
    jpeg_quality: int = 95
    max_label_fail: int = 2          # more failing frames than this drops the burst
    min_frames: int = 20             # fewer decoded frames than this drops it (end of video)
    box_tol_px: int = 12             # box jitter allowed (edges move 3-7 px with the ring and on
                                     # keyframes); a reorder moves it by a tile pitch (>= 69 px)
    edge_search: int = 2             # look this many scan samples further out for an identified box
    merge_gap_s: float = 12.0        # bursts this close share one ffmpeg (one seek)
    url_reuse_s: float = 300.0       # a signed URL is reused this long, then refreshed
    ffmpeg_threads: int = 2


BURST = BurstConfig()


def stored_person_box(g: dict, person: str, cfg: Config = CFG) -> tuple[int, int, int, int] | None:
    """The person's tile box at one scan sample, as the strip extraction chose it: Brady's
    label-matched tile (`ncc_me`), Watson's the leftmost tile."""
    if person == BRADY:
        k = np.flatnonzero(np.nan_to_num(g["ncc_me"]) >= 1)
        if len(k) != 1:
            return None
        k = int(k[0])
    else:
        k = int(np.argmin(g["x0"]))
        if g["x0"][k] > cfg.left_x0_max:
            return None
    return int(g["x0"][k]), int(g["x1"][k]), int(g["y0"][k]), int(g["y1"][k])


def burst_box(tiles: TileIndex, t: float, person: str, cfg: Config = CFG,
              bcfg: BurstConfig = BURST) -> tuple[tuple[int, int, int, int] | None, str]:
    """(median box, "ok") when the stored scan identifies the person's tile at a sample just
    before and just after the burst (looking up to `edge_search` samples further out when the
    nearest one is unidentified) and every identified sample in between puts it at the same
    place, within box_tol_px; else (None, "no_box" | "reorder"). The identity of every frame is
    still checked by its name label."""
    k0 = math.floor((t - bcfg.half_s) * 2)
    k1 = math.ceil((t + bcfg.half_s) * 2)

    def box_at(k):
        g = tiles.by_key.get(k)
        return stored_person_box(g, person, cfg) if g is not None else None

    def find(k, step):
        for j in range(bcfg.edge_search + 1):
            bx = box_at(k + step * j)
            if bx is not None:
                return k + step * j
        return None

    ka, kb = find(k0, -1), find(k1, +1)
    if ka is None or kb is None:
        return None, "no_box"
    arr = np.array([bx for k in range(ka, kb + 1) if (bx := box_at(k)) is not None])
    if np.abs(arr - arr[0]).max() > bcfg.box_tol_px:
        return None, "reorder"
    return tuple(int(v) for v in np.round(np.median(arr, axis=0))), "ok"


def burst_groups(times: list[float], bcfg: BurstConfig = BURST) -> list[list[int]]:
    """Indices of bursts (sorted by time) that share one decode: gaps <= merge_gap_s."""
    order = sorted(range(len(times)), key=lambda i: times[i])
    groups: list[list[int]] = []
    for i in order:
        if groups and times[i] - times[groups[-1][-1]] - 2 * bcfg.half_s <= bcfg.merge_gap_s:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


class UrlCache:
    """One class's signed URL, reused for `ttl` seconds and refreshed on demand. The URL is
    handed to ffmpeg only; it is never printed, logged or stored."""

    def __init__(self, url_fn: Callable[[], str], ttl: float):
        self.url_fn, self.ttl = url_fn, ttl
        self.url, self.at = None, -math.inf

    def get(self, fresh: bool = False) -> str:
        if fresh or self.url is None or time.monotonic() - self.at > self.ttl:
            self.url, self.at = self.url_fn(), time.monotonic()
        return self.url


def even_rows(r0: int, r1: int) -> tuple[int, int]:
    """Row span with an even start and an even height. ffmpeg's crop rounds odd values down
    for 4:2:0 video, and a frame one row shorter than expected would misalign every later
    frame read from the pipe (seen on 69-px tiles)."""
    r0 = int(r0) - int(r0) % 2
    r1 = int(r1) + (int(r1) - r0) % 2
    return r0, r1


def dense_ffmpeg_cmd(url: str, seek: float, dur: float, rows: tuple[int, int],
                     threads: int = 2) -> list[str]:
    """Every frame of [seek, seek + dur] (no fps filter: the recording's own 24 fps), rows
    rows[0]..rows[1] only (both even, see `even_rows`), with showinfo times under -copyts."""
    if rows[0] % 2 or (rows[1] - rows[0]) % 2:
        raise ValueError("crop rows must start on an even row and span an even height")
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info"]
    if str(url).startswith(("http://", "https://")):
        cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "30",
                "-rw_timeout", "30000000"]
    cmd += ["-copyts", "-threads", str(threads), "-filter_threads", str(threads),
            "-ss", f"{max(0.0, seek):.3f}", "-t", f"{dur:.3f}", "-i", url,
            "-vf", f"crop=iw:{int(rows[1] - rows[0])}:0:{int(rows[0])},showinfo",
            "-fps_mode", "passthrough", "-an", "-sn", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "pipe:1"]
    return cmd


def make_dense_reader(url_get: Callable[[bool], str], media: dict, bcfg: BurstConfig = BURST):
    """reader(t0, t1, rows, fresh) -> iterator of (t, band rows), t on the master clock
    (stream pts - audio start), for any URL or local file; raises a URL-free error."""
    hands, _config, _events = _oncue()
    W = int(media["width"])
    a_start = float(media.get("a_start") or 0.0)
    fmt_start = float(media["fmt_start"]) if media.get("fmt_start") is not None else a_start

    def reader(t0: float, t1: float, rows: tuple[int, int], fresh: bool = False):
        url = url_get(fresh)
        cmd = dense_ffmpeg_cmd(url, t0 + a_start - fmt_start, t1 - t0, rows, bcfg.ffmpeg_threads)
        run = hands._FfmpegRun(cmd, (int(rows[1] - rows[0]), W), subprocess.Popen, 60.0, url)
        try:
            for pts, band in run:
                yield pts - a_start, band
        finally:
            run.close()
        if run.returncode != 0:
            raise run.error("ffmpeg burst read failed")

    return reader


def class_source(cid: int, bcfg: BurstConfig = BURST) -> tuple[Callable[[bool], str], dict]:
    """(url_get(fresh), media) for one class: a signed URL reused for url_reuse_s."""
    hands, _config, _events = _oncue()
    src = hands._sources(cid, hands._forum_client())
    return UrlCache(src["url_fn"], bcfg.url_reuse_s).get, src["media"]


def real_dense_reader(cid: int, bcfg: BurstConfig = BURST):
    url_get, media = class_source(cid, bcfg)
    return make_dense_reader(url_get, media, bcfg)


# ............................................................ audio of a burst

AUDIO_SR = 24000
AUDIO_HALF_S = 1.0               # audio window: burst centre +- 1.0 s
AUDIO_MARGIN_S = 0.5             # nobody else may speak within the window +- 0.5 s
AUDIO_COLS = ["audio", "audio_reason", "audio_file", "audio_start_s", "audio_n", "audio_sr",
              "speaking", "speech_share", "a_start_s", "v_start_s", "av_lag_s"]
_ASHOWINFO_RE = re.compile(r"Parsed_ashowinfo.*?\bpts_time:\s*(-?\d+(?:\.\d*)?)")


def _voice_rules():
    """The voice clips' own/other rule (pipeline3/voices/extract_clips.py), imported."""
    p3 = REPO / "pipeline3"
    if str(p3) not in sys.path:
        sys.path.insert(0, str(p3))
    from voices.extract_clips import other_events, own_events, own_word_mask

    return own_events, other_events, own_word_mask


def _covered(spans: list[tuple[float, float]], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Seconds of (merged, sorted) spans inside each [a_i, b_i]."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not spans:
        return np.zeros(len(a))
    st = np.array([x for x, _ in spans])
    ln = np.array([y - x for x, y in spans])
    cum = np.r_[0.0, np.cumsum(ln)]

    def F(x):
        j = np.searchsorted(st, x, side="right") - 1
        jj = np.clip(j, 0, None)
        return np.where(j < 0, 0.0, cum[jj] + np.clip(x - st[jj], 0.0, ln[jj]))

    return F(b) - F(a)


def speech_table(voice: pd.DataFrame, words: pd.DataFrame | None, person: str,
                 times: np.ndarray, bcfg: BurstConfig = BURST) -> pd.DataFrame:
    """`speech_at` for many burst centres at once (vectorised)."""
    own_events, other_events, own_word_mask = _voice_rules()
    t = np.asarray(times, float)
    own = own_events(voice, person)
    own_sp = merge_spans(zip(own["start_s"], own["end_s"], strict=True)) if len(own) else []
    share = _covered(own_sp, t - bcfg.half_s, t + bcfg.half_s) / (2 * bcfg.half_s)
    lo, hi = t - AUDIO_HALF_S - AUDIO_MARGIN_S, t + AUDIO_HALF_S + AUDIO_MARGIN_S
    oth = other_events(voice, person)
    oth_sp = merge_spans(zip(oth["start_s"], oth["end_s"], strict=True)) if len(oth) else []
    hit_ev = _covered(oth_sp, lo, hi) > 0
    hit_w = np.zeros(len(t), bool)
    if words is not None and len(words):
        ow = words[~own_word_mask(words, person)]
        w_sp = merge_spans(zip(ow["start_s"], ow["end_s"], strict=True)) if len(ow) else []
        hit_w = _covered(w_sp, lo, hi) > 0
    reason = np.where(hit_ev, "other_speaker", np.where(hit_w, "other_words", "ok"))
    return pd.DataFrame({"t_s": t, "speaking": share > 0, "speech_share": np.round(share, 3),
                         "audio_ok": reason == "ok", "audio_reason": reason})


def speech_at(voice: pd.DataFrame, words: pd.DataFrame | None, person: str, t: float,
              bcfg: BurstConfig = BURST) -> dict:
    """Is the person speaking during the burst (t +- half_s), what share of it, and may its
    audio (t +- AUDIO_HALF_S) be kept: no other speaker's voice event (any room, any role;
    for Brady the professor's inferred turns count as someone else) and no word attributed to
    anyone else within the audio window +- AUDIO_MARGIN_S. Same own/other rule as the voice
    clips."""
    own_events, other_events, own_word_mask = _voice_rules()
    own = own_events(voice, person)
    spans = merge_spans(zip(own["start_s"], own["end_s"], strict=True)) if len(own) else []
    a, b = t - bcfg.half_s, t + bcfg.half_s
    covered = sum(max(0.0, min(b, y) - max(a, x)) for x, y in spans)
    lo, hi = t - AUDIO_HALF_S - AUDIO_MARGIN_S, t + AUDIO_HALF_S + AUDIO_MARGIN_S
    oth = other_events(voice, person)
    hit = bool(len(oth)) and bool(((oth["start_s"] < hi) & (oth["end_s"] > lo)).any())
    reason = "other_speaker" if hit else ""
    if not hit and words is not None and len(words):
        ow = words[~own_word_mask(words, person)]
        if ((ow["start_s"] < hi) & (ow["end_s"] > lo)).any():
            reason = "other_words"
    return {"speaking": covered > 0, "speech_share": round(covered / (b - a), 3),
            "audio_ok": not reason, "audio_reason": reason or "ok"}


def read_audio(url: str, t0: float, t1: float, media: dict, sr: int = AUDIO_SR
               ) -> tuple[float, np.ndarray]:
    """Mono 16-bit audio of [t0, t1) on the master clock, cut to the sample from the stream's
    own timestamps (ashowinfo pts under -copyts). Returns (start time of the first sample,
    int16 samples). The URL never appears in an error."""
    a_start = float(media.get("a_start") or 0.0)
    fmt_start = float(media["fmt_start"]) if media.get("fmt_start") is not None else a_start
    pre = 0.25
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info"]
    if str(url).startswith(("http://", "https://")):
        cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "30",
                "-rw_timeout", "30000000"]
    cmd += ["-copyts", "-ss", f"{max(0.0, t0 - pre + a_start - fmt_start):.3f}",
            "-t", f"{t1 - t0 + 2 * pre:.3f}", "-i", url, "-vn", "-sn",
            "-af", f"aresample={sr},aformat=sample_fmts=s16:channel_layouts=mono,ashowinfo",
            "-f", "s16le", "pipe:1"]
    p = subprocess.run(cmd, capture_output=True, timeout=120, check=False)
    err = p.stderr.decode("utf-8", "replace")
    m = _ASHOWINFO_RE.search(err)
    if p.returncode != 0 or m is None:
        raise RuntimeError(f"ffmpeg audio read failed (exit {p.returncode})")
    first = float(m.group(1)) - a_start
    x = np.frombuffer(p.stdout, dtype=np.int16)
    i0 = int(round((t0 - first) * sr))
    n = int(round((t1 - t0) * sr))
    if i0 < 0 or i0 + n > len(x):
        raise RuntimeError("audio window not covered by the stream")
    return first + i0 / sr, x[i0:i0 + n].copy()


def write_wav(path: Path, samples: np.ndarray, sr: int = AUDIO_SR) -> None:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    tmp.replace(path)


def run_burst_audio_class(cid: int, *, out_dir: Path = DENSE_DIR, source=None,
                          voice: pd.DataFrame | None = None, words: pd.DataFrame | None = None,
                          class_row: dict | None = None, bcfg: BurstConfig = BURST,
                          deadline: float | None = None) -> dict:
    """Second pass: for every written burst of a class without audio info, decide whether its
    audio may be kept (`speech_at`) and, if so, write <burst>/audio.wav (mono 24 kHz 16-bit,
    centre +- 1.0 s). Records the audio start, speaking and speech share in the burst log and
    the frame index. Resumable: bursts that already have an `audio` value are skipped."""
    cid = int(cid)
    log_p = out_dir / "bursts" / f"{cid}.parquet"
    idx_p = out_dir / "index" / f"{cid}.parquet"
    stats = {"class_id": cid, "with_audio": 0, "no_audio": {}, "done_before": 0, "stopped": False}
    if not log_p.exists():
        return stats
    lg = pd.read_parquet(log_p)
    for c in AUDIO_COLS:
        if c not in lg:
            lg[c] = pd.Series([None] * len(lg), dtype=object)
    todo = lg.index[(lg["status"] == "written") & lg["audio"].isna()]
    stats["done_before"] = int(((lg["status"] == "written") & lg["audio"].notna()).sum())
    need_offsets = bool(((lg["status"] == "written") & lg["a_start_s"].isna()).any())
    if not len(todo) and not need_offsets:
        return stats
    if voice is None:
        voice = pd.read_parquet(TABLES_DIR / "voice.parquet", filters=[("class_id", "==", cid)])
    if words is None:
        wp = TABLES_DIR / "words.parquet"
        words = (pd.read_parquet(wp, columns=["class_id", "start_s", "end_s", "role",
                                              "role_event_start_s"],
                                 filters=[("class_id", "==", cid)]) if wp.exists() else None)
    if class_row is None:
        c = pd.read_parquet(TABLES_DIR / "classes.parquet",
                            columns=["class_id", "a_start_s", "v_start_s", "av_lag_s"],
                            filters=[("class_id", "==", cid)])
        class_row = c.iloc[0].to_dict() if len(c) else {}
    url_get = media = None
    if need_offsets:                     # the stream's own audio / video start times (ffprobe)
        url_get, media = source if source is not None else class_source(cid, bcfg)
        for col, key in (("a_start_s", "a_start"), ("v_start_s", "v_start")):
            v = media.get(key)
            if v is None:
                v = class_row.get(col)
            lg.loc[lg["status"] == "written", col] = None if v is None or pd.isna(v) else float(v)

    def flush():
        tmp = log_p.with_suffix(".tmp")
        lg.to_parquet(tmp, index=False)
        tmp.replace(log_p)
        if idx_p.exists():
            ix = pd.read_parquet(idx_p).drop(columns=[c for c in AUDIO_COLS if c in
                                                      ("audio", "audio_file", "audio_start_s",
                                                       "speaking", "speech_share")],
                                             errors="ignore")
            keep = lg[lg["status"] == "written"][["person", "t_s", "audio", "audio_file",
                                                  "audio_start_s", "speaking", "speech_share"]]
            ix = ix.merge(keep, on=["person", "t_s"], how="left")
            tmp = idx_p.with_suffix(".tmp")
            ix.to_parquet(tmp, index=False)
            tmp.replace(idx_p)

    for n, i in enumerate(todo):
        if deadline is not None and time.time() > deadline:
            stats["stopped"] = True
            break
        person, t = str(lg.at[i, "person"]), float(lg.at[i, "t_s"])
        info = speech_at(voice, words, person, t, bcfg)
        lg.at[i, "speaking"] = bool(info["speaking"])
        lg.at[i, "speech_share"] = info["speech_share"]
        v = class_row.get("av_lag_s")
        lg.at[i, "av_lag_s"] = None if v is None or pd.isna(v) else float(v)
        if not info["audio_ok"]:
            lg.at[i, "audio"], lg.at[i, "audio_reason"] = False, info["audio_reason"]
            stats["no_audio"][info["audio_reason"]] = stats["no_audio"].get(info["audio_reason"], 0) + 1
            continue
        if url_get is None:
            url_get, media = source if source is not None else class_source(cid, bcfg)
        try:
            try:
                start, x = read_audio(url_get(False), t - AUDIO_HALF_S, t + AUDIO_HALF_S, media)
            except RuntimeError:
                start, x = read_audio(url_get(True), t - AUDIO_HALF_S, t + AUDIO_HALF_S, media)
        except Exception as exc:  # noqa: BLE001 - one burst must not stop the class
            lg.at[i, "audio"], lg.at[i, "audio_reason"] = False, f"error: {short_error(exc, 80)}"
            stats["no_audio"]["error"] = stats["no_audio"].get("error", 0) + 1
            continue
        rel = f"{person}/{cid}/{int(round(t * 1000)):09d}/audio.wav"
        write_wav(out_dir / rel, x)
        lg.at[i, "audio"], lg.at[i, "audio_reason"] = True, "ok"
        lg.at[i, "audio_file"], lg.at[i, "audio_start_s"] = rel, round(start, 6)
        lg.at[i, "audio_n"], lg.at[i, "audio_sr"] = int(len(x)), AUDIO_SR
        stats["with_audio"] += 1
        if n % 25 == 24:
            flush()
    flush()
    return stats


def _burst_key(person: str, t: float) -> tuple[str, int]:
    return person, int(round(t * 1000))


def run_bursts_class(cid: int, moments: pd.DataFrame, *, reader=None,
                     tiles: TileIndex | None = None, labels: LabelTemplates | None = None,
                     models: Models | None = None, out_dir: Path = DENSE_DIR,
                     faces_dir: Path = OUT_DIR, cfg: Config = CFG, bcfg: BurstConfig = BURST,
                     deadline: float | None = None) -> dict:
    """Write the bursts of one class (moments: person, t_s, list). Resumable per burst: the
    class's burst log records every finished burst (written or dropped), and the index and log
    are rewritten after each decode group."""
    cid = int(cid)
    log_p = out_dir / "bursts" / f"{cid}.parquet"
    idx_p = out_dir / "index" / f"{cid}.parquet"
    old_log = pd.read_parquet(log_p) if log_p.exists() else pd.DataFrame(columns=BURST_LOG_COLS)
    old_idx = pd.read_parquet(idx_p) if idx_p.exists() else pd.DataFrame(columns=DENSE_COLS)
    done = {_burst_key(p, t) for p, t in zip(old_log["person"], old_log["t_s"], strict=True)}
    mm = moments.drop_duplicates(subset=["person", "t_s"]).copy()
    mm = mm[[_burst_key(p, t) not in done for p, t in zip(mm["person"], mm["t_s"], strict=True)]]
    stats = {"class_id": cid, "todo": len(mm), "written": 0, "dropped": {}, "skipped_done": len(moments) - len(mm),
             "stopped": False}
    if not len(mm):
        return stats
    if tiles is None:
        ht = pd.read_parquet(hand_tiles_path(cid), columns=TILE_COLS)
        tiles = TileIndex(ht[ht["tile_idx"] >= 0])
    labels = labels if labels is not None else LabelTemplates.from_crops(cid, faces_dir, cfg)
    models = models or Models(need_sface=False)
    log_rows, idx_rows = [], []

    def flush():
        out_dir.joinpath("bursts").mkdir(parents=True, exist_ok=True)
        out_dir.joinpath("index").mkdir(parents=True, exist_ok=True)
        lg = pd.concat([old_log, pd.DataFrame(log_rows, columns=BURST_LOG_COLS)], ignore_index=True)
        ix = pd.concat([old_idx, pd.DataFrame(idx_rows, columns=DENSE_COLS)], ignore_index=True)
        for df, p in ((lg, log_p), (ix, idx_p)):
            tmp = p.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(p)

    # boxes first: bursts without a stable, labelled box need no decoding
    todo = []
    for r in mm.itertuples():
        t, person = float(r.t_s), str(r.person)
        if person not in labels.people():
            reason, box = "no_labels", None
        else:
            box, reason = burst_box(tiles, t, person, cfg, bcfg)
        if box is None:
            log_rows.append([cid, person, r.list, t, reason, 0, 0, 0, 0.0])
            stats["dropped"][reason] = stats["dropped"].get(reason, 0) + 1
        else:
            todo.append((person, t, str(r.list), box))
    if reader is None and todo:
        reader = real_dense_reader(cid, bcfg)
    for grp in burst_groups([b[1] for b in todo], bcfg):
        if deadline is not None and time.time() > deadline:
            stats["stopped"] = True
            break
        bursts = [todo[i] for i in grp]
        t0 = min(b[1] for b in bursts) - bcfg.half_s - 0.05
        t1 = max(b[1] for b in bursts) + bcfg.half_s + 0.05
        rows = even_rows(min(b[3][2] for b in bursts), max(b[3][3] for b in bursts))
        g_start = time.time()
        buf: dict[int, list] = {}
        fails: dict[int, int] = {}
        err = None
        for attempt in range(2):
            buf = {i: [] for i in range(len(bursts))}
            fails = dict.fromkeys(range(len(bursts)), 0)
            seen = dict.fromkeys(range(len(bursts)), 0)
            try:
                for ft, band in reader(t0, t1, rows, attempt > 0):
                    for i, (person, t, _lst, (x0, x1, y0, y1)) in enumerate(bursts):
                        if abs(ft - t) > bcfg.half_s + 1e-6:
                            continue
                        k = seen[i]                        # frame number in the burst
                        seen[i] += 1
                        tile = np.ascontiguousarray(band[y0 - rows[0]:y1 - rows[0], x0:x1])
                        ok, s = labels.score(tile, person)
                        if not ok:
                            fails[i] += 1                  # never kept, never written
                            continue
                        buf[i].append((float(ft), k, tile.copy(), s))
                err = None
                break
            except Exception as exc:  # noqa: BLE001 - expired URL or a broken stream: retry once
                err = short_error(exc)
        g_wall = time.time() - g_start
        for i, (person, t, lst, (x0, x1, y0, y1)) in enumerate(bursts):
            frames = buf.get(i, [])
            n = len(frames) + fails.get(i, 0)
            status = ("error" if err else "label" if fails.get(i, 0) > bcfg.max_label_fail
                      else "short" if n < bcfg.min_frames else "written")
            n_written = 0
            if status == "written":
                d = out_dir / person / str(cid) / f"{int(round(t * 1000)):09d}"
                shutil.rmtree(d, ignore_errors=True)
                d.mkdir(parents=True, exist_ok=True)
                for ft, k, tile, s in frames:
                    name = f"f_{k:02d}.jpg"
                    _ok, enc = cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, bcfg.jpeg_quality])
                    (d / name).write_bytes(enc.tobytes())
                    ly, _src = label_band_top(tile)
                    rec = {"class_id": cid, "person": person, "list": lst, "t_s": round(t, 3),
                           "frame_t_s": round(ft, 4), "k": k,
                           "file": f"{person}/{cid}/{int(round(t * 1000)):09d}/{name}",
                           "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "label_y0": ly,
                           "label_score": round(s, 4), "sharp": lapvar(tile[:ly])}
                    f = models.detect(tile, float(cfg.tile_upscale), cfg.tile_det_score)
                    if len(f):
                        j = int(np.argmax(f[:, 14]))
                        fx, fy, fw, fh = (float(v) for v in f[j, :4])
                        rec.update(face_x=fx, face_y=fy, face_w=fw, face_h=fh,
                                   face_score=float(f[j, 14]),
                                   sharp_face=lapvar(tile[max(0, int(fy)):int(fy + fh),
                                                          max(0, int(fx)):int(fx + fw)]))
                    idx_rows.append([rec.get(c, np.nan) for c in DENSE_COLS])
                    n_written += 1
                stats["written"] += 1
            else:
                stats["dropped"][status] = stats["dropped"].get(status, 0) + 1
            log_rows.append([cid, person, lst, round(t, 3), status, n, fails.get(i, 0), n_written,
                             round(g_wall / len(bursts), 2)])
        flush()
    if log_rows:
        flush()                                    # also records bursts dropped before decoding
    return stats


def make_burst_lists(faces_dir: Path = OUT_DIR, stage_dir: Path = STAGE_OUT_DIR,
                     per_person: int = 300, min_gap_s: float = 1.3) -> dict[str, pd.DataFrame]:
    """(a) pairs: every stage face (both people) -> that person's strip tile at that moment.
    (b) stills: up to `per_person` moments per person from the cleaned strip index (face
    found with score >= 0.8, no hand icon, tile look consistent, face sharpness at or above
    the person's median in that class), spread evenly over classes and over time within a
    class; Watson half speaking and half not. Moments near a pair are left out."""
    def read_all(d: Path) -> pd.DataFrame:
        fs = sorted((d / "index").glob("*.parquet")) if (d / "index").exists() else []
        fs = [f for f in fs if f.stem.isdigit()]
        parts = [pd.read_parquet(f) for f in fs]
        parts = [p for p in parts if len(p)]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    st = read_all(stage_dir)
    pairs = (st[["class_id", "person", "t_s"]].assign(list="pairs") if len(st)
             else pd.DataFrame(columns=["class_id", "person", "t_s", "list"]))
    ix = read_all(faces_dir)
    ix = ix[ix["source"] == STRIP] if len(ix) else ix
    e = ix[(ix["face_score"] >= 0.8) & ~ix["hand_icon"].fillna(False).astype(bool)
           & (ix["consistency"].fillna(1.0) >= 0.2)].copy()
    med = e.groupby(["class_id", "person"])["sharp_face"].transform("median")
    e = e[e["sharp_face"] >= med]
    if len(pairs):                                        # not next to a pair's burst
        near = np.zeros(len(e), bool)
        for (cid, p), g in pairs.groupby(["class_id", "person"]):
            sel = ((e["class_id"] == cid) & (e["person"] == p)).to_numpy()
            if sel.any():
                tt = np.sort(g["t_s"].to_numpy(float))
                te = e.loc[sel, "t_s"].to_numpy(float)
                j = np.clip(np.searchsorted(tt, te), 1, len(tt)) - 1
                d = np.minimum(np.abs(te - tt[j]), np.abs(te - tt[np.minimum(j + 1, len(tt) - 1)]))
                near[np.flatnonzero(sel)] = d < min_gap_s
        e = e[~near]
    picks = []
    for person in PEOPLE:
        ep = e[e["person"] == person]
        strata = ([ep[ep["speaking"].fillna(False).astype(bool)],
                   ep[~ep["speaking"].fillna(False).astype(bool)]] if person == WATSON else [ep])
        for k, s in enumerate(strata):
            n = per_person // len(strata) + (per_person % len(strata) if k == 0 else 0)
            counts = s.groupby("class_id").size().sort_index()
            quota = _equal_quotas(counts, n)
            for cid, q in quota.items():
                if q <= 0:
                    continue
                g = s[s["class_id"] == cid].sort_values("t_s")
                idx = np.unique(np.linspace(0, len(g) - 1, q + 2).round().astype(int)[1:-1])
                picks.append(g.iloc[idx][["class_id", "person", "t_s"]])
    stills = (pd.concat(picks, ignore_index=True).assign(list="stills") if picks
              else pd.DataFrame(columns=["class_id", "person", "t_s", "list"]))
    return {"pairs": pairs.reset_index(drop=True), "stills": stills}


def _equal_quotas(counts: pd.Series, n: int) -> pd.Series:
    """n items spread equally over groups; a group with fewer items gives its share away."""
    q = pd.Series(0, index=counts.index)
    left, open_ = n, list(counts.index)
    while left > 0 and open_:
        share = max(1, left // len(open_))
        for c in list(open_):
            take = min(share, int(counts[c] - q[c]), left)
            q[c] += take
            left -= take
            if q[c] >= counts[c]:
                open_.remove(c)
            if left <= 0:
                break
    return q


def make_speaking_stills(need: dict[str, int], faces_dir: Path = OUT_DIR,
                         exclude: pd.DataFrame | None = None, min_share: float = 0.5,
                         min_gap_s: float = 2.6, tables_dir: Path = TABLES_DIR
                         ) -> tuple[pd.DataFrame, dict]:
    """Moments where the person speaks alone (own speech covers >= min_share of the burst and
    `speech_at` allows its audio), at their cleaned strip crops (face found with score >= 0.8,
    no hand icon, tile look consistent), spread over classes and time, at least min_gap_s
    apart and away from the `exclude` moments. Returns (list, available counts)."""
    fs = [f for f in sorted((faces_dir / "index").glob("*.parquet")) if f.stem.isdigit()]
    ix = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    ix = ix[(ix["source"] == STRIP) & (ix["face_score"] >= 0.8)
            & ~ix["hand_icon"].fillna(False).astype(bool) & (ix["consistency"].fillna(1.0) >= 0.2)]
    voice = pd.read_parquet(tables_dir / "voice.parquet")
    wp = tables_dir / "words.parquet"
    words = pd.read_parquet(wp, columns=["class_id", "start_s", "end_s", "role",
                                         "role_event_start_s"]) if wp.exists() else None
    out, avail = [], {}
    for person, n_need in need.items():
        cands = []
        for cid, g in ix[ix["person"] == person].groupby("class_id"):
            v = voice[voice["class_id"] == cid]
            w = words[words["class_id"] == cid] if words is not None else None
            st = speech_table(v, w, person, g["t_s"].to_numpy(float))
            ok = st[(st["speech_share"] >= min_share) & st["audio_ok"]]
            if exclude is not None and len(exclude):
                ex = exclude[(exclude["class_id"] == cid) & (exclude["person"] == person)]["t_s"]
                if len(ex):
                    d = np.abs(ok["t_s"].to_numpy()[:, None] - ex.to_numpy()[None, :]).min(1)
                    ok = ok[d >= min_gap_s]
            keep, last = [], -math.inf                     # at least min_gap_s apart
            for tt in np.sort(ok["t_s"].to_numpy()):
                if tt - last >= min_gap_s:
                    keep.append(tt)
                    last = tt
            cands.append(pd.DataFrame({"class_id": cid, "person": person, "t_s": keep}))
        c = pd.concat(cands, ignore_index=True) if cands else pd.DataFrame(columns=["class_id", "person", "t_s"])
        avail[person] = len(c)
        quota = _equal_quotas(c.groupby("class_id").size().sort_index(), min(n_need, len(c)))
        for cid, q in quota.items():
            if q > 0:
                g = c[c["class_id"] == cid].sort_values("t_s")
                idx = np.unique(np.linspace(0, len(g) - 1, q).round().astype(int))
                out.append(g.iloc[idx])
    lst = (pd.concat(out, ignore_index=True).assign(list="stills_speaking") if out
           else pd.DataFrame(columns=["class_id", "person", "t_s", "list"]))
    return lst, avail


def run_burst_audio(out_dir: Path = DENSE_DIR, class_ids: Iterable[int] | None = None,
                    max_minutes: float = 0.0) -> int:
    """The audio pass over every class with a burst log (or the given ones), sequentially."""
    logs = sorted((out_dir / "bursts").glob("*.parquet"))
    cids = [int(p.stem) for p in logs if p.stem.isdigit()]
    if class_ids is not None:
        cids = [c for c in cids if c in set(class_ids)]
    t_start = time.time()
    deadline = t_start + max_minutes * 60 if max_minutes else None
    tot = {"with_audio": 0, "no_audio": {}}
    for cid in cids:
        t0 = time.time()
        try:
            s = run_burst_audio_class(cid, out_dir=out_dir, deadline=deadline)
        except Exception as exc:  # noqa: BLE001
            print(f"audio class {cid}: FAILED {short_error(exc)}", flush=True)
            continue
        tot["with_audio"] += s["with_audio"]
        for k, v in s["no_audio"].items():
            tot["no_audio"][k] = tot["no_audio"].get(k, 0) + v
        if s["with_audio"] or s["no_audio"]:
            print(f"audio class {cid}: {s['with_audio']} with audio, without {s['no_audio']}, "
                  f"{time.time() - t0:.0f} s", flush=True)
        if s["stopped"]:
            print("audio pass stopped at the time limit; run it again to continue", flush=True)
            return 2
    print(f"audio pass finished: {tot['with_audio']} with audio, without {tot['no_audio']}, "
          f"{(time.time() - t_start) / 60:.1f} min", flush=True)
    return 0


def burst_report(out_dir: Path = DENSE_DIR) -> str:
    """Numbers only: bursts per list, person and status; frames per burst; audio."""
    lg = pd.concat([pd.read_parquet(f) for f in (out_dir / "bursts").glob("*.parquet")],
                   ignore_index=True)
    lines = [f"bursts: {len(lg)} in {lg['class_id'].nunique()} classes",
             lg.pivot_table(index=["list", "person"], columns="status", values="t_s",
                            aggfunc="size", fill_value=0).to_string()]
    w = lg[lg["status"] == "written"].copy()
    lines.append("frames per written burst: " + str(w["n_written"].value_counts().sort_index(
        ascending=False).to_dict()))
    if "audio" in w:
        w["audio_b"] = w["audio"].fillna(False).astype(bool)
        w["alone"] = w["audio_b"] & (w["speech_share"].astype(float) >= 0.5)
        g = w.groupby(["list", "person"]).agg(
            written=("t_s", "size"), audio=("audio_b", "sum"),
            audio_speaking=("alone", "sum"), not_done=("audio", lambda s: int(s.isna().sum())))
        g["audio_silent"] = g["audio"] - g["audio_speaking"]
        lines.append(g.to_string())
        lines.append("no audio because: " + str(w.loc[~w["audio_b"] & w["audio"].notna(),
                                                     "audio_reason"].value_counts().to_dict()))
    size = sum(f.stat().st_size for f in out_dir.rglob("*") if f.suffix in (".jpg", ".wav"))
    lines.append(f"disk: {size / 1e6:.1f} MB (jpg + wav)")
    return "\n".join(lines)


def run_bursts(lists: list[Path], out_dir: Path = DENSE_DIR, max_minutes: float = 0.0) -> int:
    """Sequential over classes, one process, one ffmpeg at a time."""
    cv2.setNumThreads(2)
    moments = pd.concat([pd.read_csv(p) for p in lists], ignore_index=True)
    order = {name: i for i, name in enumerate(dict.fromkeys(moments["list"]))}
    moments["_o"] = moments["list"].map(order)
    t_start = time.time()
    deadline = t_start + max_minutes * 60 if max_minutes else None
    models = Models(need_sface=False)
    total = {"written": 0, "dropped": {}}
    for lst in sorted(order, key=order.get):                 # list (a) fully before list (b)
        part = moments[moments["list"] == lst]
        for cid, g in part.groupby("class_id", sort=True):
            if deadline is not None and time.time() > deadline:
                print(f"stopped at the time limit ({max_minutes:.0f} min); run the same "
                      f"command again to continue", flush=True)
                return 2
            t0 = time.time()
            try:
                s = run_bursts_class(int(cid), g, models=models, out_dir=out_dir,
                                     deadline=deadline)
            except Exception as exc:  # noqa: BLE001 - one class must not stop the run
                print(f"{lst} class {cid}: FAILED {short_error(exc)}", flush=True)
                continue
            total["written"] += s["written"]
            for k, v in s["dropped"].items():
                total["dropped"][k] = total["dropped"].get(k, 0) + v
            if s["todo"]:
                print(f"{lst} class {cid}: {s['written']} bursts written, dropped {s['dropped']}, "
                      f"{s['skipped_done']} already done, {time.time() - t0:.0f} s", flush=True)
            if s["stopped"]:
                print("stopped at the time limit; run the same command again to continue",
                      flush=True)
                return 2
    print(f"bursts finished: {total['written']} written, dropped {total['dropped']}, "
          f"{(time.time() - t_start) / 60:.1f} min", flush=True)
    return 0


# --------------------------------------------------------------------------- CLI


def _job(args: tuple) -> dict:
    cid, people, cfg_dict, out_dir, labels_dir = args
    cv2.setNumThreads(2)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("oncue").setLevel(logging.WARNING)
    try:
        return extract_class(cid, tuple(people), Config(**cfg_dict), out_dir=Path(out_dir),
                             labels_dir=Path(labels_dir))
    except Exception as exc:  # noqa: BLE001 - one class must not stop the batch
        return {"class_id": int(cid), "error": short_error(exc)}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("class_ids", nargs="*", type=int, help="explicit class ids")
    ap.add_argument("--watson-classes", action="store_true",
                    help="every scanned class taught by Watson (both people)")
    ap.add_argument("--watson-course", default="CS156",
                    help="course whose teacher is Watson (default CS156)")
    ap.add_argument("--brady-extra", type=int, default=0, metavar="N",
                    help="N further classes for Brady only, spread over semesters and courses")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--every", type=float, default=CFG.every_s, help="seconds between frames")
    ap.add_argument("--min-stage-px", type=int, default=CFG.stage_min_px)
    ap.add_argument("--no-stage", action="store_true",
                    help="strip tiles only (the default; kept for old commands)")
    ap.add_argument("--stage-only", action="store_true",
                    help="main-stage faces only, written under --out (default "
                         "private/faces_stage); needs the class's strip crops for its labels")
    ap.add_argument("--all-frames", action="store_true",
                    help="stage-only: a frame every --every s instead of keyframes only")
    ap.add_argument("--templates-from", type=Path, default=OUT_DIR,
                    help="strip crops the name-label templates are learnt from")
    ap.add_argument("--course", default=None, help="keep only classes of this course code")
    ap.add_argument("--make-burst-lists", action="store_true",
                    help="write private/faces_dense/lists/{pairs,stills}.csv and stop")
    ap.add_argument("--stills-per-person", type=int, default=300)
    ap.add_argument("--bursts", nargs="+", type=Path, metavar="LIST.csv",
                    help="dense bursts (every frame of t +- 0.6 s) for the listed moments")
    ap.add_argument("--burst-audio", action="store_true",
                    help="audio pass: audio.wav for every written burst whose window has no "
                         "other speaker (resumable)")
    ap.add_argument("--make-speaking-stills", action="store_true",
                    help="write lists/stills_speaking.csv so that at least half of each "
                         "person's stills (and up to --speaking-target) are speaking alone")
    ap.add_argument("--speaking-target", type=int, default=300)
    ap.add_argument("--burst-report", action="store_true", help="numbers on the dense bursts")
    ap.add_argument("--max-minutes", type=float, default=0.0,
                    help="bursts: stop cleanly after this many minutes (resume by rerunning)")
    ap.add_argument("--max-classes", type=int, default=0, help="stop after this many classes")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--list", action="store_true", help="print the plan only; stream nothing")
    return ap


def plan(args) -> list[tuple[int, tuple[str, ...]]]:
    classes = pd.read_parquet(TABLES_DIR / "classes.parquet")
    scanned = scanned_ids()
    teacher_of = teacher_lookup()
    watson = set(watson_class_ids(classes, teacher_of, args.watson_course, scanned))
    jobs: list[tuple[int, tuple[str, ...]]] = []
    seen: set[int] = set()

    def add(cid: int, people: tuple[str, ...]):
        if cid not in seen:
            seen.add(cid)
            jobs.append((cid, people))

    for cid in args.class_ids:
        if cid not in scanned:
            print(f"class {cid}: no stored strip tiles; skipped", flush=True)
            continue
        add(cid, PEOPLE if cid in watson else (BRADY,))
    if args.watson_classes:
        for cid in sorted(watson):
            add(cid, PEOPLE)
    if args.brady_extra:
        qc_p = TABLES_DIR / "hand_qc.parquet"
        qc = pd.read_parquet(qc_p) if qc_p.exists() else None
        for cid in brady_extra_ids(classes, args.brady_extra, args.seed, exclude=watson,
                                   scanned=scanned, qc=qc):
            add(cid, (BRADY,))
    if args.course:
        keep = set(classes.loc[classes["course_code"] == args.course, "class_id"].astype(int))
        jobs = [j for j in jobs if j[0] in keep]
    if args.stage_only:
        have = [j for j in jobs if index_path(j[0], args.templates_from).exists()]
        if len(have) < len(jobs):
            print(f"{len(jobs) - len(have)} classes have no strip crops to learn labels from; "
                  f"skipped", flush=True)
        jobs = have
    return jobs


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("oncue").setLevel(logging.WARNING)
    if args.make_burst_lists:
        lists = make_burst_lists(per_person=args.stills_per_person)
        d = (args.out or DENSE_DIR) / "lists"
        d.mkdir(parents=True, exist_ok=True)
        for name, df in lists.items():
            df.to_csv(d / f"{name}.csv", index=False)
            print(f"{name}: {len(df)} moments in {df['class_id'].nunique()} classes "
                  f"{df.groupby('person').size().to_dict()} -> {d / (name + '.csv')}", flush=True)
        return 0
    if args.burst_report:
        print(burst_report(args.out or DENSE_DIR), flush=True)
        return 0
    if args.make_speaking_stills:
        d = args.out or DENSE_DIR
        lg = pd.concat([pd.read_parquet(f) for f in (d / "bursts").glob("*.parquet")],
                       ignore_index=True)
        st = lg[(lg["list"].astype(str).str.startswith("stills")) & (lg["status"] == "written")]
        if "audio" not in st or st["audio"].isna().any():
            raise SystemExit("run --burst-audio first: the speaking-alone count needs it")
        alone = st["audio"].astype(bool) & (st["speech_share"].astype(float) >= 0.5)
        need = {}
        for p in PEOPLE:
            a, n = int(alone[st["person"] == p].sum()), int((st["person"] == p).sum())
            need[p] = max(0, max(n - a, args.speaking_target) - a)
            print(f"{p}: {n} stills written, {a} speaking alone with audio; asking for "
                  f"{need[p]} more (about 1/0.75 of them to allow for drops)", flush=True)
        need = {p: int(math.ceil(v / 0.75)) for p, v in need.items()}
        tried = pd.concat([pd.read_csv(f) for f in (d / "lists").glob("*.csv")
                           if f.stem != "stills_speaking"], ignore_index=True)
        lst, avail = make_speaking_stills(need, exclude=tried)
        lst.to_csv(d / "lists" / "stills_speaking.csv", index=False)
        print(f"stills_speaking: {lst.groupby('person').size().to_dict()} moments; speaking-alone "
              f"moments available at cleaned strip crops: {avail}", flush=True)
        return 0
    if args.burst_audio:
        return run_burst_audio(args.out or DENSE_DIR, args.class_ids or None, args.max_minutes)
    if args.bursts:
        rc = run_bursts(args.bursts, args.out or DENSE_DIR, args.max_minutes)
        if rc == 0:
            cids = set()
            for p in args.bursts:
                cids |= set(pd.read_csv(p)["class_id"].astype(int))
            rc = run_burst_audio(args.out or DENSE_DIR, sorted(cids), args.max_minutes)
        return rc
    if args.out is None:
        args.out = STAGE_OUT_DIR if args.stage_only else OUT_DIR
    if args.stage_only and args.out.resolve() == args.templates_from.resolve():
        raise SystemExit("--stage-only must write somewhere else than the strip crops")
    jobs = plan(args)
    left = [(c, p) for c, p in jobs if not index_path(c, args.out).exists()]
    todo = left[:args.max_classes] if args.max_classes else left
    print(f"{len(jobs)} classes selected, {len(jobs) - len(left)} already done, "
          f"{len(todo)} to run with {args.workers} workers", flush=True)
    if args.list:
        for cid, people in todo:
            print(f"  {cid}: {'+'.join(people)}", flush=True)
        return 0
    cfg = Config(every_s=args.every, stage_min_px=args.min_stage_px, stage=args.stage_only,
                 keyframes=args.stage_only and not args.all_frames)
    for p in (YUNET_FILE,) + ((SFACE_FILE,) if cfg.stage else ()):
        if not (MODELS_DIR / p).exists():
            raise SystemExit(f"missing model {p} in {MODELS_DIR}")
    t0, done, failed = time.time(), 0, 0
    jobs_args = [(cid, people, asdict(cfg), str(args.out), str(args.templates_from))
                 for cid, people in todo]

    def results():
        if args.workers <= 1:                   # one process: no pool, nothing to spawn
            for ja in jobs_args:
                yield _job(ja)
            return
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            for fut in as_completed([pool.submit(_job, ja) for ja in jobs_args]):
                yield fut.result()

    for r in results():
        if "error" in r:
            failed += 1
            print(f"class {r['class_id']}: FAILED {r['error']}", flush=True)
            continue
        done += 1
        print(f"class {r['class_id']} [{done + failed}/{len(todo)}]: "
              f"brady strip {r['brady_strip']} stage {r['brady_stage']}, "
              f"watson strip {r['watson_strip']} stage {r['watson_stage']}; "
              f"{r['video_s'] / 60:.0f} min video in {r['wall_s'] / 60:.1f} min "
              f"({r['x_realtime']}x); "
              + (f"stage {r['stage']}" if args.stage_only
                 else f"watson: {r['watson']}; brady: {r['brady']}"),
              flush=True)
    print(f"finished: {done} classes, {failed} failed, {(time.time() - t0) / 60:.1f} min",
          flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
