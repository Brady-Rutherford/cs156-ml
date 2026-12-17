"""Training arrays for the face autoencoders, built once from the crop index and cached.

    ../.venv/bin/python -m faces.ae.dataset --dry-run              # counts only, no JPEG opened
    ../.venv/bin/python -m faces.ae.dataset --classes 3 --out private/faces/ae_data/subset48.npz
    ../.venv/bin/python -m faces.ae.dataset                        # the full cached set

Reads `private/faces/index/<class_id>.parquet` and the strip-tile JPEGs written by
`faces/extract_crops.py`, and writes (all under `private/faces/ae_data/`, git-ignored):

* `faces48.npz`: `images` (N, 48, 48, 3) uint8 RGB, and per image `person` (0 brady,
  1 watson), `class_id`, `split` (0 train, 1 val, 2 test), `t_s`, `speaking`, `ring`,
  `face_px` (native face-box height), `crop_px` (native crop side), `fill` (largest share of
  the crop filled at an edge), `sharp_face`; `meta` is a JSON string (crop rule, counts).
* `split.csv`: class id, split, tile era, images per person. A rebuild keeps the classes of an
  existing split.csv (pinned), so held-out classes never change between builds.
* `build.json`: what each filter removed, per person, and the counts per person and split.
* `flagged_other_label.csv`: crops whose name label is not that person's (most are other
  people's tiles picked up when the strip reordered): file, class, time, scores. For review
  and deletion from `private/faces/`; they are never cached.

The crop rule (see README for the numbers behind it):

* A square around the detected face box: side = 1.3 x the box height, centre raised by
  0.1 x the box height (a little hair, less chin), resized to 48 x 48.
* The name label is never in the picture: the face box must end above the label band (a
  tolerance of 5% of its height), and crop rows that reach into the band are replaced by
  copies of the last clean row. The band is 19-20 px tall at every tile size, so its start
  is taken as min(measured start, tile height - 20).
* The speaking ring (5 px wide at every tile size) is never in the picture: the crop must stay
  6 px inside the tile; columns or rows beyond that are filled the same way. This margin is
  applied to every crop, ringed or not, so the fill pattern cannot reveal who was speaking.
* At most 10% of the crop side may be filled on any edge; crops needing more are dropped.
* Icons live in the top corners: crops touching the corner boxes (22% of the width, 30% of
  the height) are dropped, as are crops with the raised-hand icon anywhere in the tile.
* Right person: the tile's name label must match that person's own label (template of the
  label text built from the person's tiles in the class, normalised cross-correlation >= 0.8,
  text width within 20%). The index holds some tiles of other people (the strip reorders
  between the tile scan and the frame); this check removes them.
* Camera off and reactions (faces/camera_off.py's rules, applied to every tile read here):
  a profile picture on a black tile (black surround >= 0.9), a tile like the person's own
  camera-off tile (ncc >= 0.5: also the big round reaction emojis), every tile of a class in
  which at least half of the person's tiles are such, and every tile listed in
  private/faces/camera_off.csv (the purge record, so a fresh extraction stays clean).
* Overlays: tiles whose colour summary is unlike the person's usual tile in that class
  (consistency < 0.2) are dropped.
* Quality: face found with score >= 0.7, face box >= 16 px high, and not among the 10%
  blurriest faces (Laplacian variance) of that person in that class.

Split: by whole class, stratified by tile era (large tiles in the early classes, small later),
fixed seed. Sampling: each person is capped (default 20,000 images), spread over classes by
equal quotas (classes with fewer crops give their share to the others), and within a class the
kept crops are evenly spaced in time.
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

HERE = Path(__file__).resolve().parent
P3 = HERE.parents[1]                                   # pipeline3/
FACES_DIR = P3 / "private" / "faces"
DATA_DIR = FACES_DIR / "ae_data"
PEOPLE = ("brady", "watson")
SPLITS = ("train", "val", "test")
INDEX_COLS = ["class_id", "t_s", "person", "source", "file", "w", "h", "face_x", "face_y",
              "face_w", "face_h", "face_score", "label_y0", "hand_icon", "ring", "speaking",
              "sharp_face", "consistency"]


@dataclass(frozen=True)
class CropRule:
    size: int = 48              # output side in pixels
    side: float = 1.3           # crop side = side x face-box height
    lift: float = 0.10          # crop centre raised by lift x face-box height
    ring_px: int = 6            # the speaking ring is 5 px wide; stay 6 px inside the tile
    chin_tol: float = 0.05      # the face box may reach this share of its height into the label
    max_fill: float = 0.10      # at most this share of the crop side filled on any edge
    corner_w: float = 0.22      # icon boxes in the top-left and top-right corners
    corner_h: float = 0.30
    min_face_h: float = 16.0    # native face-box height
    min_score: float = 0.70
    sharp_q: float = 0.10       # drop the blurriest share of each (class, person)
    label_px: int = 20          # the name label is 19-20 px tall at every tile size
    min_label: float = 0.80     # the person's own name must match its template this well
    label_width_tol: float = 0.20   # ... and the label text be as wide as theirs (+-20%)
    min_consistency: float = 0.20   # tile colour summary vs the person's usual tile (overlays)

    def face_box(self, aspect: float = 0.77) -> tuple[float, float, float, float]:
        """Where the face box lands in the output, as fractions (x0, y0, x1, y1); `aspect` is
        the median width / height of the detector's boxes (0.77 on these crops)."""
        half_w = aspect / (2 * self.side)
        top = 0.5 + (self.lift - 0.5) / self.side
        bottom = 0.5 + (self.lift + 0.5) / self.side
        return 0.5 - half_w, top, 0.5 + half_w, bottom


RULE = CropRule()


# --------------------------------------------------------------------------- index


def load_index(faces_dir: Path = FACES_DIR, class_ids: list[int] | None = None) -> pd.DataFrame:
    files = sorted((faces_dir / "index").glob("*.parquet"))
    if class_ids:
        files = [f for f in files if int(f.stem) in set(class_ids)]
    frames = [pd.read_parquet(f, columns=INDEX_COLS) for f in files]
    frames = [f for f in frames if len(f)]
    if not frames:
        raise SystemExit(f"no crop index under {faces_dir / 'index'}")
    df = pd.concat(frames, ignore_index=True)
    df = df[df["source"] == "strip"].reset_index(drop=True)
    for c in ("w", "h", "label_y0", "face_x", "face_y", "face_w", "face_h", "face_score",
              "sharp_face", "t_s"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df["class_id"] = df["class_id"].astype(int)
    for c in ("person", "source", "file"):
        df[c] = df[c].astype(object)
    for c in ("hand_icon", "ring", "speaking"):
        df[c] = df[c].fillna(False).astype(bool)
    df["consistency"] = pd.to_numeric(df["consistency"], errors="coerce").astype(float)
    return df


def label_top(df: pd.DataFrame, rule: CropRule = RULE) -> np.ndarray:
    """First row of the name label. The band is 19-20 px at every tile size; a measured start
    lower than h - 20 caught only the descender of the text (8-9 px, 17% of one person's
    crops), so the start is never taken below h - label_px."""
    return np.minimum(df["label_y0"].to_numpy(float), df["h"].to_numpy(float) - rule.label_px)


def crop_boxes(df: pd.DataFrame, rule: CropRule = RULE) -> pd.DataFrame:
    """The crop square of every row in tile pixels (x0, y0, side) and how much of it falls
    outside the clean region (fractions of the side, per edge)."""
    fh = df["face_h"].to_numpy(float)
    side = rule.side * fh
    cx = df["face_x"].to_numpy(float) + df["face_w"].to_numpy(float) / 2
    cy = df["face_y"].to_numpy(float) + fh / 2 - rule.lift * fh
    x0, y0 = cx - side / 2, cy - side / 2
    w, h = (df[c].to_numpy(float) for c in ("w", "h"))
    ly = label_top(df, rule)
    r = float(rule.ring_px)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame({
            "x0": x0, "y0": y0, "side": side,
            "fill_left": np.maximum(0, r - x0) / side,
            "fill_right": np.maximum(0, x0 + side - (w - r)) / side,
            "fill_top": np.maximum(0, r - y0) / side,
            "fill_bottom": np.maximum(0, y0 + side - ly) / side,
        }, index=df.index)
    cw, ch = rule.corner_w * w, rule.corner_h * h
    out["corner"] = (y0 < ch) & ((x0 < cw) | (x0 + side > w - cw))
    out["fill"] = out[["fill_left", "fill_right", "fill_top", "fill_bottom"]].max(axis=1)
    return out


def filter_reasons(df: pd.DataFrame, boxes: pd.DataFrame, rule: CropRule = RULE) -> pd.DataFrame:
    """One boolean column per reason to drop a row (several can hold); `keep` = none hold.
    Applied in this order for the counts in build.json."""
    face = df["face_h"].notna() & df["face_w"].notna()
    r = pd.DataFrame(index=df.index)
    for c in ("class_dropped", "camera_off", "reaction"):       # tile checks, when computed
        if c in df:
            r[c] = df[c].fillna(False).astype(bool)
    r["no_face"] = ~face | (df["face_score"].fillna(0) < rule.min_score)
    r["hand_icon"] = df["hand_icon"]
    r["small_face"] = df["face_h"].fillna(0) < rule.min_face_h
    r["chin_in_label"] = (df["face_y"] + df["face_h"]) > label_top(df, rule) + rule.chin_tol * df["face_h"]
    r["needs_fill"] = boxes["fill"].fillna(1.0) > rule.max_fill
    r["icon_corner"] = boxes["corner"].fillna(True)
    if "label_score" in df:
        r["other_label"] = (df["label_score"].fillna(0) < rule.min_label) | (
            (df["label_width"].fillna(0) - 1).abs() > rule.label_width_tol)
    r["odd_tile"] = df["consistency"].fillna(-1) < rule.min_consistency
    sharp = df["sharp_face"].where(face)
    q = sharp.groupby([df["class_id"], df["person"]]).transform(lambda s: s.quantile(rule.sharp_q))
    r["blurry"] = sharp.isna() | (sharp < q)
    r["keep"] = ~r.any(axis=1)
    return r


def drop_counts(df: pd.DataFrame, reasons: pd.DataFrame) -> dict:
    """Rows removed by each filter in turn (a row counts for the first reason that holds)."""
    out: dict = {}
    for p in PEOPLE:
        m = (df["person"] == p).to_numpy()
        left = m.copy()
        d = {"crops": int(m.sum())}
        for c in reasons.columns:
            if c == "keep":
                continue
            hit = left & reasons[c].to_numpy()
            d[c] = int(hit.sum())
            left &= ~hit
        d["kept"] = int(left.sum())
        out[p] = d
    return out


def _text_mask(band: np.ndarray) -> np.ndarray:
    """White label text (low saturation, high value), blurred by 1 px against jitter."""
    hsv = cv2.cvtColor(np.ascontiguousarray(band), cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] < 40) & (hsv[..., 2] > 225)).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), 1.0)


def _text_width(m: np.ndarray, thr: float = 0.35) -> int:
    """Columns spanned by label text in a (blurred) mask."""
    cols = np.flatnonzero(m.max(0) >= thr)
    return int(cols[-1] - cols[0] + 1) if len(cols) else 0


def label_scores(df: pd.DataFrame, faces_dir: Path = FACES_DIR, rule: CropRule = RULE,
                 min_group: int = 50) -> tuple[np.ndarray, np.ndarray]:
    masks, _, _ = read_tiles(df, faces_dir, rule)
    return scores_from_masks(df, masks, rule, min_group)


def read_tiles(df: pd.DataFrame, faces_dir: Path = FACES_DIR, rule: CropRule = RULE
               ) -> tuple[list, np.ndarray, np.ndarray]:
    """One read of every tile: its label-band text mask (uint8), its camera-off `black`
    measure, and its 64 x 64 grey values over camera_off.AREA (uint8, for the template)."""
    band_px = rule.label_px
    masks, blk = [], np.zeros(len(df))
    area = np.zeros((len(df), int(CO.AREA.sum())), np.uint8)
    for k, f in enumerate(df["file"]):
        tile = cv2.imread(str(faces_dir / f), cv2.IMREAD_COLOR)
        if tile is None:
            masks.append(np.zeros((band_px, 4), np.uint8))
            continue
        masks.append(np.round(_text_mask(tile[-band_px:]) * 255).astype(np.uint8))
        g = CO.grey64(tile)
        blk[k] = CO.black(g)
        area[k] = np.clip(g[CO.AREA], 0, 255).astype(np.uint8)
    return masks, blk, area


def scores_from_masks(df: pd.DataFrame, masks: list, rule: CropRule = RULE,
                      min_group: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """How well each tile's name label matches that person's usual label.

    Pipeline 1 found the tile by its name label, and it is right for almost every frame, so
    the mean text mask of a person's tiles of one geometry is that person's label. Its text is cut out as
    a template and searched in each tile's label band (normalised cross-correlation, any
    shift, so a name followed by an icon still matches). Another person's name scores low.
    The label font differs between classes, so the template is built per class first, and
    across classes only for tile geometries with fewer than `min_group` tiles in a class."""
    band_px = rule.label_px
    score = np.zeros(len(df))
    width = np.zeros(len(df))                      # text width / the person's label width
    done = np.zeros(len(df), bool)
    levels = (df.groupby(["class_id", "person", "w", "h"]).indices,    # same class: same font
              df.groupby(["person", "w", "h"]).indices,                # same tile geometry
              df.groupby(["person", "h"]).indices)                     # last resort
    for level, groups in enumerate(levels):
        for _, g in groups.items():
            g = g[~done[g]]
            if not len(g) or (len(g) < min_group and level < 2):
                continue
            wmax = max(masks[i].shape[1] for i in g)
            stack = np.zeros((len(g), band_px, wmax), np.float32)
            for j, i in enumerate(g):
                w = masks[i].shape[1]
                a = (wmax - w) // 2
                stack[j, :, a:a + w] = masks[i] / 255.0
            ref = stack.mean(0)
            if ref.max() <= 0:
                done[g] = True
                continue
            rows = np.flatnonzero(ref.max(1) >= 0.3 * ref.max())
            cols = np.flatnonzero(ref.max(0) >= 0.3 * ref.max())
            tpl = ref[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
            ref_w = max(1, int(np.median([_text_width(stack[j]) for j in range(len(g))])))
            for j, i in enumerate(g):
                m = stack[j]
                width[i] = _text_width(m) / ref_w
                if m.max() <= 0 or tpl.std() == 0:
                    continue
                pad = max(0, tpl.shape[1] - m.shape[1])
                if pad:
                    m = np.pad(m, ((0, 0), (0, pad)))
                score[i] = float(cv2.matchTemplate(m, tpl, cv2.TM_CCOEFF_NORMED).max())
            done[g] = True
    return score, width


def camera_off_flags(df: pd.DataFrame, blk: np.ndarray, area: np.ndarray,
                     faces_dir: Path = FACES_DIR) -> pd.DataFrame:
    """faces/camera_off.py's rules on the tiles read here, plus its purge record.

    camera_off     black surround >= 0.9 (a profile picture on a black tile), or listed so
    reaction       like the person's own camera-off tile (ncc >= 0.5: round emoji on a flat
                   tint), needs >= 5 black tiles of that person for the template; or listed so
    class_dropped  at least half of the person's tiles in the class are flagged, or the
                   record marks the class as dropped whole"""
    out = pd.DataFrame(index=df.index)
    out["black"] = blk
    out["ncc"] = np.nan
    for _, ix in df.groupby("person").indices.items():
        off = blk[ix] >= CO.BLACK_MIN
        if off.sum() >= 5:
            tpl = CO._unit(np.median(area[ix][off].astype(np.float32), 0))
            v = np.empty(len(ix))
            for a in range(0, len(ix), 4096):
                v[a:a + 4096] = CO._unit(area[ix[a:a + 4096]].astype(np.float32)) @ tpl
            out.iloc[ix, out.columns.get_loc("ncc")] = v
    cam = out["black"] >= CO.BLACK_MIN
    rea = ~cam & (out["ncc"].fillna(-1) >= CO.NCC_MIN)
    listed_cam = listed_other = pd.Series(False, index=df.index)
    whole: set = set()
    rec_path = faces_dir / "camera_off.csv"
    if rec_path.exists():
        rec = pd.read_csv(rec_path)
        why = dict(zip(rec["file"], rec["why"]))
        w = df["file"].map(why)
        listed_cam = w.eq("camera off").fillna(False).astype(bool)
        listed_other = (w.notna() & ~listed_cam).astype(bool)
        whole = {(p, int(c)) for p, c in zip(rec.loc[rec["whole_class"].astype(bool), "person"],
                                            rec.loc[rec["whole_class"].astype(bool), "class_id"])}
    out["camera_off"] = cam | listed_cam
    out["reaction"] = (rea | listed_other) & ~out["camera_off"]
    flagged = out["camera_off"] | out["reaction"]
    share = flagged.groupby([df["person"], df["class_id"]]).transform("mean")
    in_whole = pd.Series([(p, int(c)) in whole for p, c in zip(df["person"], df["class_id"])],
                         index=df.index)
    out["class_dropped"] = (share >= CO.CLASS_SHARE) | in_whole
    out["listed"] = listed_cam | listed_other
    return out


def listed_flags(df: pd.DataFrame, faces_dir: Path = FACES_DIR) -> pd.DataFrame:
    """The purge record alone (no tile read): rows listed in camera_off.csv and classes it
    drops whole. For callers that never open the tiles (stack.py's frame pools)."""
    out = pd.DataFrame(False, index=df.index, columns=["camera_off", "reaction", "class_dropped"])
    rec_path = faces_dir / "camera_off.csv"
    if not rec_path.exists():
        return out
    rec = pd.read_csv(rec_path)
    why = df["file"].map(dict(zip(rec["file"], rec["why"])))
    out["camera_off"] = why.eq("camera off").fillna(False).astype(bool)
    out["reaction"] = (why.notna() & ~out["camera_off"]).astype(bool)
    whole = {(p, int(c)) for p, c in zip(rec.loc[rec["whole_class"].astype(bool), "person"],
                                        rec.loc[rec["whole_class"].astype(bool), "class_id"])}
    out["class_dropped"] = [(p, int(c)) in whole for p, c in zip(df["person"], df["class_id"])]
    return out


def camera_off_counts(df: pd.DataFrame) -> dict:
    """Rows each camera-off rule holds for (rules overlap), and the classes dropped whole."""
    out = {}
    for p in PEOPLE:
        d = df[df["person"] == p]
        out[p] = {"tiles": int(len(d)), "camera_off": int(d["camera_off"].sum()),
                  "reaction": int(d["reaction"].sum()),
                  "class_dropped_rows": int(d["class_dropped"].sum()),
                  "listed_in_record": int(d["listed"].sum()),
                  "classes_dropped": sorted(int(c) for c in d.loc[d["class_dropped"], "class_id"].unique())}
    return out


# --------------------------------------------------------------------------- split, sampling


def tile_era(df: pd.DataFrame, large_from: float = 80.0) -> pd.Series:
    """'large' or 'small' per class from the median label row (the early classes have tiles
    about 141-173 px wide, the later ones 80-102 px)."""
    med = df.groupby("class_id")["label_y0"].median()
    return pd.Series(np.where(med >= large_from, "large", "small"), index=med.index, name="era")


def split_classes(df: pd.DataFrame, seed: int = 0, test_frac: float = 0.2,
                  val_frac: float = 0.15) -> pd.DataFrame:
    """Whole classes to train / val / test, stratified by tile era. Only classes with both
    people can go to val or test; every other class trains. At least one class per era goes
    to val and to test when the era has three or more classes with both people."""
    era = tile_era(df)
    has = pd.crosstab(df["class_id"], df["person"]).reindex(columns=list(PEOPLE), fill_value=0)
    both = set(has.index[(has > 0).all(axis=1)].astype(int))
    rng = np.random.default_rng(seed)
    split = {int(c): "train" for c in era.index}
    for e in sorted(era.unique()):
        cand = np.array(sorted(int(c) for c in era.index[era == e] if c in both), dtype=int)
        n = len(cand)
        if n < 3:
            continue
        order = rng.permutation(cand)
        n_test = max(1, int(round(test_frac * n)))
        n_val = max(1, int(round(val_frac * n)))
        for c in order[:n_test]:
            split[int(c)] = "test"
        for c in order[n_test:n_test + n_val]:
            split[int(c)] = "val"
    counts = df.groupby(["class_id", "person"]).size().unstack(fill_value=0)
    out = pd.DataFrame({"class_id": list(split), "split": list(split.values())})
    out["era"] = out["class_id"].map(era)
    for p in PEOPLE:
        out[f"n_{p}"] = out["class_id"].map(counts[p] if p in counts else {}).fillna(0).astype(int)
    return out.sort_values("class_id").reset_index(drop=True)


def pinned_split(df: pd.DataFrame, split_csv: Path) -> pd.DataFrame:
    """The classes of an earlier split.csv keep their split; a class it does not list trains.
    Rebuilding the cache after a purge then changes rows, never which classes are held out."""
    old = pd.read_csv(split_csv)
    era = tile_era(df)
    out = pd.DataFrame({"class_id": sorted(int(c) for c in df["class_id"].unique())})
    out["split"] = out["class_id"].map(dict(zip(old["class_id"].astype(int), old["split"]))).fillna("train")
    out["era"] = out["class_id"].map(era)
    counts = df.groupby(["class_id", "person"]).size().unstack(fill_value=0)
    for p in PEOPLE:
        out[f"n_{p}"] = out["class_id"].map(counts[p] if p in counts else {}).fillna(0).astype(int)
    return out


def quotas(counts: pd.Series, cap: int) -> pd.Series:
    """Equal quotas over groups (water filling): a group with fewer items than the quota keeps
    all of them and the rest is shared by the others. Sum = min(cap, counts.sum())."""
    counts = counts.astype(int)
    q = pd.Series(0, index=counts.index, dtype=int)
    left, todo = int(cap), list(counts.index)
    while todo and left > 0:
        share = left // len(todo)
        small = [g for g in todo if counts[g] - q[g] <= share]
        if not small:
            if share == 0:                                  # hand out the last few one by one
                for g in sorted(todo, key=lambda g: -(counts[g] - q[g]))[:left]:
                    q[g] += 1
                break
            for g in todo:
                q[g] += share
            left -= share * len(todo)
            todo = [g for g in todo if q[g] < counts[g]]
            continue
        for g in small:
            left -= counts[g] - q[g]
            q[g] = counts[g]
        todo = [g for g in todo if g not in small]
    return q


def even_pick(n: int, k: int) -> np.ndarray:
    """k of n positions, evenly spaced (n >= k)."""
    if k >= n:
        return np.arange(n)
    return np.floor((np.arange(k) + 0.5) * n / k).astype(int)


def select(df: pd.DataFrame, cap_per_person: int) -> pd.DataFrame:
    """Rows to cache: per person, equal quotas over classes, evenly spaced in time."""
    parts = []
    for p in PEOPLE:
        d = df[df["person"] == p]
        if not len(d):
            continue
        q = quotas(d.groupby("class_id").size(), cap_per_person)
        for cid, g in d.groupby("class_id"):
            g = g.sort_values("t_s", kind="stable")
            parts.append(g.iloc[even_pick(len(g), int(q[cid]))])
    return pd.concat(parts).sort_values(["person", "class_id", "t_s"], kind="stable")


# --------------------------------------------------------------------------- pixels


def crop_image(tile: np.ndarray, x0: float, y0: float, side: float, label_y0: float,
               rule: CropRule = RULE) -> np.ndarray:
    """The square crop of a BGR tile as RGB uint8 (size x size). Only the clean region (inside
    the ring margin, above the label band) is read; anything beyond it is filled with copies
    of the nearest clean row or column."""
    h, w = tile.shape[:2]
    r = rule.ring_px
    yb = int(min(h, max(r + 1, int(label_y0))))
    clean = tile[r:yb, r:max(r + 1, w - r)]
    X0, Y0, S = int(round(x0)) - r, int(round(y0)) - r, max(2, int(round(side)))
    ch, cw = clean.shape[:2]
    left, top = max(0, -X0), max(0, -Y0)
    right, bottom = max(0, X0 + S - cw), max(0, Y0 + S - ch)
    if left or top or right or bottom:
        clean = cv2.copyMakeBorder(clean, top, bottom, left, right, cv2.BORDER_REPLICATE)
    crop = clean[Y0 + top:Y0 + top + S, X0 + left:X0 + left + S]
    interp = cv2.INTER_AREA if S > rule.size else cv2.INTER_CUBIC
    out = cv2.resize(crop, (rule.size, rule.size), interpolation=interp)
    return np.ascontiguousarray(out[..., ::-1])


def decode_rows(rows: pd.DataFrame, boxes: pd.DataFrame, faces_dir: Path, rule: CropRule = RULE,
                log_every: int = 5000) -> np.ndarray:
    """Read and crop the selected JPEGs one by one into one preallocated uint8 array."""
    out = np.zeros((len(rows), rule.size, rule.size, 3), np.uint8)
    t0 = time.time()
    for i, (ix, r) in enumerate(rows.iterrows()):
        tile = cv2.imread(str(faces_dir / r["file"]), cv2.IMREAD_COLOR)
        if tile is None:
            raise FileNotFoundError(f"crop missing: row {ix}")
        b = boxes.loc[ix]
        out[i] = crop_image(tile, b["x0"], b["y0"], b["side"], r["label_top"], rule)
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1}/{len(rows)} decoded ({time.time() - t0:.0f} s)", flush=True)
    return out


# --------------------------------------------------------------------------- build


def stack_rows(sel: pd.DataFrame, df: pd.DataFrame, boxes: pd.DataFrame, reasons: pd.DataFrame,
               faces_dir: Path, rule: CropRule, n: int, scale: float = 2.0
               ) -> tuple[np.ndarray, np.ndarray]:
    """Each selected crop replaced by a stack of up to n registered frames of the same person
    and class (stack.py: time neighbours within 4 s only, the setting that beat a single frame
    against the stage faces), shrunk to rule.size. Returns images and frames used."""
    from dataclasses import replace

    from . import stack as S

    d = df.join(boxes[["x0", "y0", "side", "fill"]])
    other = [c for c in reasons.columns if c not in ("keep", "blurry")]
    d["pool_ok"] = ~reasons[other].any(axis=1)
    d["sharp_ok"] = d["pool_ok"] & ~reasons["blurry"]
    d["_ix"] = d.index
    pca = S.load_pca_codes() if Path(faces_dir) == FACES_DIR else None
    cfg = replace(S.BEST, n=n, scale=scale)       # time neighbours only: what helped
    where = {ix: k for k, ix in enumerate(sel.index)}
    out = np.zeros((len(sel), rule.size, rule.size, 3), np.uint8)
    used = np.zeros(len(sel), np.int16)
    t0 = time.time()
    for (_cid, _p), g in d[d["pool_ok"]].groupby(["class_id", "person"]):
        if not g.index.isin(sel.index).any():
            continue
        pool = S.Pool(g, faces_dir, pca)
        for i in np.flatnonzero(pool.rows["_ix"].isin(sel.index).to_numpy()):
            st, info = pool.stack(i, cfg, (n,))
            img = cv2.resize(st[n], (rule.size, rule.size), interpolation=cv2.INTER_AREA)
            k = where[int(pool.rows["_ix"].iloc[i])]
            out[k] = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)
            used[k] = info["used"][n]
        print(f"  stacked class {_cid} {_p} ({time.time() - t0:.0f} s)", flush=True)
    return out, used


def build(faces_dir: Path = FACES_DIR, out: Path = DATA_DIR / "faces48.npz",
          rule: CropRule = RULE, cap_per_person: int = 20000, seed: int = 0,
          class_ids: list[int] | None = None, n_classes: int = 0, dry_run: bool = False,
          stack_n: int = 0, stack_scale: float = 2.0, split_csv: Path | None = None) -> dict:
    df = load_index(faces_dir, class_ids)
    if n_classes:                       # a quick subset: the first n classes with both people
        both = df.groupby("class_id")["person"].nunique()
        keep = [c for c in sorted(both.index) if both[c] == 2][:n_classes]
        df = df[df["class_id"].isin(keep)].reset_index(drop=True)
    df["label_top"] = label_top(df, rule)
    t0 = time.time()
    masks, blk, area = read_tiles(df, faces_dir, rule)
    df["label_score"], df["label_width"] = scores_from_masks(df, masks, rule)
    del masks
    df = df.join(camera_off_flags(df, blk, area, faces_dir))
    del area
    t_label = time.time() - t0
    boxes = crop_boxes(df, rule)
    reasons = filter_reasons(df, boxes, rule)
    drops = drop_counts(df, reasons)
    pinned = split_csv is not None and Path(split_csv).exists()
    split = pinned_split(df, Path(split_csv)) if pinned else split_classes(df, seed)
    kept = df[reasons["keep"]].copy()
    kept["split"] = kept["class_id"].map(split.set_index("class_id")["split"])
    sel = select(kept, cap_per_person)
    table = sel.groupby(["person", "split"]).size().unstack(fill_value=0).reindex(
        columns=list(SPLITS), fill_value=0)
    report = {
        "rule": asdict(rule), "cap_per_person": cap_per_person, "seed": seed,
        "split_pinned_from": str(split_csv) if pinned else None,
        "tile_checks_s": round(t_label, 1),
        "camera_off": camera_off_counts(df),
        "label_score_hist": {p: np.histogram(df.loc[df["person"] == p, "label_score"],
                                             bins=[-1, .2, .4, .5, .6, .7, .8, .9, 1.01])[0].tolist()
                             for p in PEOPLE},
        "classes": int(df["class_id"].nunique()),
        "filters": drops,
        "kept_per_person": {p: int((kept["person"] == p).sum()) for p in PEOPLE},
        "cached": {p: {s: int(table.loc[p, s]) if p in table.index else 0 for s in SPLITS}
                   for p in PEOPLE},
        "classes_per_split": {s: int((split["split"] == s).sum()) for s in SPLITS},
        "speaking_share": {p: {s: round(float(sel.loc[(sel["person"] == p) & (sel["split"] == s),
                                                      "speaking"].mean()), 3)
                               for s in SPLITS} for p in PEOPLE},
        "native_crop_px": {p: [round(float(v), 1) for v in boxes.loc[sel.index[sel["person"] == p],
                                                                     "side"].quantile([.1, .5, .9])]
                           for p in PEOPLE},
    }
    if dry_run:
        return report
    t0 = time.time()
    used = None
    if stack_n:
        images, used = stack_rows(sel, df, boxes, reasons, faces_dir, rule, stack_n, stack_scale)
        report["stack"] = {"n": stack_n, "scale": stack_scale,
                           "frames_used_median": float(np.median(used)) if len(used) else 0.0}
    else:
        images = decode_rows(sel, boxes, faces_dir, rule)
    split_code = sel["split"].map({s: i for i, s in enumerate(SPLITS)}).to_numpy(np.int8)
    meta = dict(report, face_box=rule.face_box(), people=list(PEOPLE), splits=list(SPLITS),
                built=time.strftime("%Y-%m-%d %H:%M"))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(
        tmp, images=images,
        person=sel["person"].map({p: i for i, p in enumerate(PEOPLE)}).to_numpy(np.int8),
        class_id=sel["class_id"].to_numpy(np.int32), split=split_code,
        t_s=sel["t_s"].to_numpy(np.float32), speaking=sel["speaking"].to_numpy(bool),
        ring=sel["ring"].to_numpy(bool), face_px=sel["face_h"].to_numpy(np.float32),
        crop_px=boxes.loc[sel.index, "side"].to_numpy(np.float32),
        fill=boxes.loc[sel.index, "fill"].to_numpy(np.float32),
        sharp_face=sel["sharp_face"].to_numpy(np.float32),
        **({"stack_used": used} if used is not None else {}),
        meta=np.array(json.dumps(meta)))
    tmp.replace(out)

    def side(name: str) -> Path:            # a stacked cache keeps its own side files
        return out.with_name(f"{out.stem}_{name}" if stack_n else name)

    split.to_csv(side("split.csv"), index=False)
    flag = df.loc[reasons["other_label"], ["file", "class_id", "person", "t_s", "label_score",
                                           "label_width", "consistency"]]
    flag.to_csv(side("flagged_other_label.csv"), index=False)
    report["flagged_other_label"] = {p: int((flag["person"] == p).sum()) for p in PEOPLE}
    report["decode_s"] = round(time.time() - t0, 1)
    report["npz_mb"] = round(out.stat().st_size / 1e6, 1)
    side("build.json").write_text(json.dumps(report, indent=1))
    return report


def print_report(rep: dict) -> None:
    print(f"classes: {rep['classes']}  ({rep['classes_per_split']}); split pinned from: "
          f"{rep.get('split_pinned_from')}")
    for p, d in rep.get("camera_off", {}).items():
        print(f"{p} camera-off rules (overlapping): {d}")
    for p, d in rep["filters"].items():
        steps = ", ".join(f"{k} -{v}" for k, v in d.items() if k not in ("crops", "kept"))
        print(f"{p}: {d['crops']} crops; {steps}; kept {d['kept']}")
    print("cached images (person x split):")
    for p, d in rep["cached"].items():
        print(f"  {p:7s} " + "  ".join(f"{s} {n:6d}" for s, n in d.items())
              + f"  total {sum(d.values())}   speaking share {rep['speaking_share'][p]}")
    print(f"native crop side p10/p50/p90: {rep['native_crop_px']}")
    if "npz_mb" in rep:
        print(f"wrote {rep['npz_mb']} MB in {rep['decode_s']} s")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--faces", type=Path, default=FACES_DIR)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "faces48.npz")
    ap.add_argument("--size", type=int, default=RULE.size)
    ap.add_argument("--cap", type=int, default=20000, help="images per person (all splits)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", type=int, default=0, help="only the first N classes (a test)")
    ap.add_argument("--dry-run", action="store_true", help="counts only; no JPEG is opened")
    ap.add_argument("--stack", type=int, default=0, metavar="N",
                    help="optional: each image a stack of N registered frames (stack.py); "
                         "written to faces<size>_stack<N>.npz unless --out is given")
    ap.add_argument("--stack-scale", type=float, default=2.0)
    ap.add_argument("--split-csv", type=Path, default=DATA_DIR / "split.csv",
                    help="keep the classes of this split (default: the existing one, if any)")
    ap.add_argument("--new-split", action="store_true", help="draw a fresh split instead")
    a = ap.parse_args(argv)
    rule = CropRule(size=a.size)
    out = a.out
    if a.stack and out == DATA_DIR / "faces48.npz":
        out = DATA_DIR / f"faces{a.size}_stack{a.stack}.npz"      # never the single-frame cache
    rep = build(a.faces, out, rule, a.cap, a.seed, n_classes=a.classes, dry_run=a.dry_run,
                stack_n=a.stack, stack_scale=a.stack_scale,
                split_csv=None if a.new_split else a.split_csv)
    print_report(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
