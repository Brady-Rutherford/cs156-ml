"""Camera-off and reaction tiles: find them and take them out of every face store.

When a camera is off, Forum shows the person's round profile picture on a black tile. The face
detector and the name-label check both accept it, so it reached the crops (found on 14 Dec 2026
when a lip-synced clip turned out to be built from the owner's profile picture). A reaction
covers the tile with a large round emoji on a flat tint. Neither is the person's face at that
moment.

    python -m faces.camera_off flag             # writes private/faces/camera_off.csv, deletes nothing
    python -m faces.camera_off purge            # what would go, per store
    python -m faces.camera_off purge --apply    # delete the files and their index rows

Rules (tiles are compared at 64x64 grey):
  black   share of pixels darker than 48 outside a centred circle, above the name label and away
          from the two top corners (reaction counters). Camera off: black >= 0.9.
  ncc     correlation with the person's own camera-off tile (the median of their black tiles),
          over the same area without the circle cut out. ncc >= 0.5 also catches the reaction
          tiles (a round emoji on a flat tint), which carry no usable face either.
  class   a class in which at least half of a person's tiles are flagged is dropped whole.
  window  every other store drops what lies within WINDOW_S seconds of a flagged tile
          (main-stage stills: of a camera-off tile only; a reaction does not cover the stage).
Prints counts only.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "private"
SIDE, DARK, BLACK_MIN, NCC_MIN, CLASS_SHARE, WINDOW_S = 64, 48, 0.9, 0.5, 0.5, 4.0

_yy, _xx = np.mgrid[0:SIDE, 0:SIDE]
_CORNERS = (_yy < 20) & ((_xx < 20) | (_xx > 44))
RING = (((_xx - 31.5) ** 2 + (_yy - 26) ** 2) > 24 ** 2) & (_yy < 44) & ~_CORNERS
AREA = (_yy < 45) & ~((_yy < 20) & (_xx < 20))


def grey64(img: np.ndarray) -> np.ndarray:
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32)


def black(g: np.ndarray) -> float:
    """Share of the surround that is black (g: 64x64 grey)."""
    return float((g[RING] < DARK).mean())


def corner_black(img: np.ndarray, share: float = 0.15) -> float:
    """For a face-centred crop (main stage): how black its four corners are."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = max(2, int(share * min(g.shape)))
    c = np.concatenate([g[:k, :k].ravel(), g[:k, -k:].ravel(), g[-k:, :k].ravel(), g[-k:, -k:].ravel()])
    return float((c < DARK).mean())


def _unit(v: np.ndarray) -> np.ndarray:
    v = v - v.mean(-1, keepdims=True)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)


def flag_tiles(tiles: np.ndarray) -> pd.DataFrame:
    """black, ncc and flagged for a stack of 64x64 grey tiles of ONE person."""
    blk = np.array([black(t) for t in tiles])
    off = blk >= BLACK_MIN
    ncc = np.full(len(tiles), np.nan)
    if off.sum() >= 5:
        tpl = _unit(np.median(tiles[off], 0)[AREA])
        ncc = _unit(tiles[:, AREA]) @ tpl
    return pd.DataFrame({"black": blk, "ncc": ncc, "flagged": off | (np.nan_to_num(ncc, nan=-1) >= NCC_MIN)})


def windows(flags: pd.DataFrame) -> tuple[set, dict]:
    """(whole classes as {(person, class_id)}, {(person, class_id): sorted flagged times})."""
    whole, times = set(), {}
    for (p, c), g in flags.groupby(["person", "class_id"]):
        if g["flagged"].mean() >= CLASS_SHARE:
            whole.add((p, int(c)))
        t = np.sort(g.loc[g["flagged"], "t_s"].to_numpy(float))
        if len(t):
            times[(p, int(c))] = t
    return whole, times


def hit(person, cid, t, whole: set, times: dict) -> np.ndarray:
    """Per row: inside a dropped class or within WINDOW_S of a flagged tile."""
    person, cid, t = np.asarray(person, object), np.asarray(cid, int), np.asarray(t, float)
    out = np.zeros(len(t), bool)
    for i, (p, c, x) in enumerate(zip(person, cid, t)):
        if (p, c) in whole:
            out[i] = True
        elif (p, c) in times:
            ts = times[(p, c)]
            k = np.searchsorted(ts, x)
            out[i] = any(abs(ts[j] - x) <= WINDOW_S for j in (k - 1, k) if 0 <= j < len(ts))
    return out


# --------------------------------------------------------------------------- the stores


def _strip_index(root: Path) -> pd.DataFrame:
    fs = sorted((root / "faces" / "index").glob("*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=["class_id", "t_s", "person", "file"]) for f in fs],
                     ignore_index=True)


def flag(root: Path = ROOT) -> pd.DataFrame:
    idx = _strip_index(root)
    parts = []
    for p, g in idx.groupby("person"):
        tiles = np.stack([grey64(cv2.imread(str(root / "faces" / f), cv2.IMREAD_GRAYSCALE)) for f in g["file"]])
        parts.append(pd.concat([g.reset_index(drop=True), flag_tiles(tiles)], axis=1))
    al = pd.concat(parts, ignore_index=True)
    whole, _ = windows(al)
    al["whole_class"] = [(p, int(c)) in whole for p, c in zip(al["person"], al["class_id"])]
    out = al[al["flagged"] | al["whole_class"]].copy()
    out["why"] = np.where(out["black"] >= BLACK_MIN, "camera off",
                          np.where(out["flagged"], "round picture or emoji on a flat tile", "class dropped"))
    keep = pd.read_csv(root / "faces" / "camera_off.csv") if (root / "faces" / "camera_off.csv").exists() else None
    if keep is not None:                                  # a rerun after a purge keeps the earlier record
        out = pd.concat([keep, out], ignore_index=True).drop_duplicates(["person", "class_id", "t_s"])
    out = out.sort_values(["person", "class_id", "t_s"])
    out.to_csv(root / "faces" / "camera_off.csv", index=False)
    for p, g in out.groupby("person"):
        print(f"{p}: {len(g)} tiles flagged in {g['class_id'].nunique()} classes; camera off "
              f"{int((g['why'] == 'camera off').sum())}; classes dropped whole: "
              f"{sorted(int(c) for c in g.loc[g['whole_class'], 'class_id'].unique())}")
    return out


def _rewrite(path: Path, df: pd.DataFrame, keep: np.ndarray, apply: bool) -> None:
    if apply and (~keep).any():
        if path.suffix == ".csv":
            df[keep].to_csv(path, index=False)
        else:
            df[keep].to_parquet(path, index=False)


def purge(root: Path = ROOT, apply: bool = False) -> dict:
    rec = pd.read_csv(root / "faces" / "camera_off.csv")
    rec["flagged"] = rec["why"] != "class dropped"
    whole = {(p, int(c)) for p, c in zip(rec.loc[rec["whole_class"], "person"], rec.loc[rec["whole_class"], "class_id"])}
    _, times = windows(rec)
    # the main stage is its own picture: a reaction on the strip tile does not cover it, so only
    # camera-off moments (and its own black corners) remove a main-stage still
    _, times_off = windows(rec.assign(flagged=rec["why"] == "camera off"))
    n = {}

    # 1. strip crops: exactly the flagged tiles
    gone = set(rec["file"])
    k = 0
    for f in sorted((root / "faces" / "index").glob("*.parquet")):
        d = pd.read_parquet(f)
        keep = ~d["file"].isin(gone).to_numpy()
        k += int((~keep).sum())
        if apply:
            for x in d.loc[~keep, "file"]:
                (root / "faces" / x).unlink(missing_ok=True)
        _rewrite(f, d, keep, apply)
    n["strip crops"] = k

    # 2. main-stage stills: by time, and by their own black corners
    k = 0
    for f in sorted((root / "faces_stage" / "index").glob("*.parquet")):
        d = pd.read_parquet(f)
        bad = hit(d["person"], d["class_id"], d["t_s"], whole, times_off)
        for i, x in enumerate(d["file"]):
            im = cv2.imread(str(root / "faces_stage" / x), cv2.IMREAD_GRAYSCALE)
            if im is not None and corner_black(im) >= BLACK_MIN:
                bad[i] = True
        k += int(bad.sum())
        if apply:
            for x in d.loc[bad, "file"]:
                (root / "faces_stage" / x).unlink(missing_ok=True)
        _rewrite(f, d, ~bad, apply)
    n["main-stage stills"] = k

    # 3. bursts: by time, and by their own first frame
    kb = kf = 0
    dense = root / "faces_dense"
    for f in sorted((dense / "index").glob("*.parquet")):
        d = pd.read_parquet(f)
        bad = hit(d["person"], d["class_id"], d["t_s"], whole, times)
        first = d[~bad].drop_duplicates(["person", "class_id", "t_s"])
        for _, r in first.iterrows():
            im = cv2.imread(str(dense / r["file"]), cv2.IMREAD_GRAYSCALE)
            if im is not None and black(grey64(im)) >= BLACK_MIN:
                bad |= ((d["person"] == r["person"]) & (d["t_s"] == r["t_s"])).to_numpy()
        dead = d[bad].drop_duplicates(["person", "class_id", "t_s"])
        kb += len(dead)
        kf += int(bad.sum())
        if apply:
            for x in dead["file"]:
                shutil.rmtree((dense / x).parent, ignore_errors=True)
        _rewrite(f, d, ~bad, apply)
        bf = dense / "bursts" / f.name
        if bf.exists() and len(dead):
            b = pd.read_parquet(bf)
            key = set(zip(dead["person"], dead["t_s"].round(3)))
            _rewrite(bf, b, np.array([(p, round(float(t), 3)) not in key for p, t in zip(b["person"], b["t_s"])]), apply)
    n["bursts"], n["burst frames"] = kb, kf

    # 4. stacked stills (both builds)
    for name in ("stills", "stills_dense"):
        ix = root / "faces" / "ae_out" / "stack" / name / "index.csv"
        if not ix.exists():
            continue
        d = pd.read_csv(ix)
        bad = hit(d["person"], d["class_id"], d["t_s"], whole, times)
        n[f"stacked {name}"] = int(bad.sum())
        if apply:
            for x in d.loc[bad, "file"]:
                (ix.parent / x).unlink(missing_ok=True)
        _rewrite(ix, d, ~bad, apply)

    # 5. lip-sync face sources and whatever was made from them: <kind>_<class>_<ms>
    k = 0
    for base in (root / "talk" / "lipsync" / "in", root / "talk" / "lipsync" / "out"):
        for d in sorted(base.glob("*/*/*")) + sorted(base.glob("*/*")):
            if not d.is_dir():
                continue
            parts = d.name.split("__")[0].split("_")
            person = next((p for p in ("brady", "watson") if p in d.parts), None)
            if len(parts) < 3 or not parts[1].isdigit() or not parts[2].isdigit() or person is None:
                continue
            tm = times_off if parts[0] == "stage" else times
            if hit([person], [int(parts[1])], [int(parts[2]) / 1000], whole, tm)[0]:
                k += 1
                if apply:
                    shutil.rmtree(d, ignore_errors=True)
    n["lip-sync sources and outputs"] = k

    print(("removed" if apply else "would remove") + ":", n)
    print("not touched here: the autoencoder cache (faces/ae_data) and anything trained on it; "
          "rebuild the cache and retrain after a purge.")
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("flag", "purge"))
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    if a.what == "flag":
        flag(a.root)
    else:
        purge(a.root, a.apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
