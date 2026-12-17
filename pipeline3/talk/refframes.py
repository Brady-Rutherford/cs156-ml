"""Reference frames of the class interface, redacted in memory before anything is viewed or
saved, to check the `classroom` style's measurements, colours and type sizes.

    ../.venv/bin/python -m talk.refframes --classes 105080,105094,104897    # one frame per class

For each class: the first poll's open time + `--after` seconds, moved to the nearest time of
pipeline1's tile scan (so that frame's tile boxes are known). Then:
  1. one frame is read from the class recording with pipeline1's frame reader (one ffmpeg seek;
     the signed URL is never printed or stored);
  2. in memory, the whole strip band (pipeline1's strip_y / strip_h, full width) is filled with
     a flat colour except the leftmost tile (the professor's) and Brady's own tile, so a tile the
     scan missed cannot show a name or a picture; the sidebar's chat area is filled too; a frame
     whose main area is not the white poll page (someone on the main stage) is dropped unsaved;
  3. every face YuNet finds outside those two tiles (at 1x and 2x) is blurred beyond recognition;
  4. every line of text outside the two kept tiles (poll text, chat, labels, buttons) is measured
     (box, ink height, ink and background colour, ink share as a weight cue) and then replaced
     by a flat bar: the typography is kept as numbers, the words are not;
  5. a check that the strip band is flat outside the two kept tiles; only then is the frame
     written, to private/talk/ref/ (PNG), with the numbers as JSON.
A first version filled only the tiles the scan had found; on a frame where the scan had 5 of 10
tiles, classmates' names and avatars stayed visible. Those frames were deleted at once.
The unredacted frame exists only in memory and is dropped at once.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from . import common as C

REF = C.OUT / "ref"
TABLES = C.P3.parent / "pipeline1" / "data" / "tables"


def first_poll_time(cid: int, after_s: float) -> float | None:
    p = pd.read_parquet(TABLES / "polls.parquet")
    p = p[p["class_id"] == cid].sort_values("open_s")
    for r in p.itertuples():
        if pd.isna(r.open_s):
            continue
        t = max(float(r.open_s), 0.0) + after_s           # opening polls open before the recording
        if pd.isna(r.close_s) or t < r.close_s:
            return t
    return None


def tiles_at(cid: int, t: float) -> tuple[float, pd.DataFrame]:
    ht = pd.read_parquet(TABLES / "hand_tiles" / f"{cid}.parquet")
    ht = ht[ht["tile_idx"] >= 0]
    ts = np.unique(ht["pts_s"].to_numpy())
    t0 = float(ts[np.argmin(np.abs(ts - t))])
    return t0, ht[ht["pts_s"] == t0]


def text_lines(gray: np.ndarray, skip: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Boxes of text-like strokes merged into lines (morphological gradient, horizontal closing)."""
    import cv2
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    bw = (grad > 40).astype(np.uint8)
    bw[skip] = 0
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3)))
    n, _lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    out = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if 4 <= h <= 60 and w >= 5 and w * h < 0.1 * gray.size:
            out.append((int(x), int(y), int(w), int(h)))
    return out


def strip_band(cid: int) -> tuple[int, int]:
    c = pd.read_parquet(TABLES / "classes.parquet", columns=["class_id", "strip_y", "strip_h"])
    r = c[c["class_id"] == cid].iloc[0]
    return int(r["strip_y"]), int(r["strip_h"])


def redact(frame_bgr: np.ndarray, tiles: pd.DataFrame, yunet, band: tuple[int, int]) -> tuple[np.ndarray | None, dict]:
    """None when the frame is not safe to keep (the main area is not the white poll page)."""
    import cv2
    img = frame_bgr.copy()
    H, W = img.shape[:2]
    keep = np.zeros((H, W), bool)
    side_x = int(0.83 * W)
    t = tiles.reset_index(drop=True)
    prof_i = int(t["x0"].astype(float).idxmin()) if len(t) else -1
    me = set(np.flatnonzero(np.nan_to_num(t["ncc_me"].astype(float)) >= 1)) if "ncc_me" in t else set()
    info_tiles = []
    for i, r in t.iterrows():
        x0, x1, y0, y1 = (int(r[c]) for c in ("x0", "x1", "y0", "y1"))
        kept = i == prof_i or i in me
        info_tiles.append({"x0": x0, "x1": x1, "y0": y0, "y1": y1, "kept": bool(kept),
                           "role": "professor" if i == prof_i else ("brady" if i in me else "other"),
                           "bottom_rgb": [int(v) for v in img[min(H - 1, y1 - 2), (x0 + x1) // 2, ::-1]]})
        if kept:
            keep[y0:y1, x0:x1] = True
    # the whole strip band, whatever the tile table found, except the two kept tiles: from just
    # above the strip to the first row of the white page (the table's strip_h is not in these
    # frames' units, so the band is taken from the frame itself, never smaller than the table's)
    sy, sh = band
    rows = (img[:, 10:side_x - 40].min(2) > 235).mean(1)
    white_top = next((y for y in range(sy + 20, H // 2) if rows[y] > 0.9), H // 2)
    b0, b1 = max(0, min(sy, int(tiles["y0"].min()) if len(tiles) else sy) - 8), max(white_top + 2, sy + sh + 6)
    band_mask = np.zeros((H, W), bool)
    band_mask[b0:b1, :side_x] = True
    band_mask &= ~keep
    img[band_mask] = (90, 90, 90)
    # the main area must be the white poll page (no one on the main stage)
    main = img[b1 + 10:H - 10, 10:side_x - 40].astype(np.int16)
    white = float((main.min(2) > 235).mean())
    if white < 0.7:
        return None, {"skipped": f"main area only {white:.0%} white"}
    # the chat area of the sidebar
    img[int(0.285 * H):int(0.935 * H), side_x + 20:W] = np.median(
        img[int(0.285 * H):int(0.935 * H), side_x + 20:W].reshape(-1, 3), 0).astype(np.uint8)
    n_blur = 0
    for scale in (1.0, 2.0):
        small = img if scale == 1 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        yunet.setInputSize((small.shape[1], small.shape[0]))
        _, f = yunet.detect(small)
        for row in (f if f is not None else []):
            x, y, w, h = (float(v) / scale for v in row[:4])
            if keep[int(np.clip(y + h / 2, 0, H - 1)), int(np.clip(x + w / 2, 0, W - 1))]:
                continue
            a, b = int(max(0, x - 0.5 * w)), int(max(0, y - 0.5 * h))
            c, d = int(min(W, x + 1.5 * w)), int(min(H, y + 1.5 * h))
            if c > a and d > b:
                img[b:d, a:c] = cv2.GaussianBlur(img[b:d, a:c], (0, 0), max(8.0, w / 3))
                n_blur += 1
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    meas = []
    for (x, y, w, h) in text_lines(gray, keep):
        g = gray[y:y + h, x:x + w].astype(np.float32)
        around = np.concatenate([img[max(0, y - 2), x:x + w], img[min(H - 1, y + h + 1), x:x + w]]).astype(np.float32)
        bg = np.median(around, 0)
        bgl = float(bg @ np.array([0.114, 0.587, 0.299]))
        ink = np.abs(g - bgl) > 40
        reg = img[y:y + h, x:x + w].astype(np.float32)
        ink_c = np.median(reg[ink], 0) if ink.any() else bg
        rows = np.flatnonzero(ink.any(1))
        meas.append({"x": x, "y": y, "w": w, "h": h, "ink_h": int(rows[-1] - rows[0] + 1) if len(rows) else 0,
                     "ink_rgb": [int(v) for v in ink_c[::-1]], "bg_rgb": [int(v) for v in bg[::-1]],
                     "ink_share": round(float(ink.mean()), 3)})
        img[y:y + h, x:x + w] = (bg * 0.55 + ink_c * 0.45).astype(np.uint8)
    # the band filled again last (blur and bars may have touched it), then checked
    img[band_mask] = (90, 90, 90)
    if float(img[band_mask].astype(np.float32).std(0).max()) > 1.0:
        return None, {"skipped": "strip band not flat"}
    return img, {"size": [W, H], "strip_band": [b0, b1], "tiles": info_tiles, "faces_blurred": n_blur,
                 "white_share": round(white, 3), "text_lines": meas}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--classes", default="105080,105094,104897")
    ap.add_argument("--after", type=float, default=20.0, help="seconds after the first poll opens")
    a = ap.parse_args(argv)
    C.threads(2)
    import cv2

    from faces.extract_crops import _oncue
    hands, _c, _e = _oncue()
    yunet = cv2.FaceDetectorYN.create(str(C.PRIV / "models" / "face_detection_yunet_2023mar.onnx"), "",
                                      (320, 320), 0.5, 0.3, 500)
    REF.mkdir(parents=True, exist_ok=True)
    for cid in (int(c) for c in a.classes.split(",") if c):
        t = first_poll_time(cid, a.after)
        if t is None:
            print(f"{cid}: no poll", flush=True)
            continue
        ts, tiles = tiles_at(cid, t)
        src = hands._sources(cid, hands._forum_client())
        got = src["frame_reader"]([ts])
        if not got:
            print(f"{cid}: no frame at {ts:.1f}", flush=True)
            continue
        frame = np.ascontiguousarray(got[0][1])
        del got
        red, info = redact(frame, tiles, yunet, strip_band(cid))
        del frame
        if red is None:
            print(f"{cid}: not kept ({info['skipped']})", flush=True)
            continue
        name = f"ref_{cid}_{int(round(ts * 1000)):09d}"
        cv2.imwrite(str(REF / f"{name}.png"), red)
        (REF / f"{name}.json").write_text(json.dumps({"class_id": cid, "t_s": ts, **info}, indent=1))
        print(json.dumps({"file": f"{name}.png", "size": info["size"], "tiles": len(info["tiles"]),
                          "kept": sum(x["kept"] for x in info["tiles"]), "faces_blurred": info["faces_blurred"],
                          "text_lines": len(info["text_lines"])}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
