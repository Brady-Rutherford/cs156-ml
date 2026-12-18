"""Quality report of the extracted face crops (numbers only; no image is opened for display).

    .venv/bin/python pipeline3/faces/census.py              # every class with an index
    .venv/bin/python pipeline3/faces/census.py 123 456      # some classes

Reads `private/faces/index/<class_id>.parquet` (and the `.meta.json` run records) written by
`extract_crops.py`. Prints, per person and source (strip tile / main stage): counts per class,
crop and face sizes, the share with a detected face, the share speaking, sharpness, how many
crops reach 64 px, disk use, and the extraction speed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parents[1] / "pipeline3" / "private" / "faces"
Q = [0.1, 0.25, 0.5, 0.75, 0.9]


def load(out_dir: Path = OUT_DIR, class_ids: list[int] | None = None) -> tuple[pd.DataFrame, list[dict]]:
    idx_dir = out_dir / "index"
    files = sorted(idx_dir.glob("*.parquet")) if idx_dir.exists() else []
    if class_ids:
        files = [f for f in files if int(f.stem) in set(class_ids)]
    frames = [pd.read_parquet(f) for f in files]
    frames = [f for f in frames if len(f)]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    metas = []
    for f in files:
        m = f.with_name(f"{f.stem}.meta.json")
        if m.exists():
            metas.append({"class_id": int(f.stem), **json.loads(m.read_text())})
    return df, metas


def quantiles(s: pd.Series) -> str:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if not len(s):
        return "n/a"
    return " ".join(f"p{int(q * 100)}={s.quantile(q):.0f}" for q in Q)


def report(df: pd.DataFrame, metas: list[dict], out_dir: Path = OUT_DIR) -> str:
    lines = []
    w = lines.append
    w(f"classes with an index: {len(metas)}; crops: {len(df)}")
    if not len(df):
        return "\n".join(lines)
    g = df.groupby(["person", "source"])
    w("\n== crops per person and source")
    for (p, s), d in g:
        w(f"{p:7s} {s:6s} n={len(d):6d}  classes={d['class_id'].nunique():3d}  "
          f"per class median={d.groupby('class_id').size().median():.0f}")
    w("\n== per class (brady strip / brady stage / watson strip / watson stage)")
    counts = df.groupby(["class_id", "person", "source"]).size()
    for cid in sorted(df["class_id"].unique()):
        vals = [int(counts.get((cid, p, s), 0)) for p in ("brady", "watson")
                for s in ("strip", "stage")]
        w(f"{cid}: " + " / ".join(f"{v:5d}" for v in vals))
    for (p, s), d in g:
        w(f"\n== {p} {s} (n={len(d)})")
        w(f"crop width   {quantiles(d['w'])}")
        w(f"crop height  {quantiles(d['h'])}")
        has = d["face_w"].notna()
        w(f"face found   {has.mean():.1%}  (score >= 0.8: {(d['face_score'] >= 0.8).mean():.1%})")
        w(f"face width   {quantiles(d.loc[has, 'face_w'])}")
        w(f"face >= 32 px: {(d['face_w'] >= 32).mean():.1%}   >= 48 px: {(d['face_w'] >= 48).mean():.1%}"
          f"   >= 64 px: {(d['face_w'] >= 64).mean():.1%}")
        side = np.minimum(d["w"], d["h"])
        w(f"crop short side >= 64 px: {(side >= 64).mean():.1%}")
        w(f"speaking (voice) {d['speaking'].mean():.1%}   ring {d['ring'].mean():.1%}")
        w(f"sharpness crop {quantiles(d['sharp'])}")
        w(f"sharpness face {quantiles(d['sharp_face'])}")
        if s == "strip":
            w(f"label band from row (share of height): "
              f"{quantiles(100 * d['label_y0'] / d['h'])} %  measured {(d['label_src'] == 'measured').mean():.1%}")
            w(f"hand icon {d['hand_icon'].mean():.1%}   consistency {quantiles(100 * d['consistency'])} (x100)")
        else:
            w(f"strip match ncc {quantiles(100 * d['match_ncc'])} (x100)   margin "
              f"{quantiles(100 * d['match_margin'])} (x100)")
            w(f"sface sim {quantiles(100 * d['sface_sim'])} (x100)   other "
              f"{quantiles(100 * d['sface_other'])} (x100)")
    size = 0
    for rel in df["file"]:
        p = out_dir / rel
        if p.exists():
            size += p.stat().st_size
    w(f"\n== disk: {size / 1e6:.1f} MB for {len(df)} crops ({size / max(len(df), 1) / 1e3:.1f} kB each)")
    runs = [m.get("run", {}) | {"class_id": m["class_id"]} for m in metas if m.get("run")]
    if runs:
        r = pd.DataFrame(runs)
        r = r[r["video_s"] > 0]
        if len(r):
            w(f"== speed: {r['video_s'].sum() / 60:.0f} min of video in {r['wall_s'].sum() / 60:.1f} "
              f"worker-min; per class {quantiles(r['x_realtime'])} x real time (per worker)")
    for m in metas:
        wi, st = m.get("watson", {}), m.get("stage", {})
        w(f"class {m['class_id']}: watson tile {wi.get('reason')} (quiet rings {wi.get('n_quiet')}, "
          f"leftmost {wi.get('share_left')}, windows kept {wi.get('n_windows_kept')}/{wi.get('n_windows')}); "
          f"brady {m.get('brady', {}).get('reason')}; stage {st}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Numbers-only census of the face crops.")
    ap.add_argument("class_ids", nargs="*", type=int)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    a = ap.parse_args(argv)
    df, metas = load(a.out, a.class_ids or None)
    print(report(df, metas, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
