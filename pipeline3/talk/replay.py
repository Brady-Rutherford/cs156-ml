"""A.1 Replay: what motion does the autoencoder's code carry?

A real burst (every frame of 1.2 s) is encoded frame by frame and decoded again. If the code
holds the mouth and small head movements, the decoded clip moves like the real one; if it holds
only identity and pose, the clip stands still. With the two-decoder model the same codes are also
decoded by the other person's decoder: one person's motion on the other's face.

    ../.venv/bin/python -m talk.replay motion --ae conv_k64,dae_k128,pca_k64      # numbers
    ../.venv/bin/python -m talk.replay video --ae conv_k64 --n 2                    # clips
    ../.venv/bin/python -m talk.replay video --ae swap_k128 --allow-partial --n 2   # swap clips

Numbers (private/talk/replay/motion_<ae>.json), over the bursts, within each burst:
  mouth r       correlation over frames between the mouth cue of the real crops and of the
                decoded crops, after removing each burst's mean (faces/ae/evaluate.mouth_feature:
                how much darker the mouth box is than the face box)
  mouth gain    std of the decoded mouth cue / std of the real one (1 = all the motion; 0 = none)
  motion gain   mean squared frame-to-frame change, decoded / real (whole crop)
  psnr          reconstruction PSNR of the crops

Clips (private/talk/replay/): AIGEN_replay_<burst>_<ae>.mp4, panels real | decoded [| swap],
each pixel shown as a 4 x 4 block (no interpolation), looped three times, with the burst's own
audio when it has some, and a visible label. The decoded frames are also kept as .npz (a tile
source for the assembler).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import bursts as B
from . import common as C

OUT = C.OUT / "replay"


def mouth_cue(imgs: np.ndarray) -> np.ndarray:
    """faces/ae/evaluate.mouth_feature on uint8 (N, 48, 48, 3) crops."""
    from faces.ae.dataset import RULE
    from faces.ae.evaluate import mouth_feature
    from faces.ae.models import to_float
    if not len(imgs):
        return np.zeros(0)
    return np.concatenate([mouth_feature(to_float(np.ascontiguousarray(imgs[a:a + 512])), RULE.face_box())
                           for a in range(0, len(imgs), 512)]).astype(np.float64)    # chunks: memory


def within(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """x minus its mean within each group."""
    x = np.asarray(x, np.float64)
    out = x.copy()
    for g in np.unique(groups):
        m = groups == g
        out[m] = x[m] - x[m].mean(0)
    return out


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def motion_stats(real: np.ndarray, dec: np.ndarray, burst: np.ndarray) -> dict:
    mr = np.concatenate([mouth_cue(real[a:a + 512]) for a in range(0, len(real), 512)])
    md = np.concatenate([mouth_cue(dec[a:a + 512]) for a in range(0, len(dec), 512)])
    wr, wd = within(mr, burst), within(md, burst)
    vr, vd, mse = [], [], []
    for b in np.unique(burst):                       # per burst: small float arrays only
        m = np.flatnonzero(burst == b)
        rf, df = real[m].astype(np.float32) / 255, dec[m].astype(np.float32) / 255
        vr.append(((rf[1:] - rf[:-1]) ** 2).mean((1, 2, 3)))
        vd.append(((df[1:] - df[:-1]) ** 2).mean((1, 2, 3)))
        mse.append(((rf - df) ** 2).mean((1, 2, 3)))
    vr, vd, mse = np.concatenate(vr), np.concatenate(vd), np.concatenate(mse)
    return {"frames": int(len(real)), "bursts": int(len(np.unique(burst))),
            "mouth_r": round(corr(wr, wd), 3), "mouth_gain": round(float(wd.std() / max(wr.std(), 1e-9)), 3),
            "motion_gain": round(float(vd.mean() / max(vr.mean(), 1e-12)), 3),
            "psnr": round(float(np.mean(10 * np.log10(1 / np.maximum(mse, 1e-10)))), 2)}


def pick_bursts(bt: pd.DataFrame, n: int, person: str | None = None) -> list[int]:
    """Per person: speaking bursts with audio first (held-out classes first), then silent ones."""
    out = []
    for p in ([person] if person else C.PEOPLE):
        d = bt[(bt["person"] == p) & (bt["n_crops"] >= 20)].copy()
        d["rank"] = (~d["speaking"].fillna(False).astype(bool)) * 4 + (~d["has_audio"]) * 2 + (d["split"] != "test")
        out += d.sort_values(["rank", "t_s"]).index[:n].tolist()
    return out


def motion(specs: list[str], subset: str = "speaking", allow_partial: bool = False) -> dict:
    bt, arr = B.load_cache()
    sel = bt.index[bt["speaking"].fillna(False).astype(bool)] if subset == "speaking" else bt.index
    m = np.isin(arr["burst"], sel)
    real, burst, person = arr["images"][m], arr["burst"][m], bt.loc[arr["burst"][m], "person"].to_numpy()
    res = {}
    for spec in specs:
        face = C.Face(spec, allow_partial=allow_partial)
        z = B.codes(spec, face=face)[m]
        rows = {}
        for p in C.PEOPLE:
            pm = person == p
            if not pm.any():
                continue
            dec = face.decode(z[pm], p)
            rows[p] = motion_stats(real[pm], dec, burst[pm])
            if face.swap:
                other = C.PEOPLE[1 - C.PEOPLE.index(p)]
                sw = face.decode(z[pm], other)
                ms, mw = within(mouth_cue(real[pm]), burst[pm]), within(mouth_cue(sw), burst[pm])
                rows[p]["swap_mouth_r"] = round(corr(ms, mw), 3)
                rows[p]["swap_mouth_gain"] = round(float(mw.std() / max(ms.std(), 1e-9)), 3)
        res[spec] = {"subset": subset, "partial_weights": face.partial, **rows}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"motion_{spec}.json").write_text(json.dumps(res[spec], indent=1))
        print(spec, json.dumps(rows), flush=True)
    return res


def _panel(img: np.ndarray, title: str, scale: int) -> np.ndarray:
    from PIL import Image, ImageDraw
    big = C.upscale(img, img.shape[0] * scale, "nearest")
    head = Image.new("RGB", (big.shape[1], 18), (30, 30, 30))
    d = ImageDraw.Draw(head)
    d.text((4, 2), title, fill=(230, 230, 230), font=C.font(11))
    return np.concatenate([np.asarray(head), big], 0)


def burst_audio(row, t_first: float, n_frames: int, fps: float = C.FPS) -> tuple[np.ndarray, int] | None:
    if not bool(row.get("has_audio")) or not isinstance(row.get("wav"), str):
        return None
    from voices import audio as VA
    x, sr = VA.read_wav(row["wav"])
    t0 = float(row["t0"]) if pd.notna(row.get("t0")) else float(row["t_s"]) - len(x) / sr / 2
    a = int(round((t_first - t0) * sr))
    n = int(round(n_frames / fps * sr))
    if a < 0 or a + n > len(x):
        return None
    return x[a:a + n], sr


def video(specs: list[str], keys: list[str] | None = None, n: int = 2, loops: int = 3, scale: int = 4,
          allow_partial: bool = False) -> list[Path]:
    from voices import audio as VA
    bt, arr = B.load_cache()
    idx = [int(bt.index[bt["key"] == k][0]) for k in keys] if keys else pick_bursts(bt, n)
    written = []
    for spec in specs:
        face = C.Face(spec, allow_partial=allow_partial)
        for i in idx:
            row = bt.loc[i]
            m = arr["burst"] == i
            real, t = arr["images"][m], arr["t"][m]
            z = face.encode(real)
            dec = face.decode(z, row["person"])
            panels = [("real", real), (f"decoded {spec}", dec)]
            if face.swap:
                other = C.PEOPLE[1 - C.PEOPLE.index(row["person"])]
                panels.append((f"swap: {other} decoder", face.decode(z, other)))
            frames = []
            for j in range(len(real)):
                fr = np.concatenate([_panel(p[j], ttl, scale) for ttl, p in panels], 1)
                frames.append(C.label_strip(fr, "AI-GENERATED  autoencoder replay of a real burst"))
            name = f"AIGEN_replay_{row['key']}_{spec}"
            OUT.mkdir(parents=True, exist_ok=True)
            C.save_frames(OUT / f"{name}.npz", dec, kind="replay", ae=spec, burst=row["key"],
                          person=row["person"])
            wav = None
            au = burst_audio(row, float(t[0]), len(real))
            if au is not None:
                x, sr = au
                wav = OUT / f"{name}.tmp.wav"
                VA.write_wav(wav, np.tile(x, loops), sr, VA.ai_info("replay audio (real burst audio)"))
            try:
                p = C.write_video(OUT / f"{name}.mp4", (frames[j % len(frames)] for j in range(loops * len(frames))),
                                  audio=wav, title=f"autoencoder replay, {spec}",
                                  extra_meta={"ai_model": spec, "speaking": str(bool(row["speaking"]))})
            finally:
                if wav is not None:
                    wav.unlink(missing_ok=True)
            written.append(p)
            print(f"{p.name}: {len(real)} frames, speaking={row['speaking']}, split={row['split']}, "
                  f"audio={'yes' if wav else 'no'}", flush=True)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("motion")
    m.add_argument("--ae", default="conv_k64")
    m.add_argument("--subset", default="speaking", choices=["speaking", "all"])
    m.add_argument("--allow-partial", action="store_true")
    v = sub.add_parser("video")
    v.add_argument("--ae", default="conv_k64")
    v.add_argument("--keys", default="", help="burst keys <class>_<person>_<t_ms>, comma separated")
    v.add_argument("--n", type=int, default=2, help="bursts per person when no keys are given")
    v.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args(argv)
    C.threads(2)
    specs = [s for s in a.ae.split(",") if s]
    if a.cmd == "motion":
        motion(specs, a.subset, a.allow_partial)
    else:
        video(specs, [k for k in a.keys.split(",") if k] or None, a.n, allow_partial=a.allow_partial)
    return 0


if __name__ == "__main__":
    sys.exit(main())
