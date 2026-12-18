"""Ours only vs the pretrained lip-sync vs the pretrained frames passed through our autoencoder:
one line of one person, one labelled side-by-side clip and the numbers behind "is the encoder
helping?".

Panels (all the same display size, the autoencoder's crop framing, the line's own audio):
  1. ours only: the rung 1 clip (our 48 px autoencoder decoding, our audio-to-mouth model, real
     blinks and head motion from strip bursts; no pretrained model, no stage video)
  2. the pretrained lip-sync clip (LatentSync on real class video), cropped by the same rule
  3. per autoencoder: detail kept (faces/ae/project.py::project_keep_detail: the coarse face
     from our reconstruction, detail finer than the model's pixels from the pretrained frame)
  4. plain projection through the first autoencoder (everything through its bottleneck)

    ../.venv/bin/python -m talk.versus --person brady --line 001 \\
        --pretrained private/talk/lipsync/out/latentsync/brady/loop_brady_s1__gfpgan__g2/AIGEN_latentsync_line_001_brady_raw.mp4 \\
        --own private/talk/own/smoke_debate_v2/line_001_brady.npz \\
        --wav private/voices/pod/out/speak/smoke_debate/AIGEN_line_001_brady.wav \\
        --ae conv_k128,pca_k128
    # another model, any size: --ae conv_k128@private/faces/ae_out/runs96 (SPEC@RUNS_DIR)

The crop geometry follows the first model's training data: its cache's `face_box` (faces48.npz
for 48 px, stage<size>.npz otherwise, under private/faces/ae_data/), so a stage-trained model
sees the pretrained face framed as its training faces were.

Numbers (JSON in private/talk/versus/), per version:
  sync_r, sync_r_shift0.3/0.5   mouth cue (48 px, the rung 1 feature) vs the speech envelope
  speech_gating                 mouth movement in the loudest 30% of frames / the quietest 30%
  mouth_r, mouth_gain           mouth cue vs the pretrained clip's (does the motion survive?)
  mouth_motion_r_full           frame-to-frame mouth change at full crop size vs the pretrained
  p_person, nn_ratio            identity probe (PCA-128 codes of real strip frames; 48 px)
  manifold_rmse[<ae>]           RMS of x - R(x) at the model's size, grey levels (0-255);
                                `real_manifold_rmse` gives the same for the model's own held-out
                                test frames of the person, the yardstick
  change_in_mask_grey, change_p95_grey, share_gt10, tint_rgb_grey, change_without_tint_grey,
  change_outside_mask_grey      how much the version differs from the pretrained crop (full size)
  mouth_sharpness               Laplacian variance of the mouth region at full crop size
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import common as C

OUT = C.OUT / "video"
NUM = C.OUT / "versus"
AE_DATA = C.PRIV / "faces" / "ae_data"


def parse_ae(item: str) -> tuple[str, Path]:
    spec, _, runs = item.partition("@")
    return spec, (Path(runs) if runs else C.RUNS)


def cache_for(size: int) -> Path:
    return AE_DATA / ("faces48.npz" if size == 48 else f"stage{size}.npz")


def geometry(size: int) -> dict:
    """Crop side and lift (multiples of the face-box height) and the face box in the output
    (fractions), from the training cache of a model of this size."""
    from faces.ae.dataset import RULE
    box = list(RULE.face_box())
    p = cache_for(size)
    if p.exists():
        meta = json.loads(str(np.load(p)["meta"]))
        box = [float(v) for v in meta.get("face_box", box)]
    x0, y0, x1, y1 = box
    side = 1.0 / (y1 - y0)
    return {"side": side, "lift": ((y0 + y1) / 2 - 0.5) * side, "face_box": box, "from": p.name}


def crop_at(frame: np.ndarray, box, size: int, geo: dict) -> np.ndarray:
    from faces.ae import dataset as D
    x, y, w, h = (float(v) for v in box[:4])
    side = geo["side"] * h
    cx, cy = x + w / 2, y + h / 2 - geo["lift"] * h
    rule = D.CropRule(size=size, ring_px=0)
    return D.crop_image(np.ascontiguousarray(frame[..., ::-1]), cx - side / 2, cy - side / 2, side,
                        frame.shape[0], rule)


def area(x: np.ndarray, size: int) -> np.ndarray:
    import cv2
    if x.shape[1] == size:
        return x
    interp = cv2.INTER_AREA if x.shape[1] > size else cv2.INTER_LANCZOS4
    return np.stack([cv2.resize(f, (size, size), interpolation=interp) for f in x])


def pretrained_crops(path: Path, det, geo: dict, max_size: int = 256) -> tuple[np.ndarray, dict]:
    """The pretrained clip at 24 fps, cropped at its native resolution (at most max_size, a
    multiple of 16)."""
    from .lipsync import read_video, resample_frames, smooth_track
    frames, fps = read_video(path, max_side=10_000)
    frames = resample_frames(frames, fps, C.FPS)
    boxes = smooth_track([det.detect(f) for f in frames])
    native = float(np.median(boxes[:, 3]) * geo["side"])
    S = int(min(max_size, max(48, 16 * int(native // 16))))
    crops = np.stack([crop_at(f, b, S, geo) for f, b in zip(frames, boxes, strict=True)])
    return crops, {"fps_in": fps, "frames": len(crops), "crop_native_px": round(native, 1), "crop_px": S,
                   "face_h_px": round(float(np.median(boxes[:, 3])), 1), "geometry": geo}


def keep_detail(crops: np.ndarray, face: C.Face, person: str, mask: np.ndarray, chunk: int = 32
                ) -> tuple[np.ndarray, np.ndarray]:
    """faces.ae.project.project_keep_detail in chunks (memory); returns (kept, plain)."""
    from faces.ae.project import project_keep_detail
    kept, plain = [], []
    for a in range(0, len(crops), chunk):
        o, parts = project_keep_detail(crops[a:a + chunk], face, person, mask=mask, size=face.size,
                                       return_parts=True)
        kept.append(o)
        plain.append(parts["plain"])
    return np.concatenate(kept), np.concatenate(plain)


def manifold_rmse(frames: np.ndarray, face: C.Face, person: str) -> float:
    """RMS of x - R(x) at the model's size, in grey levels (0-255)."""
    x = area(frames, face.size)
    rec = face.decode(face.encode(x), person)
    return round(float(np.sqrt(np.mean((rec.astype(np.float32) - x.astype(np.float32)) ** 2))), 2)


def npz_rows(path: Path, key: str, idx: np.ndarray, block: int = 512) -> np.ndarray:
    """Rows `idx` of one array in an .npz, streamed (a 400 MB image array is never held whole)."""
    import zipfile

    from numpy.lib import format as F
    want = np.sort(np.asarray(idx))
    with zipfile.ZipFile(path) as zf, zf.open(f"{key}.npy") as fh:
        ver = F.read_magic(fh)
        shape, _fortran, dtype = (F.read_array_header_1_0 if ver == (1, 0) else F.read_array_header_2_0)(fh)
        per = int(np.prod(shape[1:]))
        out = np.empty((len(want), *shape[1:]), dtype)
        j = 0
        for start in range(0, shape[0], block):
            if j >= len(want):
                break
            m = min(block, shape[0] - start)
            buf = fh.read(m * per * dtype.itemsize)
            while j < len(want) and want[j] < start + m:
                out[j] = np.frombuffer(buf, dtype, count=per, offset=int(want[j] - start) * per * dtype.itemsize
                                       ).reshape(shape[1:])
                j += 1
    return out


def real_reference(faces: dict, person: str, n: int = 1500, seed: int = 0) -> dict:
    """manifold_rmse of each model's own held-out test frames of the person (its training cache)."""
    out = {}
    for k, f in faces.items():
        p = cache_for(f.size)
        if not p.exists():
            out[k] = None
            continue
        z = np.load(p)
        meta = json.loads(str(z["meta"]))
        who = meta.get("people", list(C.PEOPLE)).index(person)
        test = meta.get("splits", ["train", "val", "test"]).index("test")
        sel = np.flatnonzero((z["person"] == who) & (z["split"] == test))
        sel = np.sort(np.random.default_rng(seed).choice(sel, min(n, len(sel)), replace=False))
        imgs = npz_rows(p, "images", sel)
        out[k] = {"rmse": manifold_rmse(imgs, f, person), "frames": int(len(sel)), "cache": p.name}
    return out


def mouth_box(size: int, fb) -> tuple[slice, slice]:
    x0, y0, x1, y1 = fb
    ys = slice(int(round((y0 + 0.70 * (y1 - y0)) * size)), int(round(min(1.0, y0 + 0.92 * (y1 - y0)) * size)))
    xs = slice(int(round((x0 + 0.30 * (x1 - x0)) * size)), int(round((x0 + 0.70 * (x1 - x0)) * size)))
    return ys, xs


def mouth_sharpness(frames: np.ndarray, fb) -> float:
    import cv2
    ys, xs = mouth_box(frames.shape[1], fb)
    return round(float(np.median([cv2.Laplacian(cv2.cvtColor(np.ascontiguousarray(f[ys, xs]), cv2.COLOR_RGB2GRAY),
                                                cv2.CV_32F).var() for f in frames])), 1)


def mouth_motion(frames: np.ndarray, fb) -> np.ndarray:
    ys, xs = mouth_box(frames.shape[1], fb)
    g = frames[:, ys, xs].astype(np.float32).mean(-1)
    return np.abs(np.diff(g, axis=0)).mean((1, 2))


def change(before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> dict:
    m = mask > 0.5
    diff = after.astype(np.float32) - before.astype(np.float32)
    d = np.abs(diff).mean(-1)
    inside = d[:, m]
    tint = diff[:, m].mean(1)                                     # (N, 3) mean colour shift per frame
    rest = np.abs(diff[:, m] - tint[:, None]).mean(-1)            # what is left after removing it
    return {"change_in_mask_grey": round(float(inside.mean()), 2),
            "change_p95_grey": round(float(np.percentile(inside, 95)), 2),
            "share_gt10": round(float((inside > 10).mean()), 3),
            "tint_rgb_grey": [round(float(v), 2) for v in tint.mean(0)],
            "change_without_tint_grey": round(float(rest.mean()), 2),
            "change_outside_mask_grey": round(float(d[:, ~m].mean()), 2)}


def speech_gating(frames48: np.ndarray, x: np.ndarray, sr: int) -> float:
    """Mouth movement (|change of the mouth cue| per frame) in the loudest 30% of frames over the
    quietest 30%: > 1 the mouth moves with speech and rests in pauses."""
    from .lipsync import envelope
    from .replay import mouth_cue
    m = mouth_cue(frames48)
    e = envelope(x, sr, C.FPS, len(m))
    d = np.r_[0.0, np.abs(np.diff(m))]
    lo, hi = e <= np.quantile(e, 0.3), e >= np.quantile(e, 0.7)
    return round(float(d[hi].mean() / max(d[lo].mean(), 1e-9)), 2)


def scores(frames: np.ndarray, person: str, x, sr, probe, faces: dict, fb, mask=None,
           ref: np.ndarray | None = None, ref_mouth: np.ndarray | None = None) -> dict:
    from faces.ae.project import _corr

    from .lipsync import score_frames
    f48 = area(frames, 48)
    out = score_frames(f48, person, x, sr, probe, ref_mouth)
    out["speech_gating"] = speech_gating(f48, x, sr)
    out["manifold_rmse"] = {k: manifold_rmse(frames, f, person) for k, f in faces.items()}
    out["mouth_sharpness"] = mouth_sharpness(frames, fb)
    if ref is not None:
        n = min(len(ref), len(frames))
        out["mouth_motion_r_full"] = round(_corr(mouth_motion(ref[:n], fb), mouth_motion(frames[:n], fb)), 3)
        out.update(change(ref[:n], frames[:n], mask))
    return out


def panel(img: np.ndarray, title: str, sub: str, size: int) -> np.ndarray:
    from PIL import Image, ImageDraw
    sq = area(img[None], size)[0]
    head = Image.new("RGB", (size, 42), (30, 30, 30))
    d = ImageDraw.Draw(head)
    d.text((8, 4), title, font=C.font(14, True), fill=(240, 240, 240))
    d.text((8, 23), sub, font=C.font(12), fill=(200, 200, 200))
    return np.concatenate([np.asarray(head), sq], 0)


def run(person: str, line: str, pretrained: Path, own: Path, wav: Path, aes: list[str], out: Path | None = None,
        size: int = 320) -> tuple[Path, dict]:
    from faces.ae.project import face_mask
    from voices import audio as VA

    from .assemble import check_private
    from .lipsync import IdentityProbe, Yunet
    from .replay import mouth_cue
    C.threads(2)
    faces = {}
    for item in aes:
        spec, runs = parse_ae(item)
        f = C.Face(spec, runs=runs)
        faces[spec + (f"@{f.size}px" if f.size != 48 else "")] = f
    first = next(iter(faces))
    geo = geometry(faces[first].size)
    crops, info = pretrained_crops(Path(pretrained), Yunet(), geo)
    S, fb = crops.shape[1], geo["face_box"]
    mask = face_mask(S, box=fb)
    own48, _ = C.load_frames(own)
    x, sr = VA.read_wav(wav)
    probe = IdentityProbe()
    ref_mouth = mouth_cue(area(crops, 48))
    versions = {"pretrained": crops}
    for k, f in faces.items():
        kept, plain = keep_detail(crops, f, person, mask)
        versions[f"detail_kept:{k}"] = kept
        versions[f"plain:{k}"] = plain
    rep = {"person": person, "line": line, "pretrained": str(pretrained), "own": str(own), "wav": str(wav),
           "crop": info, "audio_s": round(len(x) / sr, 3), "versions": {}}
    rep["real_manifold_rmse"] = real_reference(faces, person)
    rep["versions"]["ours_only"] = scores(own48, person, x, sr, probe, faces, fb)
    rep["versions"]["ours_only"]["mouth_sharpness"] = mouth_sharpness(area(own48, S), fb)   # as displayed
    for k, v in versions.items():
        rep["versions"][k] = scores(v, person, x, sr, probe, faces, fb, mask,
                                    None if k == "pretrained" else crops, None if k == "pretrained" else ref_mouth)
    rep["pretrained_frame_to_frame_in_mask_grey"] = round(float(
        np.abs(np.diff(crops.astype(np.float32), axis=0)).mean(-1)[:, mask > 0.5].mean()), 2)

    cols = [(own48, "ours only", "48 px autoencoder + our audio-to-mouth"),
            (crops, "pretrained lip-sync", "LatentSync 1.6 on real class video")]
    for k in faces:
        cols.append((versions[f"detail_kept:{k}"], "pretrained + our AE, detail kept", f"{k}: coarse face from our model"))
    cols.append((versions[f"plain:{first}"], "pretrained through our AE, plain", f"{first}: all through the bottleneck"))
    n = int(np.ceil(rep["audio_s"] * C.FPS))
    tag = "_".join(k.replace("@", "-") for k in faces)
    out = Path(out or OUT / f"AIGEN_versus_{person}_line_{line}__{tag}.mp4")
    check_private(out)
    frames = (C.label_strip(np.concatenate([panel(c[min(i, len(c) - 1)], t, s, size) for c, t, s in cols], 1),
                            "AI-GENERATED  synthetic voice; lip motion from our model (left) or an external "
                            "pretrained model (LatentSync 1.6)", h=26) for i in range(n))
    C.write_video(out, frames, C.FPS, audio=wav, title=f"ours vs pretrained vs projected, {person}, line {line}")
    NUM.mkdir(parents=True, exist_ok=True)
    (NUM / f"{out.stem}.json").write_text(json.dumps(rep, indent=1))
    return out, rep


def table(rep: dict) -> str:
    nan = float("nan")
    rows = [f"real held-out frames' own rmse: " + ", ".join(
        f"{k}={v['rmse'] if v else None}" for k, v in rep["real_manifold_rmse"].items())]
    for k, v in rep["versions"].items():
        mr = " ".join(f"{a.split('@')[0]}={b}" for a, b in v["manifold_rmse"].items())
        rows.append(f"{k:28s} sync {v['sync_r']:+.3f} (shift0.3 {v['sync_r_shift0.3']:+.3f}) gate {v['speech_gating']:.2f}  "
                    f"mouth_r {v.get('mouth_r', nan):+.3f} full {v.get('mouth_motion_r_full', nan):+.3f}  "
                    f"P {v['p_person']:.3f} nn {v['nn_ratio']:.2f}  rmse[{mr}]  "
                    f"change {v.get('change_in_mask_grey', nan):.2f} p95 {v.get('change_p95_grey', nan):.1f} "
                    f">10: {v.get('share_gt10', nan):.3f} tint {v.get('tint_rgb_grey')} "
                    f"rest {v.get('change_without_tint_grey', nan):.2f}  sharp {v['mouth_sharpness']}")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--person", required=True, choices=C.PEOPLE)
    ap.add_argument("--line", required=True)
    ap.add_argument("--pretrained", type=Path, required=True)
    ap.add_argument("--own", type=Path, required=True, help="rung 1 clip (.npz from talk.generate)")
    ap.add_argument("--wav", type=Path, required=True)
    ap.add_argument("--ae", default="conv_k128,pca_k128", help="SPEC or SPEC@RUNS_DIR, comma list")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--size", type=int, default=320)
    a = ap.parse_args(argv)
    out, rep = run(a.person, a.line, a.pretrained, a.own, a.wav, [s for s in a.ae.split(",") if s], a.out, a.size)
    print(out)
    print(json.dumps({k: v for k, v in rep["crop"].items() if k != "geometry"}),
          "frame-to-frame in mask:", rep["pretrained_frame_to_frame_in_mask_grey"])
    print(table(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
