"""Detail-keeping projection: the coarse face from OUR autoencoder, fine detail from the frame.

A pretrained lip-sync model draws a sharp face; pushing it through our 48 px bottleneck keeps
the person's look but throws its detail away. This keeps both:

    out = frame + strength * mask * ( up(R(down(frame))) - up(down(frame)) )

`down` shrinks the frame to the model's size by area averaging, R is our autoencoder (encode,
then decode with the person's decoder), `up` is bicubic back to the frame's size. So everything
the model can represent, the coarse appearance, comes from our reconstruction, and only the
detail finer than the model's pixels, frame - up(down(frame)), is kept from the pretrained
frame. `mask` is a feathered ellipse on the face box of the crop rule (the background and the
hair edge stay as they were); strength 0 returns the frame, 1 replaces the coarse face fully.

    ../.venv/bin/python -m faces.ae.project --frames in.npz --ae pca_k128 --person brady --out out.npz
    ../.venv/bin/python -m faces.ae.project --frames in.npz --ae conv_k128 --person watson \\
        --strength 0.8 --out out.npz --runs private/faces/ae_out/runs

`--frames` is an .npz with `frames` (N, S, S, 3) uint8 RGB face crops in the crop rule's
geometry (faces/ae/dataset.py), S >= 48. The output .npz has `frames` (projected), `plain`
(our reconstruction alone, upsampled) and `measures` (JSON): how the mouth motion survives
(frame-to-frame change in the mouth region, correlation with the input), and how far the frames
sit from the model's own reconstruction at 48 px (before: the pretrained frame; after).
`measure()` also takes real frames of the person for a nearest-real-frame distance at full size.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .dataset import RULE

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "private" / "faces" / "ae_out" / "runs"
PEOPLE = ("brady", "watson")


def face_mask(size: int, box=None, feather: float = 0.08) -> np.ndarray:
    """1 inside an ellipse inscribed in the face box (fractions of the crop), 0 outside, with a
    soft edge `feather` (share of the crop side) wide."""
    x0, y0, x1, y1 = box or RULE.face_box()
    v, u = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    u, v = u / size, v / size
    a, b = (x1 - x0) / 2, (y1 - y0) / 2
    r = np.sqrt(((u - (x0 + x1) / 2) / a) ** 2 + ((v - (y0 + y1) / 2) / b) ** 2)
    edge = feather / max(min(a, b), 1e-6)
    return np.clip((1 + edge / 2 - r) / max(edge, 1e-6), 0, 1).astype(np.float32)


def reconstructor(model, person: int | str = 0, runs: Path = RUNS):
    """A function uint8 (N, s, s, 3) -> float (N, s, s, 3) in [0, 1] from any of: a callable
    (used as is), an object with encode / decode(z, person) (talk.common.Face), a model of
    faces.ae.models, or a run spec such as 'pca_k128' (loaded read-only from `runs`)."""
    who = PEOPLE.index(person) if isinstance(person, str) else int(person)
    if isinstance(model, str):
        import torch

        from .evaluate import load_run
        name, _, k = model.rpartition("_k")
        got = load_run(Path(runs) / ("pca" if name == "pca" else model), torch.device("cpu"))
        if got is None:
            raise SystemExit(f"no trained weights for {model} under {runs}")
        model = got[0].with_k(int(k)) if name == "pca" else got[0]
    if hasattr(model, "encode") and hasattr(model, "decode") and not hasattr(model, "parameters"):
        face = model                                                    # talk.common.Face

        def f(x):
            return face.decode(face.encode(x), who).astype(np.float32) / 255.0
        return f
    if hasattr(model, "parameters") or hasattr(model, "components"):
        import torch

        from .models import TwoDecoderAE, to_float
        net = model.eval()

        def f(x):
            out = []
            with torch.no_grad():
                for a in range(0, len(x), 256):
                    t = to_float(np.ascontiguousarray(x[a:a + 256]))
                    y = net(t, torch.full((len(t),), who)) if isinstance(net, TwoDecoderAE) else net(t)
                    out.append(y.reshape(len(t), 3, t.shape[2], t.shape[3]).clamp(0, 1)
                               .permute(0, 2, 3, 1).numpy())
            return np.concatenate(out).astype(np.float32)
        return f
    if callable(model):
        def f(x):
            y = np.asarray(model(x))
            return (y.astype(np.float32) / 255.0) if y.dtype == np.uint8 else y.astype(np.float32)
        return f
    raise TypeError(f"cannot use {type(model).__name__} as a reconstructor")


def _resize(x: np.ndarray, size: int, interp) -> np.ndarray:
    return np.stack([cv2.resize(f, (size, size), interpolation=interp) for f in x])


def project_keep_detail(frames: np.ndarray, model, person: int | str = 0, strength: float = 1.0,
                        mask: bool | np.ndarray = True, size: int = RULE.size,
                        return_parts: bool = False):
    """frames: uint8 (N, S, S, 3) or (S, S, 3) RGB crops in the crop rule's geometry, S >= size.
    Returns uint8 of the same shape (and, with return_parts, a dict with `plain`: our
    reconstruction alone at S, `coarse`: up(down(frame)), `detail`: frame - coarse)."""
    one = frames.ndim == 3
    x = (frames[None] if one else frames)
    if x.dtype != np.uint8:
        raise TypeError("frames must be uint8 RGB")
    n, s = len(x), x.shape[1]
    if s < size:
        raise ValueError(f"frames are {s} px; the model works at {size} px")
    f = x.astype(np.float32) / 255.0
    lo = _resize(f, size, cv2.INTER_AREA)
    rec = reconstructor(model, person)(np.clip(lo * 255 + 0.5, 0, 255).astype(np.uint8))
    up_rec = _resize(rec, s, cv2.INTER_CUBIC)
    coarse = _resize(lo, s, cv2.INTER_CUBIC)
    if isinstance(mask, np.ndarray):
        m = mask.astype(np.float32)
    else:
        m = face_mask(s) if mask else np.ones((s, s), np.float32)
    w = float(np.clip(strength, 0, 1)) * m[None, :, :, None]
    out = np.clip(f + w * (up_rec - coarse), 0, 1)
    out8 = (out * 255 + 0.5).astype(np.uint8)
    out8 = out8[0] if one else out8
    if not return_parts:
        return out8
    parts = {"plain": (np.clip(up_rec, 0, 1) * 255 + 0.5).astype(np.uint8), "coarse": coarse,
             "detail": f - coarse}
    return out8, parts


# --------------------------------------------------------------------------- measures


def mouth_box(size: int) -> tuple[slice, slice]:
    """The mouth region of the crop rule: lower centre of the face box (as evaluate.py)."""
    x0, y0, x1, y1 = RULE.face_box()
    ys = slice(int(round((y0 + 0.70 * (y1 - y0)) * size)), int(round((y0 + 0.92 * (y1 - y0)) * size)))
    xs = slice(int(round((x0 + 0.30 * (x1 - x0)) * size)), int(round((x0 + 0.70 * (x1 - x0)) * size)))
    return ys, xs


def mouth_motion(frames: np.ndarray) -> np.ndarray:
    """Frame-to-frame change in the mouth region: mean |grey_t - grey_{t-1}| (length N - 1)."""
    ys, xs = mouth_box(frames.shape[1])
    g = frames[:, ys, xs].astype(np.float32).mean(-1)
    return np.abs(np.diff(g, axis=0)).mean((1, 2))


def mouth_darkness(frames: np.ndarray) -> np.ndarray:
    """How much darker the mouth region is than the face box (an open mouth is darker)."""
    s = frames.shape[1]
    x0, y0, x1, y1 = RULE.face_box()
    g = frames.astype(np.float32).mean(-1)
    face = g[:, int(y0 * s):int(y1 * s), int(x0 * s):int(x1 * s)].mean((1, 2))
    ys, xs = mouth_box(s)
    return face - g[:, ys, xs].mean((1, 2))


def _corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def nn_ratio(frames: np.ndarray, real: np.ndarray, k_pca: int = 64) -> np.ndarray:
    """Distance of each frame to its nearest real frame (PCA space fitted on the real frames,
    all at the frames' size), over the real frames' own typical nearest-neighbour distance.
    About 1: as close to the person's frames as they are to each other; >> 1: off the manifold."""
    s = frames.shape[1]
    r = _resize(real.astype(np.float32) / 255.0, s, cv2.INTER_AREA).reshape(len(real), -1)
    x = frames.astype(np.float32).reshape(len(frames), -1) / 255.0
    mu = r.mean(0)
    u, sv, vt = np.linalg.svd(r - mu, full_matrices=False)            # n_real x D: cheap for n < D
    comp = vt[:min(k_pca, len(sv))]
    zr, zx = (r - mu) @ comp.T, (x - mu) @ comp.T
    d_real = np.sqrt(((zr[:, None] - zr[None]) ** 2).sum(-1))
    np.fill_diagonal(d_real, np.inf)
    scale = float(np.median(d_real.min(1)))
    d = np.sqrt(((zx[:, None] - zr[None]) ** 2).sum(-1)).min(1)
    return d / max(scale, 1e-9)


def measure(before: np.ndarray, after: np.ndarray, model=None, person: int | str = 0,
            real: np.ndarray | None = None) -> dict:
    """What the projection did to a clip (uint8 frames, same shape before and after):
    mouth motion and mouth darkness kept (correlation over time with the input), the mean
    absolute change inside and outside the face mask, and, with `model`, how far each version
    sits from the model's own reconstruction at its size (a distance to the model's face
    manifold), and, with `real` frames of the person, the nearest-real-frame ratio."""
    out = {"frames": int(len(before))}
    out["mouth_motion_r"] = _corr(mouth_motion(before), mouth_motion(after))
    out["mouth_darkness_r"] = _corr(mouth_darkness(before), mouth_darkness(after))
    m = face_mask(before.shape[1]) > 0.5
    d = np.abs(after.astype(np.float32) - before.astype(np.float32)).mean(-1)
    out["change_in_mask"] = float(d[:, m].mean() / 255)
    out["change_outside_mask"] = float(d[:, ~m].mean() / 255)
    if model is not None:
        rec = reconstructor(model, person)
        for tag, x in (("before", before), ("after", after)):
            lo = _resize(x.astype(np.float32) / 255.0, RULE.size, cv2.INTER_AREA)
            lo8 = np.clip(lo * 255 + 0.5, 0, 255).astype(np.uint8)
            out[f"manifold_rmse_{tag}"] = float(np.sqrt(np.mean((rec(lo8) - lo) ** 2)))
    if real is not None and len(real) >= 5:
        for tag, x in (("before", before), ("after", after)):
            out[f"nn_ratio_{tag}"] = float(np.median(nn_ratio(x, real)))
    return out


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frames", type=Path, required=True, help=".npz with `frames` (N, S, S, 3) uint8")
    ap.add_argument("--ae", required=True, help="a run spec, e.g. pca_k128, conv_k128, swap_k128")
    ap.add_argument("--person", choices=PEOPLE, required=True)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--no-mask", action="store_true", help="apply to the whole crop")
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--real", type=Path, help=".npz with `frames`: real frames of the person")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    frames = np.load(a.frames)["frames"]
    model = reconstructor(a.ae, a.person, a.runs)
    out, parts = project_keep_detail(frames, model, a.person, a.strength, not a.no_mask,
                                     return_parts=True)
    real = np.load(a.real)["frames"] if a.real else None
    meas = measure(frames, out, model, a.person, real)
    meas_plain = measure(frames, parts["plain"], model, a.person, real)
    rep = {"ae": a.ae, "person": a.person, "strength": a.strength, "mask": not a.no_mask,
           "keep_detail": meas, "plain_projection": meas_plain}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, frames=out, plain=parts["plain"], measures=np.array(json.dumps(rep)))
    print(json.dumps(rep, indent=1, default=lambda v: None if isinstance(v, float) and math.isnan(v) else v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
