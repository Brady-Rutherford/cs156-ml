"""Multi-frame fusion of strip crops ("shift-and-add") and an honest test of it.

A strip tile shows a face only 20-30 px wide, but each person has thousands of tiles, and the
face moves little from one 2-second frame to the next. Fusion takes a target frame and the N
most similar frames of the same person in the same class (time neighbours first, then the
nearest in PCA-code space), upsamples each crop 2x or 3x, registers it to the target at
sub-pixel accuracy (ECC, affine), drops frames that do not register well, and combines the
rest with a trimmed mean:

    F(p) = trimmed mean over k in K of  U(I_k)(W_k p),   K = { k : rho_k >= rho_min }

where U is bicubic upsampling, W_k the registration warp and rho_k its ECC correlation. A
second pass re-registers the same frames to the first stack. Optionally a mild unsharp mask.

The test: some tiles have a main-stage view of the same person at (almost) the same moment,
4-5x larger. Each candidate (single frame upsampled, stacks of N, trained models) is scored
against that stage face after aligning the stage face to the strip geometry.

    OMP_NUM_THREADS=2 ../.venv/bin/python -m faces.ae.stack evaluate      # stage pairs
    OMP_NUM_THREADS=2 ../.venv/bin/python -m faces.ae.stack sharpness     # no stage face
    OMP_NUM_THREADS=2 ../.venv/bin/python -m faces.ae.stack stills --per-person 300

CPU only, two threads. Everything is written under `private/faces/ae_out/stack/`.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict, dataclass, replace  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import dataset as D  # noqa: E402

cv2.setNumThreads(2)

P3 = D.P3
FACES_DIR = D.FACES_DIR
STAGE_DIR = P3 / "private" / "faces_stage"
OUT_DIR = P3 / "private" / "faces" / "ae_out" / "stack"
RUNS = P3 / "private" / "faces" / "ae_out" / "runs"
NS = (1, 4, 16, 64)
R_EVAL = 96                                   # common size for scoring against stage faces


@dataclass(frozen=True)
class StackCfg:
    n: int = 16                    # frames in the stack (the target included)
    scale: float = 2.0             # upsampling of the target crop
    window_s: float = 30.0         # time neighbours within this come first (frames 2 s apart)
    motion: str = "affine"         # ECC model: "euclidean" or "affine"
    rho_min: float = 0.85          # ECC correlation needed to keep a frame
    max_shift: float = 0.12        # translation bound, share of the side
    max_scale: float = 0.15        # |scale - 1| bound (affine)
    max_shear: float = 0.10        # anisotropy bound (affine)
    max_rot_deg: float = 10.0
    trim: float = 0.2              # share trimmed at each end of every pixel's values
    iters: int = 2                 # 2: re-register to the first stack
    unsharp: float = 0.0           # unsharp-mask amount (0: off)
    unsharp_sigma: float = 1.0     # in native pixels (times the scale)
    max_candidates: int = 120
    window_only: bool = False      # True: time neighbours only, no PCA neighbours


CFG = StackCfg()
# The only setting that beat a single frame against the stage faces (14 Dec): the time
# neighbours within +-4 s, nothing else (about 3 frames). Used for stills and the cache flag.
BEST = StackCfg(n=4, window_s=4.0, window_only=True)


# --------------------------------------------------------------------------- core


def gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY) if img.ndim == 3 \
        else img.astype(np.float32)


def _warp_ok(W: np.ndarray, size: int, cfg: StackCfg) -> bool:
    if not np.all(np.isfinite(W)):
        return False
    A, t = W[:, :2].astype(float), W[:, 2].astype(float)
    if np.abs(t).max() > cfg.max_shift * size:
        return False
    sv = np.linalg.svd(A, compute_uv=False)
    if abs(math.sqrt(abs(np.linalg.det(A))) - 1) > cfg.max_scale:
        return False
    if sv[0] / max(sv[1], 1e-6) > 1 + cfg.max_shear:
        return False
    return abs(math.degrees(math.atan2(A[1, 0], A[0, 0]))) <= cfg.max_rot_deg


def register(img: np.ndarray, ref: np.ndarray, cfg: StackCfg = CFG,
             init: np.ndarray | None = None) -> tuple[np.ndarray, float, bool]:
    """ECC warp W with ref(p) ~ img(W p); its correlation; whether it is kept."""
    motion = cv2.MOTION_AFFINE if cfg.motion == "affine" else cv2.MOTION_EUCLIDEAN
    W = np.eye(2, 3, dtype=np.float32) if init is None else init.astype(np.float32).copy()
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    try:
        rho, W = cv2.findTransformECC(gray(ref), gray(img), W, motion, crit, None, 5)
    except cv2.error:
        return np.eye(2, 3, dtype=np.float32), 0.0, False
    ok = rho >= cfg.rho_min and _warp_ok(W, ref.shape[0], cfg)
    return W, float(rho), bool(ok)


def apply_warp(img: np.ndarray, W: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.warpAffine(img, W, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def robust_mean(frames: np.ndarray, trim: float) -> np.ndarray:
    """Per pixel: drop the lowest and highest `trim` share, average the rest."""
    n = len(frames)
    cut = int(math.floor(trim * n))
    if n < 3 or cut == 0:
        return frames.mean(0)
    s = np.sort(frames, axis=0)
    return s[cut:n - cut].mean(0)


def unsharp(img: np.ndarray, amount: float, sigma: float) -> np.ndarray:
    if amount <= 0:
        return img
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return np.clip(img + amount * (img - blur), 0, 1)


def fuse(frames: list[np.ndarray], cfg: StackCfg = CFG, ns: tuple[int, ...] = NS,
         keep: bool = False) -> tuple[dict[int, np.ndarray], dict]:
    """Stacks of the first N registered frames for every N in ns.

    frames[0] is the target (the geometry of the result); the rest are candidates in order of
    preference, all upsampled to the target's size and roughly placed (by face box). A
    candidate is kept when ECC registers it to the target with rho >= rho_min and a plausible
    warp; the first N kept frames make stack N. With iters = 2 each stack's frames are then
    registered again to that stack (the target too) and recombined. With keep, info holds
    the registered frames of the largest stack and their indices in `frames`."""
    n_max = max(ns)
    target = frames[0]
    kept = [0]
    warps = {0: np.eye(2, 3, dtype=np.float32)}
    rhos, rejected = {0: 1.0}, []
    for k in range(1, len(frames)):
        if len(kept) >= n_max:
            break
        W, rho, ok = register(frames[k], target, cfg)
        rhos[k] = rho
        if ok:
            kept.append(k)
            warps[k] = W
        else:
            rejected.append(k)
    out, used, reg, reg_idx = {}, {}, [], []
    for n in ns:
        sel = kept[:n]
        again = [apply_warp(frames[k], warps[k]) for k in sel]
        idx = list(sel)
        stack = robust_mean(np.stack(again), cfg.trim)
        if cfg.iters > 1 and len(sel) > 1:
            again, idx = [], []
            for k in sel:
                W, rho, ok = register(frames[k], stack, cfg, init=warps[k])
                if ok or k == 0:
                    again.append(apply_warp(frames[k], W if ok else warps[k]))
                    idx.append(k)
            stack = robust_mean(np.stack(again), cfg.trim)
        used[n] = len(again)
        if keep and n == max(ns):
            reg, reg_idx = again, idx
        out[n] = unsharp(np.clip(stack, 0, 1), cfg.unsharp, cfg.unsharp_sigma * cfg.scale)
    info = {"kept": kept, "rejected": rejected, "rho": rhos, "used": used,
            "tried": len(rhos) - 1}
    if keep:
        info["frames"], info["frame_idx"] = reg, reg_idx
    return out, info


# --------------------------------------------------------------------------- real frames


def render(tile: np.ndarray, x0: float, y0: float, side: float, label_top: float, out_px: int,
           ring_px: int = D.RULE.ring_px) -> np.ndarray:
    """The crop square (tile pixels, float coordinates) as RGB float32 out_px x out_px. Only
    the clean region (inside the ring margin, above the label) is read; beyond it the
    nearest clean pixel is repeated, as in the cache. Bicubic when upsampling, area when
    shrinking."""
    h, w = tile.shape[:2]
    r = ring_px
    yb = int(min(h, max(r + 1, int(label_top))))
    clean = np.ascontiguousarray(tile[r:yb, r:max(r + 1, w - r)])
    work = out_px if side <= out_px else int(math.ceil(side))
    s = side / work
    M = np.array([[s, 0, x0 - r + 0.5 * s - 0.5], [0, s, y0 - r + 0.5 * s - 0.5]], np.float32)
    img = cv2.warpAffine(clean, M, (work, work), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    if work != out_px:
        img = cv2.resize(img, (out_px, out_px), interpolation=cv2.INTER_AREA)
    return np.clip(img[..., ::-1].astype(np.float32) / 255.0, 0, 1)


def load_pca_codes(runs: Path = RUNS, k: int = 32, cache: Path | None = OUT_DIR / "pca_codes.npz"):
    """(mean, components[:, :k]) of the fitted PCA as numpy, or None. The checkpoint is only
    read; a small numpy copy is kept under stack/ so later runs need not load torch."""
    p = runs / "pca" / "pca.pt"
    if cache is not None and cache.exists() and (not p.exists() or cache.stat().st_mtime >= p.stat().st_mtime):
        z = np.load(cache)
        if z["components"].shape[1] >= k:
            return z["mean"], z["components"][:, :k]
    if not p.exists():
        return None
    import torch

    torch.set_num_threads(2)
    st = torch.load(p, map_location="cpu", weights_only=False)["model"]
    mean, comp = st["mean"].numpy(), st["components"][:, :k].numpy()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, mean=mean, components=comp)
    return mean, comp


class Pool:
    """The strip frames of one person in one class that pass the cache's filters (except the
    blur cut, which only limits who may join a stack), decoded once."""

    def __init__(self, rows: pd.DataFrame, faces_dir: Path = FACES_DIR, pca=None):
        self.rows = rows.sort_values("t_s", kind="stable").reset_index(drop=True)
        self.t = self.rows["t_s"].to_numpy(float)
        self.sharp_ok = self.rows["sharp_ok"].to_numpy(bool)
        self.tiles = [cv2.imread(str(faces_dir / f), cv2.IMREAD_COLOR) for f in self.rows["file"]]
        codes = []
        for a in range(0, len(self.rows), 256):                 # in chunks: little memory
            small = np.stack([self.crop(i, D.RULE.size)
                              for i in range(a, min(a + 256, len(self.rows)))])
            if pca is not None:                                 # PCA order is (C, H, W)
                codes.append((small.transpose(0, 3, 1, 2).reshape(len(small), -1) - pca[0]) @ pca[1])
            else:                                               # 12 x 12 grey, standardised
                g = small.mean(-1).reshape(len(small), 12, 4, 12, 4).mean((2, 4)).reshape(len(small), -1)
                codes.append((g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-6))
        self.codes = np.concatenate(codes) if codes else np.zeros((0, 32 if pca is not None else 144))

    def __len__(self) -> int:
        return len(self.rows)

    def crop(self, i: int, out_px: int) -> np.ndarray:
        r = self.rows.iloc[i]
        return render(self.tiles[i], r["x0"], r["y0"], r["side"], r["label_top"], out_px)

    def order(self, i: int, cfg: StackCfg = CFG) -> np.ndarray:
        """Candidates for target i: sharp-enough frames, time neighbours (within window_s)
        first, each group by distance of PCA codes; the target itself excluded."""
        cand = np.flatnonzero(self.sharp_ok & (np.arange(len(self)) != i))
        d = np.linalg.norm(self.codes[cand] - self.codes[i], axis=1)
        near = np.abs(self.t[cand] - self.t[i]) <= cfg.window_s
        if cfg.window_only:
            cand, d, near = cand[near], d[near], near[near]
        order = np.lexsort((d, ~near))
        return cand[order][:cfg.max_candidates]

    def stack(self, i: int, cfg: StackCfg = CFG, ns: tuple[int, ...] = NS,
              out_px: int | None = None) -> tuple[dict[int, np.ndarray], dict]:
        side = float(self.rows["side"].iloc[i])
        o = out_px or int(round(cfg.scale * side))
        cfg = replace(cfg, scale=o / side)
        frames = [self.crop(i, o)] + [self.crop(j, o) for j in self.order(i, cfg)]
        return fuse(frames, cfg, ns)


def strip_rows(class_ids: list[int] | None = None, faces_dir: Path = FACES_DIR,
               rule: D.CropRule = D.RULE) -> pd.DataFrame:
    """Index rows with crop boxes and the cache filters: `pool_ok` (all filters but blur),
    `sharp_ok` (and not among the blurriest 10%)."""
    df = D.load_index(faces_dir, class_ids)
    df["label_top"] = D.label_top(df, rule)
    df = df.join(D.listed_flags(df, faces_dir))            # camera-off / reaction record
    boxes = D.crop_boxes(df, rule)
    reasons = D.filter_reasons(df, boxes, rule)
    df = df.join(boxes[["x0", "y0", "side", "fill"]])
    other = [c for c in reasons.columns if c not in ("keep", "blurry")]
    df["pool_ok"] = ~reasons[other].any(axis=1)
    df["sharp_ok"] = df["pool_ok"] & ~reasons["blurry"]
    # an evaluation target may have its chin in the label band or need more fill: the filled
    # pixels are left out of the score instead (stack members stay strictly filtered)
    geo = ["chin_in_label", "needs_fill"]
    df["target_ok"] = ~reasons[[c for c in other if c not in geo]].any(axis=1) & (df["fill"] <= 0.3)
    return df


def pools_for(df: pd.DataFrame, faces_dir: Path = FACES_DIR, pca=None, col: str = "pool_ok"):
    """Yield ((class_id, person), Pool) one at a time (memory: one class decoded)."""
    for key, g in df[df[col]].groupby(["class_id", "person"]):
        yield key, Pool(g, faces_dir, pca)


def clean_mask(trow, out_px: int, ring_px: int = D.RULE.ring_px) -> np.ndarray:
    """Pixels of the target's crop square that come from the clean tile region (not filled)."""
    s = trow["side"] / out_px
    u = trow["x0"] + (np.arange(out_px) + 0.5) * s
    v = trow["y0"] + (np.arange(out_px) + 0.5) * s
    okx = (u >= ring_px) & (u < trow["w"] - ring_px)
    oky = (v >= ring_px) & (v < trow["label_top"])
    return oky[:, None] & okx[None, :]


# --------------------------------------------------------------------------- scoring


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """SSIM map (Gaussian sd 1.5, K1 0.01, K2 0.03, range 1), averaged over channels."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    out = []
    for ch in range(a.shape[2]):
        x, y = a[..., ch].astype(np.float64), b[..., ch].astype(np.float64)

        def f(t):
            return cv2.GaussianBlur(t, (11, 11), 1.5)

        mx, my = f(x), f(y)
        sxx, syy, sxy = f(x * x) - mx * mx, f(y * y) - my * my, f(x * y) - mx * my
        out.append(((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2)))
    return np.mean(out, axis=0)


def match_gain(c: np.ndarray, ref: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Per channel least-squares gain and offset of c onto ref over the mask m (the two views
    are rendered by different video pipelines)."""
    out = c.copy()
    for ch in range(3):
        x, y = c[..., ch][m], ref[..., ch][m]
        A = np.c_[x, np.ones_like(x)]
        g, o = np.linalg.lstsq(A, y, rcond=None)[0]
        out[..., ch] = c[..., ch] * g + o
    return np.clip(out, 0, 1)


def score(c: np.ndarray, ref: np.ndarray, valid: np.ndarray) -> dict:
    m = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    raw = float(np.mean((c[m] - ref[m]) ** 2))
    cm = match_gain(c, ref, m)
    mse = float(np.mean((cm[m] - ref[m]) ** 2))
    s = ssim_map(cm, ref)
    inner = cv2.erode(m.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
    return {"psnr_raw": 10 * math.log10(1 / max(raw, 1e-10)),
            "psnr": 10 * math.log10(1 / max(mse, 1e-10)),
            "ssim": float(s[inner].mean()) if inner.any() else float("nan")}


def noise_sigma(img: np.ndarray) -> float:
    """Immerkaer's fast noise estimate on the grey image (0-1 scale)."""
    g = gray(img).astype(np.float64)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    r = cv2.filter2D(g, -1, k)[1:-1, 1:-1]
    h, w = g.shape
    return float(math.sqrt(math.pi / 2) * np.abs(r).sum() / (6 * (w - 2) * (h - 2)))


def detail(img: np.ndarray, size: int) -> dict:
    """No-reference measures at a common size: Laplacian variance (focus; noise raises it
    too), Immerkaer noise, and mid-band energy (difference of Gaussians, sd 1 and 3 px),
    which grows with real detail and is little moved by pixel noise."""
    x = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA if img.shape[0] > size
                   else cv2.INTER_CUBIC)
    g = gray(x).astype(np.float64)
    dog = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 3.0)
    return {"lap_var": float(cv2.Laplacian(g, cv2.CV_64F).var()), "noise": noise_sigma(x),
            "midband": float(dog.var())}


# --------------------------------------------------------------------------- stage pairs


def stage_index(stage_dir: Path = STAGE_DIR) -> pd.DataFrame:
    fs = sorted((stage_dir / "index").glob("*.parquet"))
    st = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    st["class_id"] = st["class_id"].astype(int)
    for c in ("person", "file"):
        st[c] = st[c].astype(object)
    return st


def render_stage(stage: np.ndarray, srow, trow, out_px: int) -> tuple[np.ndarray, np.ndarray]:
    """The stage face mapped onto the strip target's crop square, via the two face boxes
    (scale = ratio of box sizes, centres matched). Returns RGB float and a validity mask."""
    a = 0.5 * (srow["face_w"] / trow["face_w"] + srow["face_h"] / trow["face_h"])
    cx, cy = trow["face_x"] + trow["face_w"] / 2, trow["face_y"] + trow["face_h"] / 2
    Cx, Cy = srow["face_x"] + srow["face_w"] / 2, srow["face_y"] + srow["face_h"] / 2
    X0, Y0, S = Cx + a * (trow["x0"] - cx), Cy + a * (trow["y0"] - cy), a * trow["side"]
    work = max(out_px, int(math.ceil(S)))
    s = S / work
    M = np.array([[s, 0, X0 + 0.5 * s - 0.5], [0, s, Y0 + 0.5 * s - 0.5]], np.float32)
    img = cv2.warpAffine(stage, M, (work, work), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT)
    ones = np.full(stage.shape[:2], 255, np.uint8)
    val = cv2.warpAffine(ones, M, (work, work), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT)
    img = cv2.resize(img, (out_px, out_px), interpolation=cv2.INTER_AREA)
    val = cv2.resize(val, (out_px, out_px), interpolation=cv2.INTER_NEAREST) > 128
    return np.clip(img[..., ::-1].astype(np.float32) / 255.0, 0, 1), val


def align_reference(cand: np.ndarray, ref: np.ndarray, valid: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Refine the stage-to-strip map: affine ECC between the (blurred) single frame and the
    stage reference. Returns the reference and mask in the candidate's geometry, the ECC
    correlation and the warp. The same warp serves every candidate of the pair."""
    W = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    a = cv2.GaussianBlur(gray(cand), (0, 0), 1.5)
    b = cv2.GaussianBlur(gray(ref), (0, 0), 1.5)
    try:
        rho, W = cv2.findTransformECC(a, b, W, cv2.MOTION_AFFINE, crit,
                                      valid.astype(np.uint8), 5)
    except cv2.error:
        return ref, valid, float("nan"), W
    n = ref.shape[0]
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    r2 = cv2.warpAffine(ref, W, (n, n), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    v2 = cv2.warpAffine(valid.astype(np.uint8), W, (n, n), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_CONSTANT) > 0
    return r2, v2, float(rho), W


def aligned_score(cand: np.ndarray, ref: np.ndarray, valid: np.ndarray, clean: np.ndarray) -> dict:
    """Align the stage reference to this candidate (its own affine ECC, from the face-box
    map), then score on the pixels that are valid in both and not filled."""
    r2, v2, rho, _ = align_reference(cand, ref, valid)
    if not np.isfinite(rho):
        r2, v2, rho = ref, valid, float("nan")
    out = score(cand, r2, v2 & clean)
    out["arho"] = rho
    return out


def best_model(runs: Path = RUNS) -> tuple[str, float] | None:
    """The finished non-PCA run with the lowest validation MSE (read-only)."""
    best = None
    for d in sorted(runs.iterdir()) if runs.exists() else []:
        if d.name == "pca" or not (d / "done.json").exists() or not (d / "best.pt").exists():
            continue
        rows = [json.loads(s) for s in (d / "log.jsonl").read_text().splitlines() if s.strip()]
        v = min((r.get("val_mse", math.inf) for r in rows), default=math.inf)
        if best is None or v < best[1]:
            best = (d.name, v)
    return best


class Recon:
    """Reconstructions of 48 x 48 crops by trained models (CPU, read-only checkpoints)."""

    def __init__(self, runs: Path = RUNS):
        import torch

        from . import models as M
        torch.set_num_threads(2)
        self.torch, self.models = torch, {}
        p = runs / "pca" / "pca.pt"
        if p.exists():
            st = torch.load(p, map_location="cpu", weights_only=False)
            m = M.PCA(3 * st["size"] ** 2, st["k_max"])
            m.load_state_dict(st["model"])
            self.models["pca_k128"] = m.with_k(min(128, st["k_max"])).eval()
        b = best_model(runs)
        if b is not None:
            st = torch.load(runs / b[0] / "best.pt", map_location="cpu", weights_only=False)
            c = st["cfg"]
            m = M.build(c["model"], c["k"], st["size"], tuple(c["ch"]), None, tuple(c["hidden"]),
                        c.get("in_norm", True))
            m.load_state_dict(st["model"])
            self.models[b[0]] = m.eval()
        self.swap = None

    def __call__(self, x48: np.ndarray, who: int) -> dict[str, np.ndarray]:
        t = self.torch.from_numpy(np.ascontiguousarray(x48.transpose(2, 0, 1)))[None].float()
        out = {}
        with self.torch.no_grad():
            for name, m in self.models.items():
                y = m(t, self.torch.tensor([who])) if name.startswith("swap") else m(t)
                out[name] = y[0].clamp(0, 1).numpy().transpose(1, 2, 0)
        return out


VARIANTS = (("s2", 2.0, 0.85), ("s3", 3.0, 0.85), ("s2loose", 2.0, 0.75))
TEMPORAL = (("t4", 2.0, 0.85),)     # with window_s = 4 and window_only: the +-2 neighbours


def evaluate(out: Path = OUT_DIR, max_dt: float = 1.0, variants=VARIANTS, unsharps=(0.0, 0.6),
             cfg: StackCfg = CFG, limit: int = 0, runs: Path = RUNS) -> pd.DataFrame:
    """Every stage face with a strip frame of the same person within max_dt seconds that
    passes the cache filters: single frame, stacks (N, scale, unsharp), trained models, all
    scored against the aligned stage face at 96 x 96."""
    out.mkdir(parents=True, exist_ok=True)
    st = stage_index()
    if limit:                                            # a spread-out subset per person
        st = pd.concat([g.iloc[:: max(1, len(g) // limit)] for _, g in st.groupby("person")])
    df = strip_rows(sorted(st["class_id"].unique()))
    pca = load_pca_codes(runs)
    rec = Recon(runs)
    rows, pics = [], []
    t0 = time.time()
    for (cid, person), pool in pools_for(df, FACES_DIR, pca, col="target_ok"):
        s_rows = st[(st["class_id"] == cid) & (st["person"] == person)]
        for _, srow in s_rows.iterrows():
            dt = np.abs(pool.t - srow["t_s"])
            i = int(np.argmin(dt)) if len(pool) else -1
            base = {"class_id": cid, "person": person, "t_stage": srow["t_s"],
                    "stage_face_w": srow["face_w"]}
            if i < 0 or dt[i] > max_dt:
                rows.append({**base, "status": "no strip frame"})
                continue
            trow = pool.rows.iloc[i]
            stage = cv2.imread(str(STAGE_DIR / srow["file"]), cv2.IMREAD_COLOR)
            ref, valid = render_stage(stage, srow, trow, R_EVAL)
            single = pool.crop(i, R_EVAL)
            ref_a, val_a, rho, W = align_reference(single, ref, valid)
            clean = clean_mask(trow, R_EVAL)
            val_a = val_a & clean
            base.update(dt=float(dt[i]), t_strip=float(trow["t_s"]), strip_face_w=float(trow["face_w"]),
                        native_side=float(trow["side"]), align_rho=rho,
                        align_scale=float(math.sqrt(abs(np.linalg.det(W[:, :2])))),
                        align_shift_px=float(np.abs(W[:, 2]).max()),
                        valid_share=float(val_a.mean()))
            if not np.isfinite(rho) or rho < 0.6 or val_a.mean() < 0.75:
                rows.append({**base, "status": "alignment failed"})
                continue
            row = {**base, "status": "ok"}
            row.update({f"single_{k}": v for k, v in aligned_score(single, ref, valid, clean).items()})
            keep_pics = {"single": single, "stage": ref_a}
            for vname, sc, rmin in variants:
                stacks, info = pool.stack(i, replace(cfg, scale=sc, rho_min=rmin, unsharp=0.0), NS)
                row[f"{vname}_tried"] = info["tried"]
                row[f"{vname}_rejected"] = len(info["rejected"])
                kept = info["kept"][1:]
                row[f"{vname}_dt_median"] = float(np.median(np.abs(pool.t[pool.order(i, cfg)[[k - 1 for k in kept]]] - pool.t[i]))) if kept else float("nan")
                for n, img in stacks.items():
                    for us in unsharps:                 # post-processing of the same stack
                        sharp = unsharp(img, us, cfg.unsharp_sigma * img.shape[0] / trow["side"])
                        im = cv2.resize(sharp, (R_EVAL, R_EVAL), interpolation=cv2.INTER_AREA
                                        if sharp.shape[0] > R_EVAL else cv2.INTER_CUBIC)
                        tag = f"{vname}_u{us:g}_n{n}"
                        row.update({f"{tag}_{k}": v for k, v in aligned_score(im, ref, valid, clean).items()})
                        row[f"{tag}_used"] = info["used"][n]
                        if vname == variants[0][0] and us == 0:
                            keep_pics[f"n{n}"] = im
            x48 = pool.crop(i, D.RULE.size)
            for name, y in rec(x48, 0 if person == "brady" else 1).items():
                im = cv2.resize(y, (R_EVAL, R_EVAL), interpolation=cv2.INTER_CUBIC)
                row.update({f"model_{name}_{k}": v for k, v in aligned_score(im, ref, valid, clean).items()})
            rows.append(row)
            pics.append((person, cid, keep_pics))
        print(f"class {cid} {person}: {len(s_rows)} stage faces, pool {len(pool)} "
              f"({time.time() - t0:.0f} s)", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "pairs.csv", index=False)
    _save_examples(pics, out)
    return res


def _save_examples(pics, out: Path, per_person: int = 4) -> None:
    """A few pairs per person (spread over classes) kept as arrays for the figure."""
    sel = []
    for p in ("brady", "watson"):
        mine = [x for x in pics if x[0] == p]
        if not mine:
            continue
        idx = np.linspace(0, len(mine) - 1, min(per_person, len(mine))).astype(int)
        sel += [mine[j] for j in idx]
    if sel:
        keys = ["single", "n4", "n16", "n64", "stage"]
        arr = np.stack([np.stack([s[2][k] for k in keys]) for s in sel]).astype(np.float16)
        np.savez_compressed(out / "examples.npz", images=arr,
                            person=np.array([s[0] for s in sel]), columns=np.array(keys))


# --------------------------------------------------------------------------- summaries


def bootstrap_classes(d: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 0
                      ) -> tuple[float, float, float, int]:
    """Mean over pairs and a 95% interval from resampling whole classes."""
    d = d[np.isfinite(d[col])]
    if not len(d):
        return float("nan"), float("nan"), float("nan"), 0
    groups = [g[col].to_numpy() for _, g in d.groupby("class_id")]
    mean = float(d[col].mean())
    if len(groups) < 2:
        return mean, float("nan"), float("nan"), len(groups)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        stats.append(np.concatenate([groups[j] for j in pick]).mean())
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return mean, float(lo), float(hi), len(groups)


def bootstrap_pairs(d: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 0):
    v = d[col].to_numpy()
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    stats = [rng.choice(v, len(v)).mean() for _ in range(n_boot)] if len(v) else [np.nan]
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return float(v.mean()) if len(v) else float("nan"), float(lo), float(hi)


def summarize(res: pd.DataFrame, out: Path = OUT_DIR, variants=VARIANTS, unsharps=(0.0, 0.6)) -> dict:
    ok = res[res["status"] == "ok"].copy()
    summ: dict = {"pairs": res.groupby(["person", "status"]).size().unstack(fill_value=0).to_dict(),
                  "alignment": {}, "gain": {}, "models": {}}
    for p, g in ok.groupby("person"):
        summ["alignment"][p] = {k: [round(float(x), 3) for x in g[k].quantile([.1, .5, .9])]
                                for k in ("align_rho", "align_scale", "align_shift_px", "dt")}
    lines = []
    for p, g in ok.groupby("person"):
        for vname, sc, rmin in variants:
            for us in unsharps:
                for n in NS:
                    tag = f"{vname}_u{us:g}_n{n}"
                    for metric in ("psnr", "ssim"):
                        col = f"gain_{tag}_{metric}"
                        g[col] = g[f"{tag}_{metric}"] - g[f"single_{metric}"]
                        if p == "brady":
                            m, lo, hi, ncls = bootstrap_classes(g, col)
                            kind = "class bootstrap"
                        else:
                            m, lo, hi = bootstrap_pairs(g, col)
                            ncls, kind = g["class_id"].nunique(), "pair bootstrap (one class)"
                        lines.append({"person": p, "variant": vname, "scale": sc, "rho_min": rmin,
                                      "unsharp": us, "n": n,
                                      "metric": metric, "gain": m, "lo": lo, "hi": hi,
                                      "pairs": int(np.isfinite(g[col]).sum()), "classes": ncls,
                                      "interval": kind,
                                      "used_median": float(g[f"{tag}_used"].median())})
        for col in [c for c in g.columns if c.startswith("model_") and c.endswith("_psnr")]:
            name = col[len("model_"):-len("_psnr")]
            for metric in ("psnr", "ssim"):
                gcol = f"gain_model_{name}_{metric}"
                g[gcol] = g[f"model_{name}_{metric}"] - g[f"single_{metric}"]
                m, lo, hi, _ = bootstrap_classes(g, gcol) if p == "brady" else (*bootstrap_pairs(g, gcol), 1)
                summ["models"].setdefault(p, {})[f"{name} {metric}"] = [round(m, 3), round(lo, 3), round(hi, 3)]
        summ["single"] = summ.get("single", {})
        summ["single"][p] = {"psnr": round(float(g["single_psnr"].mean()), 2),
                             "ssim": round(float(g["single_ssim"].mean()), 3),
                             "psnr_raw": round(float(g["single_psnr_raw"].mean()), 2)}
    gain = pd.DataFrame(lines)
    gain.to_csv(out / "gain_vs_n.csv", index=False)
    summ["gain_table"] = gain.round(3).to_dict(orient="records")
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    return summ


# --------------------------------------------------------------------------- no reference


def sharpness(out: Path = OUT_DIR, per_person: int = 60, cfg: StackCfg = CFG, seed: int = 0,
              size: int = R_EVAL) -> pd.DataFrame:
    """Frames with no stage face nearby (no stage index within 30 s): no-reference measures of
    the single frame and of stacks N (scale 2), compared within each frame."""
    st = stage_index()
    df = strip_rows()
    rng = np.random.default_rng(seed)
    pca = load_pca_codes()
    picks = []
    for p, g in df[df["sharp_ok"]].groupby("person"):
        g = g.copy()
        near = np.zeros(len(g), bool)
        for _, s in st[st["person"] == p].iterrows():
            near |= (g["class_id"].to_numpy() == s["class_id"]) & (np.abs(g["t_s"].to_numpy() - s["t_s"]) < 30)
        g = g[~near]
        q = D.quotas(g.groupby("class_id").size(), per_person)
        for cid, gc in g.groupby("class_id"):
            if q[cid]:
                picks.append(gc.iloc[rng.choice(len(gc), int(q[cid]), replace=False)])
    pick = pd.concat(picks)
    rows = []
    for (cid, person), pool in pools_for(df[df["class_id"].isin(pick["class_id"].unique())], FACES_DIR, pca):
        want = pick[(pick["class_id"] == cid) & (pick["person"] == person)]["t_s"].to_numpy()
        for t in want:
            i = int(np.argmin(np.abs(pool.t - t)))
            single = pool.crop(i, size)
            row = {"class_id": cid, "person": person, "t_s": float(t)}
            row.update({f"single_{k}": v for k, v in detail(single, size).items()})
            stacks, info = pool.stack(i, cfg, NS)
            for n, img in stacks.items():
                row.update({f"n{n}_{k}": v for k, v in detail(img, size).items()})
                row[f"n{n}_used"] = info["used"][n]
            rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(out / "sharpness.csv", index=False)
    return res


# --------------------------------------------------------------------------- stills


def stills(out: Path = OUT_DIR / "stills", per_person: int = 300, size: int = 96,
           cfg: StackCfg = BEST, seed: int = 0) -> pd.DataFrame:
    """Stacked stills spread over classes (equal quotas) and poses (k-means on PCA codes in
    each class, the frame nearest each centre), as PNG with an index. Frames with at least two
    sharp time neighbours within the window are preferred (otherwise there is nothing to
    stack)."""
    df = strip_rows()
    pca = load_pca_codes()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    quota = {p: D.quotas(g.groupby("class_id").size(), per_person)
             for p, g in df[df["sharp_ok"]].groupby("person")}
    for (cid, person), pool in pools_for(df, FACES_DIR, pca):
        q = int(quota.get(person, {}).get(cid, 0))
        cand = np.flatnonzero(pool.sharp_ok)
        if q == 0 or not len(cand):
            continue
        nb = np.array([int((pool.sharp_ok & (np.abs(pool.t - pool.t[i]) <= cfg.window_s)).sum()) - 1
                       for i in cand])
        if (nb >= 2).sum() >= q:
            cand = cand[nb >= 2]
        X = pool.codes[cand].astype(np.float32)
        k = min(q, len(cand))
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
        cv2.setRNGSeed(seed)
        _, lab, cent = cv2.kmeans(X, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        chosen = sorted({int(cand[np.argmin(np.linalg.norm(X - c, axis=1))]) for c in cent})
        d = out / person
        d.mkdir(parents=True, exist_ok=True)
        for i in chosen:
            stacks, info = pool.stack(i, cfg, (cfg.n,), out_px=size)
            img = (stacks[cfg.n] * 255).round().astype(np.uint8)
            name = f"{cid}_{int(round(pool.t[i] * 1000)):09d}.png"
            cv2.imwrite(str(d / name), img[..., ::-1])
            r = pool.rows.iloc[i]
            kept = info["kept"][: cfg.n]
            rows.append({"file": f"{person}/{name}", "person": person, "class_id": cid,
                         "t_s": float(pool.t[i]), "frames_used": info["used"][cfg.n],
                         "rho_median": float(np.median([info["rho"][k] for k in kept])),
                         "native_side": float(r["side"]), "speaking": bool(r["speaking"]),
                         "size": size, "n": cfg.n, "scale": round(size / float(r["side"]), 2)})
        print(f"class {cid} {person}: {len(chosen)} stills", flush=True)
    idx = pd.DataFrame(rows)
    idx.to_csv(out / "index.csv", index=False)
    return idx


# --------------------------------------------------------------------------- figure


def figure(out: Path = OUT_DIR) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ex = np.load(out / "examples.npz")
    imgs, people, cols = ex["images"].astype(np.float32), ex["person"], list(ex["columns"])
    gain = pd.read_csv(out / "gain_vs_n.csv")
    if (out / "temporal" / "gain_vs_n.csv").exists():                 # the +-4 s variant
        gain = pd.concat([gain, pd.read_csv(out / "temporal" / "gain_vs_n.csv")])
    titles = {"single": "single frame", "n4": "stack of 4", "n16": "stack of 16",
              "n64": "stack of 64", "stage": "stage face (reference)"}
    nr = len(imgs)
    fig = plt.figure(figsize=(7.2, 1.25 * nr + 3.2))
    gs = fig.add_gridspec(nr + 2, 5, height_ratios=[1] * nr + [0.35, 2.0], hspace=0.08, wspace=0.04)
    for i in range(nr):
        for j, c in enumerate(cols):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(np.clip(imgs[i, j], 0, 1), interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(titles.get(c, c), fontsize=7, color="#191919")
            if j == 0:
                ax.set_ylabel(str(people[i]), fontsize=7, color="#191919")
    ax = fig.add_subplot(gs[nr + 1, :])
    colors = {"brady": "#257de0", "watson": "#f47230"}
    styles = {"s2": ("-", "2x"), "s3": ((0, (3, 2)), "3x"), "s2loose": ((0, (1, 1.5)), "2x, loose"),
              "t4": ((0, (6, 1, 1, 1)), "2x, time neighbours only (+-4 s)")}
    for p, g in gain[(gain["metric"] == "psnr") & (gain["unsharp"] == 0)].groupby("person"):
        for vname, (ls, lab) in styles.items():
            h = g[g["variant"] == vname].sort_values("n")
            if not len(h):
                continue
            ax.plot(h["n"], h["gain"], ls=ls, lw=2, marker="o", ms=4, color=colors.get(p, "#666"),
                    label=f"{p}, {lab}")
            if vname in ("s2", "t4") and p == "brady":
                ax.fill_between(h["n"], h["lo"], h["hi"], color=colors.get(p, "#666"), alpha=0.12,
                                lw=0)
    ax.axhline(0, color="#666666", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(NS), [str(n) for n in NS])
    ax.set_xlabel("frames in the stack (N)")
    ax.set_ylabel("PSNR gain over one frame (dB)")
    ax.grid(True, color="#e6e6e6", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("PSNR gain over one frame, scored against the stage face "
                 "(bands: brady, 95% class-bootstrap interval)", fontsize=8, loc="left")
    path = out / "stack_figure.png"
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- dense bursts

DENSE_DIR = P3 / "private" / "faces_dense"
DENSE_OUT = OUT_DIR / "dense"
DENSE_NS = (1, 3, 7, 15, 29)
SIGMAS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.25, 1.5)      # native pixels
NLM_H = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0)     # on 0-255 values


def dense_index(dense_dir: Path = DENSE_DIR, lists: tuple[str, ...] | None = None) -> pd.DataFrame:
    """One row per frame of the 24 fps bursts (29 frames around a moment)."""
    fs = sorted((dense_dir / "index").glob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    for c in ("person", "list", "file"):
        df[c] = df[c].astype(object)
    df["class_id"] = df["class_id"].astype(int)
    if lists:
        df = df[df["list"].isin(lists)].reset_index(drop=True)
    return df


def burst_target(rows: pd.DataFrame, t_ref: float, rule: D.CropRule = D.RULE):
    """Frames of one burst ordered by time distance to t_ref, and the target row (the nearest
    frame with a face) with its crop square. All frames share the tile box, so every frame
    is cut with the target's square and registration absorbs the real motion."""
    rows = rows.assign(dt=(rows["frame_t_s"] - t_ref).abs()).sort_values("dt", kind="stable")
    faces = rows[rows["face_w"].notna() & rows["face_h"].notna()]
    if not len(faces):
        return rows, None
    t = faces.iloc[[0]].copy()
    for c in ("w", "h", "label_y0", "face_x", "face_y", "face_w", "face_h"):
        t[c] = t[c].astype(float)
    b = D.crop_boxes(t, rule)
    trow = t.iloc[0].copy()
    trow["x0"], trow["y0"], trow["side"] = b["x0"].iloc[0], b["y0"].iloc[0], b["side"].iloc[0]
    trow["label_top"] = D.label_top(t, rule)[0]
    first = rows.index.get_loc(t.index[0])
    order = [first] + [i for i in range(len(rows)) if i != first]
    return rows.iloc[order], trow


def midband(img: np.ndarray) -> float:
    """Detail energy between fine and coarse scales: variance of a difference of Gaussians
    (sd 1 and 3 px) of the grey image. Upsampled compression noise lives in this band."""
    g = gray(img).astype(np.float64)
    return float((cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 3.0)).var())


def denoise_native(native: np.ndarray, kind: str, prm: float) -> np.ndarray:
    if kind == "gauss":
        return cv2.GaussianBlur(native, (0, 0), prm)
    u8 = np.clip(native * 255 + 0.5, 0, 255).astype(np.uint8)
    return cv2.fastNlMeansDenoisingColored(u8, None, prm, prm, 3, 7).astype(np.float32) / 255


def matched_denoise(native: np.ndarray, out_px: int, target_mid: float, kind: str = "gauss",
                    cache: dict | None = None) -> tuple[np.ndarray, float]:
    """One frame denoised spatially at its native size (Gaussian blur or non-local means),
    upsampled to out_px, with the strength whose band-pass detail energy is closest to
    target_mid (the stack's). An equally smooth single frame: 'more frames' gets no credit
    for what a filter on one frame does."""
    grid = SIGMAS if kind == "gauss" else NLM_H
    cache = {} if cache is None else cache
    best, best_d, best_p = None, math.inf, 0.0
    for prm in grid:
        key = (kind, prm)
        if key not in cache:
            y = denoise_native(native, kind, prm)
            y = np.clip(cv2.resize(y, (out_px, out_px), interpolation=cv2.INTER_CUBIC), 0, 1)
            cache[key] = (y, midband(y))
        y, mb = cache[key]
        d = abs(math.log(max(mb, 1e-12)) - math.log(max(target_mid, 1e-12)))
        if d < best_d:
            best, best_d, best_p = y, d, prm
    return best, best_p


def hp(x: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    g = gray(x).astype(np.float64)
    return g - cv2.GaussianBlur(g, (0, 0), sigma)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    den = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else float("nan")


def error_split(frames: list[np.ndarray], ref: np.ndarray, mask: np.ndarray) -> dict:
    """How much of a single frame's error (against the reference) changes from frame to frame.
    With the frames registered and gain-matched to the reference, the error of frame k is
    shared + varying_k; the varying part is k's deviation from the burst mean. Only the varying
    part can be averaged away, so (1 - share * (1 - 1/n)) bounds the MSE ratio of an n-frame
    mean if that part were independent between frames."""
    n = len(frames)
    m = mask
    F = np.stack(frames).astype(np.float64)
    raw_mean = F.mean(0)
    for ch in range(3):        # one gain/offset for the whole burst, fitted on its mean: a
        x, y = raw_mean[..., ch][m], ref[..., ch][m]   # per-frame fit would shrink noisy frames
        g, o = np.linalg.lstsq(np.c_[x, np.ones_like(x)], y, rcond=None)[0]
        F[..., ch] = F[..., ch] * g + o
    mean = F.mean(0)
    total = float(np.mean([np.mean((f[m] - ref[m]) ** 2) for f in F]))
    vary = float(np.mean([np.mean((f[m] - mean[m]) ** 2) for f in F])) * n / max(n - 1, 1)
    share = vary / total if total > 0 else float("nan")
    bound = -10 * math.log10(max(1e-6, 1 - share * (1 - 1 / n))) if n > 1 else 0.0
    return {"n": n, "error_mse": total, "varying_mse": vary, "varying_share": share,
            "bound_db": bound}


def lag_correlations(frames: list[np.ndarray], ks: list[int], mask: np.ndarray,
                     lags=(1, 2, 4, 8, 16, 28)) -> dict:
    """Correlation, over pixels, of two frames' deviations from the burst mean (fine detail
    only), averaged over frame pairs k apart in time. Independent errors give about -1/(n-1);
    errors carried from frame to frame (inter-frame prediction) give clearly positive values."""
    m = mask
    mean = np.mean(frames, axis=0)
    dev = [hp(f - mean + 0.5)[m] for f in frames]
    out = {}
    for lag in lags:
        c = [_corr(dev[i], dev[j]) for i in range(len(ks)) for j in range(len(ks))
             if ks[j] - ks[i] == lag]
        out[lag] = float(np.nanmean(c)) if c else float("nan")
    return out


def evaluate_dense(out: Path = DENSE_OUT, scales=(2, 3), ns=DENSE_NS, cfg: StackCfg = CFG,
                   limit: int = 0) -> pd.DataFrame:
    """Every stage face with a 24 fps burst of the same person: stacks of the N frames nearest
    in time (N in ns), scored against the stage face exactly as `evaluate` scores strip stacks;
    a single frame denoised to the same noise level (Gaussian, non-local means) as control;
    and where the single frame's error comes from (shared by all frames or not)."""
    out.mkdir(parents=True, exist_ok=True)
    st = stage_index()
    dense = dense_index(lists=("pairs",))
    strip = strip_rows(sorted(st["class_id"].unique()))
    strip = strip[strip["pool_ok"]]
    if limit:
        st = pd.concat([g.iloc[:: max(1, len(g) // limit)] for _, g in st.groupby("person")])
    rows, pics = [], []
    t0 = time.time()
    for j, (_, srow) in enumerate(st.sort_values(["class_id", "t_s"]).iterrows()):
        base = {"class_id": int(srow["class_id"]), "person": srow["person"], "t_stage": srow["t_s"]}
        b = dense[(dense["class_id"] == srow["class_id"]) & (dense["person"] == srow["person"])
                  & ((dense["t_s"] - srow["t_s"]).abs() < 1e-3)]
        if not len(b):
            rows.append({**base, "status": "no burst"})
            continue
        b, trow = burst_target(b, srow["t_s"])
        if trow is None:
            rows.append({**base, "status": "no face in burst"})
            continue
        tiles = [cv2.imread(str(DENSE_DIR / f), cv2.IMREAD_COLOR) for f in b["file"]]
        ks = b["k"].to_numpy(int)

        def cut(tile, o):
            return render(tile, trow["x0"], trow["y0"], trow["side"], trow["label_top"], o)

        stage = cv2.imread(str(STAGE_DIR / srow["file"]), cv2.IMREAD_COLOR)
        ref, valid = render_stage(stage, srow, trow, R_EVAL)
        single = cut(tiles[0], R_EVAL)
        ref_a, val_a, rho, W = align_reference(single, ref, valid)
        clean = clean_mask(trow, R_EVAL)
        base.update(dt=float(b["dt"].iloc[0]), frames=len(b), native_side=float(trow["side"]),
                    align_rho=rho, align_scale=float(math.sqrt(abs(np.linalg.det(W[:, :2])))),
                    align_shift_px=float(np.abs(W[:, 2]).max()), valid_share=float((val_a & clean).mean()))
        if not np.isfinite(rho) or rho < 0.6 or (val_a & clean).mean() < 0.75:
            rows.append({**base, "status": "alignment failed"})
            continue
        row = {**base, "status": "ok"}
        row.update({f"single_{k}": v for k, v in aligned_score(single, ref, valid, clean).items()})
        nz_single = midband(single)
        native = cut(tiles[0], max(8, int(round(trow["side"]))))
        dn_cache: dict = {}
        pic = {"single": single, "stage": ref_a}
        for sc in scales:
            o = int(round(sc * trow["side"]))
            frames = [cut(t, o) for t in tiles]
            stacks, info = fuse(frames, replace(cfg, scale=float(sc)), ns, keep=(sc == scales[0]))
            row[f"d{sc}_rejected"] = len(info["rejected"])
            row[f"d{sc}_tried"] = info["tried"]
            for n, img in stacks.items():
                im = cv2.resize(img, (R_EVAL, R_EVAL), interpolation=cv2.INTER_AREA
                                if img.shape[0] > R_EVAL else cv2.INTER_CUBIC)
                tag = f"d{sc}_n{n}"
                row.update({f"{tag}_{k}": v for k, v in aligned_score(im, ref, valid, clean).items()})
                row[f"{tag}_used"] = info["used"][n]
                row[f"{tag}_noise"] = midband(im)
                if sc == scales[0]:
                    if n in (7, 29):
                        pic[f"n{n}"] = im
                    if n > 1:                                  # equal-strength spatial denoise
                        for kind in ("gauss", "nlm"):
                            y, prm = matched_denoise(native, R_EVAL, row[f"{tag}_noise"], kind,
                                                     dn_cache)
                            sc_ = aligned_score(y, ref, valid, clean)
                            row.update({f"{tag}_{kind}_{k}": v for k, v in sc_.items()})
                            row[f"{tag}_{kind}_param"] = prm
            if sc == scales[0] and len(info["frames"]) >= 5:   # where the error comes from
                regR = [cv2.resize(f, (R_EVAL, R_EVAL), interpolation=cv2.INTER_AREA
                                   if f.shape[0] > R_EVAL else cv2.INTER_CUBIC) for f in info["frames"]]
                m = val_a & clean
                m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                row.update({f"err_{k}": v for k, v in error_split(regR, ref_a, m).items()})
                kk = [int(ks[i]) for i in info["frame_idx"]]
                row.update({f"lag{k}": v for k, v in lag_correlations(regR, kk, m).items()})
                # residual (against the stage face, fine detail) of the target vs other frames
                r0 = hp(match_gain(regR[0], ref_a, m) - ref_a + 0.5)[m]
                for lag in (1, 12):
                    near = [i for i, k in enumerate(kk) if abs(k - kk[0]) == lag]
                    if near:
                        ri = hp(match_gain(regR[near[0]], ref_a, m) - ref_a + 0.5)[m]
                        row[f"res_corr_{lag}f"] = _corr(r0, ri)
        # the 2-second comparison: the person's strip frames about 2 s away (other extraction)
        sp = strip[(strip["class_id"] == srow["class_id"]) & (strip["person"] == srow["person"])]
        cs = []
        for dt2 in (-2.0, 2.0):
            if not len(sp):
                break
            i2 = int(np.argmin(np.abs(sp["t_s"].to_numpy() - (srow["t_s"] + dt2))))
            r2 = sp.iloc[i2]
            if abs(r2["t_s"] - (srow["t_s"] + dt2)) > 0.75:
                continue
            tile2 = cv2.imread(str(FACES_DIR / r2["file"]), cv2.IMREAD_COLOR)
            if tile2 is None or tile2.shape[:2] != tiles[0].shape[:2]:
                continue
            f2 = cut(tile2, R_EVAL)
            W2, rho2, ok2 = register(f2, single, cfg)
            if not ok2:
                continue
            m = cv2.erode((val_a & clean).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            r0 = hp(match_gain(single, ref_a, m) - ref_a + 0.5)[m]
            ri = hp(match_gain(apply_warp(f2, W2), ref_a, m) - ref_a + 0.5)[m]
            cs.append(_corr(r0, ri))
        row["res_corr_2s"] = float(np.mean(cs)) if cs else float("nan")
        row["nz_single"] = nz_single
        rows.append(row)
        pics.append((srow["person"], int(srow["class_id"]), pic))
        if (j + 1) % 50 == 0:
            print(f"{j + 1} stage faces ({time.time() - t0:.0f} s)", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "pairs.csv", index=False)
    sel = []
    for p in ("brady", "watson"):
        mine = [x for x in pics if x[0] == p]
        if mine:
            sel += [mine[i] for i in np.linspace(0, len(mine) - 1, min(4, len(mine))).astype(int)]
    if sel:
        keys = ["single", "n7", "n29", "stage"]
        arr = np.stack([np.stack([s_[2][k] for k in keys]) for s_ in sel]).astype(np.float16)
        np.savez_compressed(out / "examples.npz", images=arr, person=np.array([s_[0] for s_ in sel]),
                            columns=np.array(keys))
    return res


def summarize_dense(res: pd.DataFrame, out: Path = DENSE_OUT, scales=(2, 3), ns=DENSE_NS) -> dict:
    ok = res[res["status"] == "ok"].copy()
    summ: dict = {"pairs": res.groupby(["person", "status"]).size().unstack(fill_value=0).to_dict()}
    lines = []
    for p, g in ok.groupby("person"):
        g = g.copy()

        def boot(col):
            if p == "brady":
                m, lo, hi, _ = bootstrap_classes(g, col)
            else:
                m, lo, hi = bootstrap_pairs(g, col)
            return m, lo, hi

        for sc in scales:
            for n in ns:
                tag = f"d{sc}_n{n}"
                for metric in ("psnr", "ssim", "psnr_raw"):
                    rec = {"person": p, "scale": sc, "n": n, "metric": metric,
                           "pairs": len(g), "classes": int(g["class_id"].nunique()),
                           "used_median": float(g[f"{tag}_used"].median())}
                    g["_x"] = g[f"{tag}_{metric}"] - g[f"d{sc}_n1_{metric}"]
                    rec["gain_vs_n1"], rec["lo"], rec["hi"] = boot("_x")
                    g["_x"] = g[f"{tag}_{metric}"] - g[f"single_{metric}"]
                    rec["gain_vs_single"] = boot("_x")[0]
                    if sc == scales[0] and n > 1:
                        for kind in ("gauss", "nlm"):
                            g["_x"] = g[f"{tag}_{metric}"] - g[f"{tag}_{kind}_{metric}"]
                            rec[f"vs_{kind}"], rec[f"vs_{kind}_lo"], rec[f"vs_{kind}_hi"] = boot("_x")
                            g["_x"] = g[f"{tag}_{kind}_{metric}"] - g[f"single_{metric}"]
                            rec[f"{kind}_vs_single"] = boot("_x")[0]
                    lines.append(rec)
        err = {c: [round(float(x), 3) for x in g[c].quantile([.1, .5, .9])]
               for c in ("err_varying_share", "err_bound_db", "res_corr_1f", "res_corr_12f",
                         "res_corr_2s", "lag1", "lag4", "lag16", "lag28") if c in g}
        noise = {f"n{n}": round(float((g[f"d{scales[0]}_n{n}_noise"] / g["nz_single"]).median()), 3) for n in ns}
        summ.setdefault("errors", {})[p] = err
        summ.setdefault("noise_ratio", {})[p] = noise
        summ.setdefault("alignment", {})[p] = {
            k: [round(float(x), 3) for x in g[k].quantile([.1, .5, .9])]
            for k in ("align_rho", "align_scale", "align_shift_px", "dt")}
        summ.setdefault("single", {})[p] = {"psnr": round(float(g["single_psnr"].mean()), 2),
                                            "ssim": round(float(g["single_ssim"].mean()), 3)}
        summ.setdefault("rejected_share", {})[p] = {
            f"{sc}x": round(float((g[f"d{sc}_rejected"] / g[f"d{sc}_tried"].clip(lower=1)).median()), 3)
            for sc in scales}
    gain = pd.DataFrame(lines)
    gain.to_csv(out / "gain_vs_n.csv", index=False)
    summ["gain_table"] = gain.round(3).to_dict(orient="records")
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    return summ


DENSE_BEST = StackCfg(n=3, scale=2.0)          # the best setting on the stage faces (14 Dec)


def stills_dense(out: Path = OUT_DIR / "stills_dense", lists=("stills", "stills_speaking"),
                 size: int = 96, cfg: StackCfg = DENSE_BEST) -> pd.DataFrame:
    """One still per burst of the given lists: the cfg.n frames nearest the burst centre,
    registered and combined at cfg.scale, resized to size x size. PNG files and an index."""
    dense = dense_index(lists=lists)
    rows = []
    t0 = time.time()
    for (lst, cid, person, t), b in dense.groupby(["list", "class_id", "person", "t_s"]):
        b, trow = burst_target(b, t)
        if trow is None:
            continue
        b = b.iloc[: max(cfg.n + 4, 2 * cfg.n)]          # spares in case a frame is rejected
        o = int(round(cfg.scale * trow["side"]))
        frames = [render(cv2.imread(str(DENSE_DIR / f), cv2.IMREAD_COLOR), trow["x0"], trow["y0"],
                         trow["side"], trow["label_top"], o) for f in b["file"]]
        stacks, info = fuse(frames, cfg, (cfg.n,))
        img = cv2.resize(stacks[cfg.n], (size, size), interpolation=cv2.INTER_AREA
                         if o > size else cv2.INTER_CUBIC)
        d = out / lst / person
        d.mkdir(parents=True, exist_ok=True)
        name = f"{cid}_{int(round(t * 1000)):09d}.png"
        cv2.imwrite(str(d / name), (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1])
        rows.append({"file": f"{lst}/{person}/{name}", "list": lst, "person": person,
                     "class_id": int(cid), "t_s": float(t), "frames_used": info["used"][cfg.n],
                     "native_side": float(trow["side"]), "speaking": bool(b["speaking"].mean() > 0.5),
                     "speech_share": float(b["speech_share"].mean()), "size": size, "n": cfg.n,
                     "scale": cfg.scale})
    idx = pd.DataFrame(rows)
    idx.to_csv(out / "index.csv", index=False)
    print(f"{len(idx)} stills ({time.time() - t0:.0f} s)", flush=True)
    return idx


def figure_dense(out: Path = DENSE_OUT, old: Path = OUT_DIR) -> Path:
    """single | dense stack of 7 | of 29 | stage face, per person; and the gain against N for
    the dense bursts next to the earlier 2-second stacks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ex = np.load(out / "examples.npz")
    imgs, people, cols = ex["images"].astype(np.float32), ex["person"], list(ex["columns"])
    gain = pd.read_csv(out / "gain_vs_n.csv")
    titles = {"single": "single frame", "n7": "dense stack of 7", "n29": "dense stack of 29",
              "stage": "stage face (reference)"}
    nr = len(imgs)
    fig = plt.figure(figsize=(6.0, 1.35 * nr + 3.4))
    gs = fig.add_gridspec(nr + 2, 4, height_ratios=[1] * nr + [0.35, 2.0], hspace=0.08, wspace=0.04)
    for i in range(nr):
        for j, c in enumerate(cols):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(np.clip(imgs[i, j], 0, 1), interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_visible(False)
            if i == 0:
                ax.set_title(titles.get(c, c), fontsize=7, color="#191919")
            if j == 0:
                ax.set_ylabel(str(people[i]), fontsize=7, color="#191919")
    ax = fig.add_subplot(gs[nr + 1, :])
    colors = {"brady": "#257de0", "watson": "#f47230"}
    for p, g in gain[gain["metric"] == "psnr"].groupby("person"):
        for sc, ls in ((2, "-"), (3, (0, (3, 2)))):
            h = g[g["scale"] == sc].sort_values("n")
            ax.plot(h["n"], h["gain_vs_n1"], ls=ls, lw=2, marker="o", ms=4,
                    color=colors.get(p, "#666"), label=f"{p}, 24 fps burst, {sc}x")
            if sc == 2 and p == "brady":
                ax.fill_between(h["n"], h["lo"], h["hi"], color=colors[p], alpha=0.12, lw=0)
        h = g[g["scale"] == 2].dropna(subset=["vs_gauss"]).sort_values("n")
        ax.plot(h["n"], h["nlm_vs_single"], ls=(0, (1, 1.5)), lw=1.5, color=colors.get(p, "#666"),
                label=f"{p}, one frame + matched NLM denoise")
    if (old / "gain_vs_n.csv").exists():
        o = pd.read_csv(old / "gain_vs_n.csv")
        o = o[(o["metric"] == "psnr") & (o["variant"] == "s2") & (o["unsharp"] == 0) & (o["person"] == "brady")]
        ax.plot(o["n"], o["gain"], ls=(0, (6, 1, 1, 1)), lw=1.5, color="#666666",
                label="brady, 2-s strip frames (earlier), 2x")
    ax.axhline(0, color="#666666", lw=1)
    ax.set_xscale("log", base=2)
    ticks = sorted(set(DENSE_NS) | {64})                  # 4 and 16 would collide with 3 and 15
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlabel("frames in the stack (N)")
    ax.set_ylabel("PSNR gain over one frame (dB)")
    ax.grid(True, color="#e6e6e6", lw=0.6)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Scored against the stage face (band: brady 2x, 95% class-bootstrap interval)",
                 fontsize=8, loc="left")
    path = out / "dense_figure.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["evaluate", "sharpness", "stills", "figure"])
    ap.add_argument("--dense", action="store_true",
                    help="use the 24 fps bursts (private/faces_dense) as the stacking pool")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--n", type=int, default=BEST.n, help="stills: frames per stack")
    ap.add_argument("--size", type=int, default=96, help="stills: output side")
    ap.add_argument("--per-person", type=int, default=300)
    ap.add_argument("--motion", default=CFG.motion, choices=["affine", "euclidean"])
    ap.add_argument("--limit", type=int, default=0, help="evaluate: about this many pairs per person")
    ap.add_argument("--unsharp", type=float, default=0.0, help="stills: unsharp amount")
    ap.add_argument("--runs", type=Path, default=RUNS,
                    help="trained models for the model rows of `evaluate` (read only)")
    ap.add_argument("--temporal", action="store_true",
                    help="evaluate: only the time neighbours within 4 s (no PCA neighbours)")
    a = ap.parse_args(argv)
    cfg = replace(CFG, motion=a.motion)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.what == "evaluate" and a.dense:
        out = a.out if a.out != OUT_DIR else DENSE_OUT
        res = evaluate_dense(out, cfg=cfg, limit=a.limit)
        summ = summarize_dense(res, out)
        print(json.dumps({k: v for k, v in summ.items() if k != "gain_table"}, indent=1))
        g = pd.DataFrame(summ["gain_table"])
        print(g[g["metric"] == "psnr"].to_string(index=False))
        print(figure_dense(out))
    elif a.what == "figure" and a.dense:
        print(figure_dense(a.out if a.out != OUT_DIR else DENSE_OUT))
    elif a.what == "evaluate":
        variants = TEMPORAL if a.temporal else VARIANTS
        if a.temporal:
            cfg = replace(cfg, window_s=4.0, window_only=True)
        res = evaluate(a.out, cfg=cfg, limit=a.limit, variants=variants, runs=a.runs)
        summ = summarize(res, a.out, variants=variants)
        print(json.dumps({k: summ[k] for k in ("pairs", "alignment", "single", "models")}, indent=1))
        g = pd.DataFrame(summ["gain_table"])
        print(g[g["metric"] == "psnr"].to_string(index=False))
        figure(a.out)
    elif a.what == "sharpness":
        res = sharpness(a.out, a.per_person, cfg)
        for p, g in res.groupby("person"):
            for n in NS:
                print(p, n, {k: round(float(np.median(g[f"n{n}_{k}"] / g[f"single_{k}"])), 3)
                             for k in ("lap_var", "noise", "midband")}, "used", g[f"n{n}_used"].median())
    elif a.what == "stills" and a.dense:
        idx = stills_dense(a.out / "stills_dense", size=a.size)
        print(idx.groupby(["list", "person"]).size().to_dict())
    elif a.what == "stills":
        idx = stills(a.out / "stills", a.per_person, a.size,
                     replace(BEST, motion=a.motion, n=a.n, unsharp=a.unsharp))
        print(idx.groupby("person").size().to_dict())
    else:
        print(figure(a.out))
    print(f"{time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
