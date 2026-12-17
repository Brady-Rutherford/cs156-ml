"""Score every trained face model on the held-out classes and draw the figures.

    ../.venv/bin/python -m faces.ae.evaluate                       # all runs under ae_out/runs
    ../.venv/bin/python -m faces.ae.evaluate --runs private/faces/ae_out/sanity --limit 3000

Writes to `private/faces/ae_out/eval/` (figures show faces: never copy them to the public
folder; the CSV/JSON tables hold numbers only):

* `recon_table.csv`   test MSE, PSNR, SSIM per model and k (all, and per person); the data
                      of `recon_vs_k.png` (error against k, PCA as the reference line)
* `pca_vs_linear.csv` principal angles between the linear AE's decoder columns and PCA's top k
* `denoise.csv`       clean / corrupted inputs (Gaussian noise sd 0.1 and 0.2) for PCA, conv
                      AE and denoising AE
* `swap.json`         two-decoder model: identity of swaps (person classifiers trained on real
                      images; nearest neighbours in PCA space), pose and mouth kept (landmark
                      and mouth-region correlations source vs swap), person read from the code
* `speaking_probe.csv` logistic regression from each latent to `speaking`, AUC on held-out classes
* figures: recon_vs_k, learning_curves, recon_grid, eigenfaces, denoise_grid, swap_grid,
  vae_samples, vae_interp, traversal_<model>_k<k> (PNG)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import models as M
from .train import OUT as RUNS
from .train import Data, corrupt, pick_device

HERE = Path(__file__).resolve().parent
P3 = HERE.parents[1]
DATA = P3 / "private" / "faces" / "ae_data" / "faces48.npz"
EVAL = P3 / "private" / "faces" / "ae_out" / "eval"
YUNET = P3 / "private" / "models" / "face_detection_yunet_2023mar.onnx"
PEOPLE = ("brady", "watson")
KS = (8, 16, 32, 64, 128)

# reference palette (light): categorical slots in fixed order; PCA is the neutral reference
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MODEL_ORDER = ["pca", "linear", "dense", "conv", "dae", "vae", "swap", "sharp"]
LABEL = {"pca": "PCA (eigenfaces)", "linear": "Linear AE", "dense": "Deep dense AE",
         "conv": "Conv AE", "dae": "Denoising conv AE", "vae": "VAE",
         "swap": "Two-decoder AE (own decoder)", "sharp": "Conv AE, sharper loss (MSE+L1+edges)"}
COLOR = {"pca": INK2, **{m: SLOTS[i % len(SLOTS)] for i, m in enumerate(MODEL_ORDER[1:])}}
BLUES = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"]       # k, ordinal


# --------------------------------------------------------------------------- metrics


def psnr(mse: torch.Tensor) -> torch.Tensor:
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-10))


def _gauss(win: int = 11, sigma: float = 1.5) -> torch.Tensor:
    t = torch.arange(win, dtype=torch.float32) - (win - 1) / 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return torch.outer(g, g)


def ssim(x: torch.Tensor, y: torch.Tensor, win: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Structural similarity per image (Wang et al. 2004): Gaussian window 11 x 11, sd 1.5,
    K1 0.01, K2 0.03, data range 1, valid positions only, averaged over RGB channels."""
    c = x.shape[1]
    w = _gauss(win, sigma).to(x.device)[None, None].repeat(c, 1, 1, 1)
    c1, c2 = 0.01 ** 2, 0.03 ** 2

    def f(t):
        return F.conv2d(t, w, groups=c)

    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx * mx, f(y * y) - my * my, f(x * y) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return m.flatten(1).mean(1)


def grad_energy(x: torch.Tensor) -> torch.Tensor:
    """Mean squared horizontal + vertical difference of the grey image, per image."""
    g = x.mean(1)
    return ((g[:, :, 1:] - g[:, :, :-1]).pow(2).flatten(1).mean(1)
            + (g[:, 1:, :] - g[:, :-1, :]).pow(2).flatten(1).mean(1))


def image_scores(xh: torch.Tensor, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """MSE, PSNR, SSIM, and `sharp`: the reconstruction's gradient energy over the input's
    (1: as much fine contrast as the input; squared-error models sit well below 1)."""
    xh = xh.clamp(0, 1)
    mse = (xh - x).pow(2).flatten(1).mean(1)
    sharp = grad_energy(xh) / grad_energy(x).clamp_min(1e-8)
    return {"mse": mse, "psnr": psnr(mse), "ssim": ssim(xh, x), "sharp": sharp}


# --------------------------------------------------------------------------- runs


def load_run(run_dir: Path, device) -> tuple[torch.nn.Module, dict] | None:
    if run_dir.name == "pca":
        p = run_dir / "pca.pt"
        if not p.exists():
            return None
        st = torch.load(p, map_location="cpu", weights_only=False)
        m = M.PCA(3 * st["size"] ** 2, st["k_max"])
        m.load_state_dict(st["model"])
        return m.to(device).eval(), st["cfg"]
    p = run_dir / "best.pt"
    if not p.exists():
        return None
    st = torch.load(p, map_location="cpu", weights_only=False)
    c = st["cfg"]
    m = M.build(c["model"], c["k"], st["size"], tuple(c["ch"]), None, tuple(c["hidden"]),
                c.get("in_norm", True))
    m.load_state_dict(st["model"])
    return m.to(device).eval(), c


def find_runs(runs: Path) -> list[tuple[str, int, Path]]:
    """(model, k, dir) for every finished or best-so-far run; PCA once per k in KS."""
    out = []
    for d in sorted(runs.iterdir()) if runs.exists() else []:
        if d.name == "pca" and (d / "pca.pt").exists():
            out.append(("pca", 0, d))
        elif "_k" in d.name and (d / "best.pt").exists():
            name, k = d.name.rsplit("_k", 1)
            out.append((name, int(k), d))
    return out


@torch.no_grad()
def batched(fn, data: Data, pos: np.ndarray, batch: int = 512, with_who: bool = False):
    outs = []
    for a in range(0, len(pos), batch):
        x, who = data.batch(pos[a:a + batch])
        y = fn(x, who) if with_who else fn(x)
        outs.append(y if isinstance(y, dict) else {"y": y})
    return {k: torch.cat([o[k].cpu() for o in outs]) for k in outs[0]}


def recon_fn(model, name: str):
    if name == "swap":
        return lambda x, who: image_scores(model(x, who), x)
    return lambda x, who: image_scores(model(x), x)


def latent_fn(model):
    return lambda x: model.encode(x)


# --------------------------------------------------------------------------- reconstruction


def recon_table(models: dict, data: Data, pos: np.ndarray, ks: list[int]) -> pd.DataFrame:
    who = data.person[data.rows[pos]]
    rows = []
    for (name, k), m in models.items():
        r = batched(recon_fn(m, name), data, pos, with_who=True)
        for p in (None, 0, 1):
            sel = np.ones(len(pos), bool) if p is None else who == p
            if not sel.any():
                continue
            row = {"model": name, "k": k, "person": "all" if p is None else PEOPLE[p],
                   "n": int(sel.sum())}
            for key in ("mse", "psnr", "ssim", "sharp"):
                row[key] = float(r[key][torch.from_numpy(sel)].mean())
            rows.append(row)
    df = pd.DataFrame(rows)
    df["order"] = df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    return df.sort_values(["order", "k", "person"]).drop(columns="order").reset_index(drop=True)


def subspace_check(pca: M.PCA, models: dict, data: Data, pos) -> pd.DataFrame:
    from scipy.linalg import subspace_angles

    rows = []
    d = pca.components.shape[0]
    rng = np.random.default_rng(0)
    for (name, k), m in sorted(models.items(), key=lambda t: t[0][1]):
        if name != "linear":
            continue
        U = pca.components[:, :k].cpu().double().numpy()
        D = m.basis().cpu().double().numpy()
        ang = np.degrees(subspace_angles(D, U))[::-1]                  # smallest first
        R = rng.standard_normal((d, k))
        ang_r = np.degrees(subspace_angles(R, U))
        # cos^2 between each PCA direction u_j and the AE's span, and the share of PCA's
        # top-k variance that the AE's subspace holds
        Q = np.linalg.qr(D)[0]
        capt = ((Q.T @ U) ** 2).sum(0)
        lam = pca.eigvals[:k].cpu().double().numpy()
        r_lin = batched(recon_fn(m, "linear"), data, pos, with_who=True)
        r_pca = batched(recon_fn(pca.with_k(k), "pca"), data, pos, with_who=True)
        rows.append({"k": k, "max_angle_deg": float(ang.max()),
                     "median_angle_deg": float(np.median(ang)),
                     "mean_cos2": float(np.mean(np.cos(np.radians(ang)) ** 2)),
                     "angles_deg_first8": [round(float(a), 2) for a in ang[:8]],
                     "angles_deg_last4": [round(float(a), 2) for a in ang[-4:]],
                     "random_mean_cos2": float(np.mean(np.cos(np.radians(ang_r)) ** 2)),
                     "variance_weighted_capture": float((capt * lam).sum() / lam.sum()),
                     "captured_cos2": [round(float(c), 4) for c in capt],
                     "test_mse_linear": float(r_lin["mse"].mean()),
                     "test_mse_pca": float(r_pca["mse"].mean())})
    return pd.DataFrame(rows)


def denoise_table(models: dict, data: Data, pos, sds=(0.1, 0.2)) -> tuple[pd.DataFrame, dict]:
    """Every model sees the same corrupted test images (noise drawn on the CPU per batch from
    a fixed seed); scores are against the clean images."""
    rows, keep = [], {}
    names = [(n, k) for (n, k) in models if n in ("pca", "conv", "dae")]
    for sd in sds:
        acc: dict = {}
        for b, a in enumerate(range(0, len(pos), 512)):
            x, _ = data.batch(pos[a:a + 512])
            xn = corrupt(x, sd, torch.Generator().manual_seed(4321 + b))
            outs = {("noisy input", 0): xn}
            with torch.no_grad():
                for key in names:
                    outs[key] = models[key](xn)
            for key, y in outs.items():
                sc = image_scores(y, x)
                acc.setdefault(key, {m: [] for m in sc})
                for m, v in sc.items():
                    acc[key][m].append(v.cpu())
            if b == 0:
                keep[("clean", 0, sd)] = x[:8].cpu()
                keep[("noisy", 0, sd)] = xn[:8].cpu()
                for key in names:
                    keep[(key[0], key[1], sd)] = outs[key][:8].clamp(0, 1).cpu()
        for (n, k), sc in acc.items():
            rows.append({"model": n, "k": k, "sd": sd,
                         **{m: float(torch.cat(v).mean()) for m, v in sc.items()}})
    return pd.DataFrame(rows), keep


# --------------------------------------------------------------------------- probes


def _features_face(x: torch.Tensor, box, n: int = 12) -> np.ndarray:
    """The face box only, resized to n x n (background excluded)."""
    s = x.shape[-1]
    x0, y0, x1, y1 = (int(round(v * s)) for v in box)
    f = F.interpolate(x[:, :, y0:y1, x0:x1].cpu(), size=(n, n), mode="area")   # CPU: MPS
    # cannot pool to sizes that do not divide the input
    return f.flatten(1).cpu().numpy()


def _logreg(Xtr, ytr, C: float = 1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000,
                                                              class_weight="balanced")
                         ).fit(Xtr, ytr)


def _auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def speaking_probe(models: dict, data: Data, held: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per person: logistic regression from the latent of a training-class image to
    `speaking`; AUC on held-out classes (test, and val + test). Person is not pooled: the two
    have very different speaking rates, so a pooled probe would read identity."""
    rows = []
    tr = data.pos["train"]
    feats = {}
    for (name, k), m in models.items():
        feats[(name, k)] = latent_fn(m)
    feats[("pixels 12x12 face", 0)] = lambda x: torch.from_numpy(_features_face(x, data.face_box))
    for (name, k), fn in feats.items():
        z_tr = batched(fn, data, tr)["y"].numpy()
        zs = {h: batched(fn, data, p)["y"].numpy() for h, p in held.items()}
        for p in (0, 1):
            m_tr = data.person[data.rows[tr]] == p
            y_tr = data.speaking[data.rows[tr]][m_tr]
            if len(np.unique(y_tr)) < 2:
                continue
            clf = _logreg(z_tr[m_tr], y_tr, C=0.1)
            row = {"model": name, "k": k, "person": PEOPLE[p], "train_pos": int(y_tr.sum()),
                   "train_n": int(m_tr.sum())}
            for h, pos in held.items():
                mh = data.person[data.rows[pos]] == p
                yh = data.speaking[data.rows[pos]][mh]
                row[f"auc_{h}"] = _auc(yh, clf.predict_proba(zs[h][mh])[:, 1])
                row[f"pos_{h}"] = int(yh.sum())
                row[f"n_{h}"] = int(mh.sum())
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- swap


def _yunet(path: Path):
    import cv2

    if not path.exists():
        return None
    return cv2.FaceDetectorYN.create(str(path), "", (192, 192), 0.5, 0.3, 50)


def landmarks(det, imgs: torch.Tensor, up: int = 4) -> np.ndarray:
    """Pose and mouth features from YuNet's five landmarks on each image scaled up `up` x:
    yaw (nose left/right of the eye midpoint), pitch (nose below the eye line), roll (eye line
    angle), mouth width, all over the eye distance. NaN where no face is found."""
    import cv2

    out = np.full((len(imgs), 4), np.nan)
    arr = (imgs.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
    for i, im in enumerate(arr):
        big = cv2.resize(np.ascontiguousarray(im[..., ::-1]), None, fx=up, fy=up,
                         interpolation=cv2.INTER_CUBIC)
        det.setInputSize((big.shape[1], big.shape[0]))
        _, f = det.detect(big)
        if f is None or not len(f):
            continue
        f = f[np.argmax(f[:, 14])]
        re, le, no, rm, lm = (f[4:6], f[6:8], f[8:10], f[10:12], f[12:14])
        eye = (re + le) / 2
        iod = float(np.linalg.norm(le - re))
        if iod < 2:
            continue
        ang = math.atan2(le[1] - re[1], le[0] - re[0])
        out[i] = [(no[0] - eye[0]) / iod, (no[1] - eye[1]) / iod, math.degrees(ang),
                  float(np.linalg.norm(lm - rm)) / iod]
    return out


def mouth_feature(x: torch.Tensor, box) -> np.ndarray:
    """Model-free mouth cue: how much darker the mouth region (lower centre of the face box)
    is than the whole face box, on grey levels. An open mouth is darker."""
    s = x.shape[-1]
    x0, y0, x1, y1 = box
    g = x.mean(1)
    fy0, fy1 = int(round(y0 * s)), int(round(y1 * s))
    fx0, fx1 = int(round(x0 * s)), int(round(x1 * s))
    my0, my1 = int(round((y0 + 0.70 * (y1 - y0)) * s)), int(round((y0 + 0.92 * (y1 - y0)) * s))
    mx0, mx1 = int(round((x0 + 0.30 * (x1 - x0)) * s)), int(round((x0 + 0.70 * (x1 - x0)) * s))
    face = g[:, fy0:fy1, fx0:fx1].flatten(1).mean(1)
    mouth = g[:, my0:my1, mx0:mx1].flatten(1).mean(1)
    return (face - mouth).cpu().numpy()


def _corr(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def even_per_person(data: Data, pos: np.ndarray, n_per: int) -> np.ndarray:
    """Up to n_per positions per person, evenly spread (classes and time stay in order)."""
    who = data.person[data.rows[pos]]
    out = []
    for p in (0, 1):
        m = np.flatnonzero(who == p)
        out.append(m if len(m) <= n_per else m[np.linspace(0, len(m) - 1, n_per).astype(int)])
    return pos[np.sort(np.concatenate(out))]


@torch.no_grad()
def swap_eval(model, data: Data, pos: np.ndarray, pca: M.PCA | None, yunet_path: Path,
              n_land: int = 600, n_per: int = 1500) -> tuple[dict, dict]:
    pos = even_per_person(data, pos, n_per)
    who_all = data.person[data.rows[pos]]
    src, rec, swp = [], [], []
    for a in range(0, len(pos), 512):
        x, who = data.batch(pos[a:a + 512])
        z = model.encode(x)
        src.append(x.cpu())
        rec.append(model.decode(z, who).clamp(0, 1).cpu())
        swp.append(model.decode(z, 1 - who).clamp(0, 1).cpu())
    src, rec, swp = torch.cat(src), torch.cat(rec), torch.cat(swp)
    res: dict = {"n_test": int(len(pos))}
    # 1. identity: classifiers trained on real training-class images
    tr = even_per_person(data, data.pos["train"], 2000)
    y_tr = data.person[data.rows[tr]]
    x_tr = batched(lambda x: x, data, tr)["y"]
    box = data.face_box
    feat_sets = {"face_pixels": lambda t: _features_face(t, box)}
    if pca is not None:
        p64 = pca.with_k(min(64, pca.components.shape[1])).cpu()
        feat_sets["pca64_whole_crop"] = lambda t: p64.encode(t.cpu()).numpy()
    for fname, fe in feat_sets.items():
        clf = _logreg(fe(x_tr), y_tr, C=0.1)
        d = {"real_test_acc": float((clf.predict(fe(src)) == who_all).mean())}
        for p in (0, 1):
            m = who_all == p
            tag = f"{PEOPLE[p]}_to_{PEOPLE[1 - p]}"
            d[f"{tag}: swap judged {PEOPLE[1 - p]}"] = float((clf.predict(fe(swp[m])) == 1 - p).mean())
            d[f"{tag}: own reconstruction judged {PEOPLE[p]}"] = float(
                (clf.predict(fe(rec[m])) == p).mean())
        res[f"identity_{fname}"] = d
    # 2. nearest neighbours in PCA space (whole crop)
    if pca is not None:
        p64 = pca.with_k(min(64, pca.components.shape[1])).to(data.device)
        ztr = p64.encode(x_tr.to(data.device))
        zs = p64.encode(swp.to(data.device))
        dmin = []
        for p in (0, 1):
            ref = ztr[torch.from_numpy(y_tr == p).to(data.device)]
            dd = torch.cat([torch.cdist(zs[a:a + 1024], ref).min(1).values
                            for a in range(0, len(zs), 1024)])
            dmin.append(dd.cpu().numpy())
        dmin = np.stack(dmin, 1)                                  # (n, 2): to brady, to watson
        nn = {}
        for p in (0, 1):
            m = who_all == p
            nn[f"{PEOPLE[p]}_to_{PEOPLE[1 - p]}: swap nearer to {PEOPLE[1 - p]}"] = float(
                (dmin[m, 1 - p] < dmin[m, p]).mean())
        res["nearest_neighbour_pca64"] = nn
    # 3. pose and mouth kept: correlations source vs swap (ceiling: vs own reconstruction;
    #    null: vs the swap of another frame of the same person)
    rng = np.random.default_rng(0)
    kept = {}
    mf_s, mf_r, mf_w = (mouth_feature(t, box) for t in (src, rec, swp))
    det = _yunet(yunet_path)
    for p in (0, 1):
        m = np.flatnonzero(who_all == p)
        tag = f"{PEOPLE[p]}_to_{PEOPLE[1 - p]}"
        shuf = rng.permutation(m)
        kept[tag] = {"mouth_darkness_r": {"swap": _corr(mf_s[m], mf_w[m]),
                                          "own_recon": _corr(mf_s[m], mf_r[m]),
                                          "null_shuffled": _corr(mf_s[m], mf_w[shuf])}}
        if det is not None:
            sub = m[np.linspace(0, len(m) - 1, min(n_land, len(m))).astype(int)]
            ls, lr, lw = (landmarks(det, t[sub]) for t in (src, rec, swp))
            perm = rng.permutation(len(sub))
            for j, nm in enumerate(("yaw", "pitch", "roll", "mouth_width")):
                kept[tag][f"{nm}_r"] = {"swap": _corr(ls[:, j], lw[:, j]),
                                        "own_recon": _corr(ls[:, j], lr[:, j]),
                                        "null_shuffled": _corr(ls[:, j], lw[perm, j])}
            kept[tag]["landmarks_found"] = {
                "source": float(np.isfinite(ls[:, 0]).mean()),
                "swap": float(np.isfinite(lw[:, 0]).mean()), "n": int(len(sub))}
    res["kept_source"] = kept
    if det is None:
        res["kept_source_note"] = "YuNet model not found: landmark correlations skipped"
    # 4. how much of the person the shared code carries
    z_tr = batched(lambda x: model.encode(x), data, tr)["y"].numpy()
    z_te = torch.cat([model.encode(src[a:a + 512].to(data.device)).cpu()
                      for a in range(0, len(src), 512)]).numpy()
    clf = _logreg(z_tr, y_tr, C=0.1)
    res["person_from_code_auc"] = _auc(who_all, clf.predict_proba(z_te)[:, 1])
    res["mse_own_decoder"] = float((rec - src).pow(2).mean())
    pics = {"src": src, "rec": rec, "swp": swp, "who": who_all,
            "class": data.class_id[data.rows[pos]]}
    return res, pics


# --------------------------------------------------------------------------- figures


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "legend.frameon": False,
                         "savefig.dpi": 200, "savefig.bbox": "tight"})
    return plt


def fig_recon_vs_k(df: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    d = df[df["person"] == "all"]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for name in MODEL_ORDER:
        g = d[d["model"] == name].sort_values("k")
        if not len(g):
            continue
        ls = (0, (4, 3)) if name == "pca" else "-"
        ax.plot(g["k"], g["mse"], ls=ls, lw=2, marker="o", ms=5, color=COLOR[name],
                label=LABEL[name], zorder=3 if name == "pca" else 2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ks = sorted(d["k"].unique())
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("latent size k")
    ax.set_ylabel("test MSE per pixel (0-1 scale, log)")
    ax.set_title("Reconstruction error on held-out classes", loc="left", color=INK)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(path)
    plt.close(fig)


def fig_subspace(sub: pd.DataFrame, path: Path) -> None:
    """cos^2 between PCA direction j and the linear AE's span, against j, one line per k."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    rows = sub.sort_values("k").to_dict(orient="records")
    for i, r in enumerate(rows):
        c = BLUES[min(i, len(BLUES) - 1)] if len(rows) > 1 else BLUES[-1]
        cap = r["captured_cos2"]
        ax.plot(range(1, len(cap) + 1), cap, color=c, lw=2, label=f"k={r['k']}")
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("PCA component j")
    ax.set_ylabel("cos² of u_j with the linear AE's span")
    ax.set_title("A linear autoencoder spans PCA's subspace", loc="left", color=INK)
    ax.legend(fontsize=7, loc="lower left")
    fig.savefig(path)
    plt.close(fig)


def fig_learning_curves(runs: Path, path: Path) -> None:
    plt = _plt()
    logs: dict[str, list] = {}
    for d in sorted(runs.iterdir()):
        f = d / "log.jsonl"
        if d.name == "pca" or not f.exists() or "_k" not in d.name:
            continue
        name, k = d.name.rsplit("_k", 1)
        rows = [json.loads(s) for s in f.read_text().splitlines() if s.strip()]
        logs.setdefault(name, []).append((int(k), pd.DataFrame(rows)))
    names = [m for m in MODEL_ORDER if m in logs]
    if not names:
        return
    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names), 2.6), squeeze=False)
    for ax, name in zip(axes[0], names):
        runs_k = sorted(logs[name])
        for i, (k, g) in enumerate(runs_k):
            c = BLUES[min(i, len(BLUES) - 1)] if len(runs_k) > 1 else BLUES[-1]
            ax.plot(g["epoch"], g["val_loss"], color=c, lw=2, label=f"k={k}")
            ax.plot(g["epoch"], g["train_loss"], color=c, lw=1, ls=(0, (2, 2)))
        ax.set_yscale("log")
        ax.set_title(LABEL[name].split(" (")[0], loc="left", fontsize=9, color=INK)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=6)
    axes[0][0].set_ylabel("loss (solid: validation, dashed: train)")
    fig.savefig(path)
    plt.close(fig)


def _img(t: torch.Tensor) -> np.ndarray:
    return t.clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def fig_grid(rows: list[list[torch.Tensor]], col_titles: list[str], path: Path,
             row_titles: list[str] | None = None, cell: float = 0.9) -> None:
    plt = _plt()
    nr, nc = len(rows), len(rows[0])
    fig, axes = plt.subplots(nr, nc, figsize=(cell * nc, cell * nr + 0.3), squeeze=False)
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            ax = axes[i][j]
            ax.imshow(_img(t), interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(col_titles[j], fontsize=6, color=INK)
            if j == 0 and row_titles:
                ax.set_ylabel(row_titles[i], fontsize=6, color=INK)
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    fig.savefig(path)
    plt.close(fig)


def pick_examples(data: Data, pos: np.ndarray, n_per: int = 3) -> np.ndarray:
    """n_per test images per person, spread over classes and time (fixed)."""
    out = []
    who = data.person[data.rows[pos]]
    for p in (0, 1):
        m = np.flatnonzero(who == p)
        if len(m):
            out.extend(m[np.linspace(0, len(m) - 1, n_per + 2).astype(int)[1:-1]])
    return np.array(out, int)


@torch.no_grad()
def traversal(model, name: str, data: Data, k: int, out: Path, n_dims: int = 6, steps: int = 7,
              span: float = 2.0, n_fit: int = 2000) -> Path | None:
    """Latent traversal: start from the mean code of the training images, move one code
    dimension at a time from -span to +span of its spread (sd over training images), decode.
    Rows: the dimensions with the largest spread (PCA: the first components). For the
    two-decoder model every row is drawn twice, once by each decoder, from the same codes: the
    same direction should mean the same change of pose or expression for both people."""
    pos = even_per_person(data, data.pos["train"], n_fit // 2)
    if name == "swap":
        z = batched(lambda x: model.encode(x), data, pos)["y"]
    else:
        z = batched(lambda x: model.encode(x), data, pos)["y"]
    mu, sd = z.mean(0), z.std(0)
    dims = torch.argsort(sd, descending=True)[:min(n_dims, len(sd))]
    if name == "pca":
        dims = torch.arange(min(n_dims, len(sd)))
    t = torch.linspace(-span, span, steps)
    rows, titles = [], []
    for d in dims.tolist():
        codes = mu.repeat(steps, 1)
        codes[:, d] = mu[d] + t * sd[d]
        codes = codes.to(data.device)
        if name == "swap":
            for p in (0, 1):
                rows.append(list(model.decode(codes, p).clamp(0, 1).cpu()))
                titles.append(f"z{d} ({PEOPLE[p]} decoder)")
        else:
            y = model.decode(codes) if name != "pca" else model.decode(codes, (3, data.size, data.size))
            rows.append(list(y.clamp(0, 1).cpu()))
            titles.append(f"z{d}")
    path = out / f"traversal_{name}_k{k}.png"
    fig_grid(rows, [f"{v:+.1f} sd" for v in t.tolist()], path, row_titles=titles)
    return path


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=EVAL)
    ap.add_argument("--split", default="test", help="held-out split for the tables")
    ap.add_argument("--limit", type=int, default=0, help="fewer images (a quick check)")
    ap.add_argument("--grid-k", type=int, default=64, help="k shown in the image grids")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--yunet", type=Path, default=YUNET)
    ap.add_argument("--no-probe", action="store_true")
    a = ap.parse_args(argv)
    device = pick_device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    data = Data(a.data, device, a.limit, 0, splits=("train", "val", "test"))
    data.images = None                       # everything needed is on the device now
    pos = data.pos[a.split]
    found = find_runs(a.runs)
    if not found:
        raise SystemExit(f"no runs under {a.runs}")
    models: dict = {}
    pca = None
    ks_all = sorted({k for _, k, _ in found if k} | set(KS))
    for name, k, d in found:
        got = load_run(d, device)
        if got is None:
            continue
        m, _ = got
        if name == "pca":
            pca = m
            for kk in sorted(set(ks_all) | {256, 512}):       # every k the fit stored
                if kk <= m.components.shape[1]:
                    models[("pca", kk)] = m.with_k(kk)
        else:
            models[(name, k)] = m
    print(f"{len(models)} model/k pairs; {len(pos)} {a.split} images on {device}", flush=True)
    summary: dict = {"split": a.split, "n": int(len(pos))}

    # reconstruction table + error-vs-k figure
    tab = recon_table(models, data, pos, ks_all)
    tab.to_csv(a.out / "recon_table.csv", index=False)
    print(tab[tab["person"] == "all"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    fig_recon_vs_k(tab, a.out / "recon_vs_k.png")
    fig_learning_curves(a.runs, a.out / "learning_curves.png")

    # PCA against the linear autoencoder
    if pca is not None and any(n == "linear" for n, _ in models):
        sub = subspace_check(pca, models, data, pos)
        sub.to_csv(a.out / "pca_vs_linear.csv", index=False)
        fig_subspace(sub, a.out / "pca_vs_linear.png")
        print(sub[["k", "mean_cos2", "variance_weighted_capture", "median_angle_deg",
                   "max_angle_deg", "random_mean_cos2", "test_mse_linear",
                   "test_mse_pca"]].to_string(index=False))
        summary["pca_vs_linear"] = sub.to_dict(orient="records")

    # denoising
    if any(n == "dae" for n, _ in models):
        dn, keep = denoise_table(models, data, pos)
        dn.to_csv(a.out / "denoise.csv", index=False)
        print(dn.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        kk = a.grid_k if ("dae", a.grid_k) in models else max(k for n, k in models if n == "dae")
        cols = [("clean", 0), ("noisy", 0), ("pca", kk), ("conv", kk), ("dae", kk)]
        cols = [c for c in cols if (c[0], c[1], 0.1) in keep]
        rows = [[keep[(n, k, 0.1)][i] for n, k in cols] for i in range(min(4, len(keep[("clean", 0, 0.1)])))]
        fig_grid(rows, [f"{n}" + (f" k={k}" if k else "") for n, k in cols], a.out / "denoise_grid.png")

    # reconstruction grid at one k
    ex = pick_examples(data, pos)
    if len(ex):
        xs, who = data.batch(pos[ex])
        cols, titles = [xs.cpu()], ["original"]
        for name in MODEL_ORDER:
            key = (name, a.grid_k)
            if key not in models:
                continue
            with torch.no_grad():
                y = models[key](xs, who) if name == "swap" else models[key](xs)
            cols.append(y.clamp(0, 1).cpu())
            titles.append(f"{name} k={a.grid_k}")
        fig_grid([[c[i] for c in cols] for i in range(len(ex))], titles, a.out / "recon_grid.png")

    # eigenfaces
    if pca is not None:
        s = data.size
        comps = [pca.mean.reshape(3, s, s).cpu()]
        for j in range(15):
            v = pca.components[:, j].reshape(3, s, s).cpu()
            comps.append(0.5 + 0.5 * v / v.abs().max())
        fig_grid([comps[:8], comps[8:16]], ["mean"] + [f"PC {j + 1}" for j in range(7)],
                 a.out / "eigenfaces.png")

    # two-decoder model
    for (name, k), m in models.items():
        if name != "swap":
            continue
        res, pics = swap_eval(m, data, pos, pca, a.yunet)
        summary[f"swap_k{k}"] = res
        print(json.dumps(res, indent=1))
        rows, rt = [], []
        for p in (0, 1):
            idx = np.flatnonzero(pics["who"] == p)
            idx = idx[np.linspace(0, len(idx) - 1, 8).astype(int)[1:-1]] if len(idx) >= 8 else idx
            for i in idx:
                rows.append([pics["src"][i], pics["rec"][i], pics["swp"][i]])
                rt.append(f"{PEOPLE[p]}")
        fig_grid(rows, ["source", "own decoder", "other decoder (swap)"], a.out / f"swap_grid_k{k}.png",
                 row_titles=rt)
    if any(n == "swap" for n, _ in models):
        (a.out / "swap.json").write_text(json.dumps(
            {k: v for k, v in summary.items() if k.startswith("swap_")}, indent=1))

    # VAE: samples and an interpolation between the two people
    vks = sorted(k for n, k in models if n == "vae")
    if vks:
        k = 32 if 32 in vks else vks[-1]
        m = models[("vae", k)]
        g = torch.Generator().manual_seed(0)
        with torch.no_grad():
            z = torch.randn(16, k, generator=g).to(device)
            smp = m.decode(z).cpu()
            fig_grid([list(smp[:8]), list(smp[8:])], [f"z ~ N(0, I), k={k}"] + [""] * 7,
                     a.out / "vae_samples.png")
            if len(ex) >= 4:
                xa, _ = data.batch(pos[ex[:1]])
                xb, _ = data.batch(pos[ex[-1:]])
                za, zb = m.encode(xa), m.encode(xb)
                t = torch.linspace(0, 1, 8, device=device)[:, None]
                inter = m.decode(za * (1 - t) + zb * t).cpu()
                fig_grid([list(inter)], [f"t={v:.2f}" for v in t[:, 0].tolist()],
                         a.out / "vae_interp.png")

    # latent traversals: PCA, the VAE and the two-decoder model at the grid size (or nearest)
    for name in ("pca", "vae", "swap"):
        ks = sorted(k for n, k in models if n == name)
        if not ks:
            continue
        k = min(ks, key=lambda v: abs(v - a.grid_k))
        traversal(models[(name, k)], name, data, k, a.out)

    # speaking probe
    if not a.no_probe:
        held = {"test": data.pos["test"],
                "heldout": np.concatenate([data.pos["val"], data.pos["test"]])}
        pr = speaking_probe(models, data, held)
        pr.to_csv(a.out / "speaking_probe.csv", index=False)
        print(pr.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
