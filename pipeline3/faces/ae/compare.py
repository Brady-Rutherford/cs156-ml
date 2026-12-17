"""What resolution buys: the same held-out main-stage faces through models of each resolution.

    ../.venv/bin/python -m faces.ae.compare                    # after the stage runs are pulled

Every held-out frame of the 96 px stage cache (test split: brady's held-out classes; watson's
held-out time blocks of his one session) is shown and scored at 96 px:

    bicubic from 48     the frame shrunk to 48 px and enlarged again: all a 48 px model could hold
    strip48:<spec>      the 48 px ladder trained on strip tiles (input: the frame shrunk to 48)
    stage48:<spec>      the same architecture trained on main-stage frames shrunk to 48
    stage96:<spec>      trained on the 96 px main-stage frames (conv, the sharper loss, PCA)

48 px outputs are enlarged bicubically to 96 for display and scoring. Scores: PSNR, SSIM and
`sharp` (gradient energy over the original's: 1 = as much fine contrast as the original).
Writes private/faces/ae_out/compare/: compare_table.csv and compare_grid.png (faces: private).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from .evaluate import PEOPLE, fig_grid, image_scores, load_run
from .models import to_float

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "private" / "faces" / "ae_out"
DEFAULT = ("strip48:conv_k128,stage48:conv_k128,stage96:conv_k128,stage96:sharp_k128,"
           "stage96:pca_k128,stage96:pca_k512")
RUN_DIRS = {"strip48": OUT / "runs", "stage48": OUT / "runs_stage48", "stage96": OUT / "runs_stage"}


def resize(x: np.ndarray, size: int) -> np.ndarray:
    interp = cv2.INTER_AREA if x.shape[1] > size else cv2.INTER_CUBIC
    return np.stack([cv2.resize(f, (size, size), interpolation=interp) for f in x])


def model_fn(spec: str, run_dirs: dict = RUN_DIRS, device="cpu"):
    """'stage96:conv_k128' -> (size, f: float (N, s, s, 3) in [0, 1] -> same), or None."""
    where, _, run = spec.partition(":")
    name, _, k = run.rpartition("_k")
    d = Path(run_dirs[where]) / ("pca" if name == "pca" else run)
    got = load_run(d, torch.device(device))
    if got is None:
        return None
    m = got[0].with_k(int(k)) if name == "pca" else got[0]
    size = int(round((m.mean.numel() / 3) ** 0.5)) if name == "pca" else \
        int(torch.load(d / "best.pt", map_location="cpu", weights_only=False)["size"])

    def f(x):
        out = []
        with torch.no_grad():
            for a in range(0, len(x), 256):
                t = to_float(np.ascontiguousarray(x[a:a + 256])).to(device)
                y = m(t, torch.zeros(len(t), dtype=torch.long)) if name == "swap" else m(t)
                out.append(y.reshape(len(t), 3, size, size).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(out)
    return size, f


def compare(frames: np.ndarray, fns: dict[str, tuple[int, object]]) -> dict[str, np.ndarray]:
    """frames: float (N, S, S, 3) originals. fns: label -> (model size, f). Returns label ->
    float (N, S, S, 3) outputs at S (the bicubic-from-48 reference included)."""
    s = frames.shape[1]
    out = {"bicubic from 48": resize(resize(frames, 48), s)}
    for label, (size, f) in fns.items():
        y = f(resize(frames, size).clip(0, 1).astype(np.float32))
        out[label] = resize(y, s) if size != s else y
    return out


def scores(frames: np.ndarray, outs: dict[str, np.ndarray]) -> dict[str, dict]:
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
    res = {}
    for label, y in outs.items():
        sc = image_scores(torch.from_numpy(np.clip(y, 0, 1)).permute(0, 3, 1, 2).float(), x)
        res[label] = {k: v.numpy() for k, v in sc.items()}
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", type=Path, default=OUT.parent / "ae_data" / "stage96.npz")
    ap.add_argument("--models", default=DEFAULT)
    ap.add_argument("--out", type=Path, default=OUT / "compare")
    ap.add_argument("--per-person", type=int, default=3, help="rows of the grid per person")
    a = ap.parse_args(argv)
    z = np.load(a.stage)
    meta = json.loads(str(z["meta"]))
    test = np.flatnonzero(z["split"] == meta["splits"].index("test"))
    frames = z["images"][test].astype(np.float32) / 255
    who = z["person"][test]
    fns = {}
    for spec in [s for s in a.models.split(",") if s]:
        got = model_fn(spec)
        if got is None:
            print(f"{spec}: no weights yet; skipped", flush=True)
            continue
        fns[spec] = got
    outs = compare(frames, fns)
    sc = scores(frames, outs)
    rows = []
    for label, d in sc.items():
        for p in (None, 0, 1):
            m = np.ones(len(who), bool) if p is None else who == p
            if m.any():
                rows.append({"model": label, "person": "all" if p is None else PEOPLE[p], "n": int(m.sum()),
                             **{k: float(v[m].mean()) for k, v in d.items()}})
    a.out.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame(rows)
    tab["note"] = np.where(tab["person"] == "watson", "same session as his training frames", "held-out classes")
    tab.to_csv(a.out / "compare_table.csv", index=False)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    pick = []
    for p in (0, 1):
        idx = np.flatnonzero(who == p)
        if len(idx):
            pick += list(idx[np.linspace(0, len(idx) - 1, a.per_person + 2).astype(int)[1:-1]])
    labels = ["original 96"] + list(outs)
    grid = [[torch.from_numpy(frames[i]).permute(2, 0, 1)] +
            [torch.from_numpy(np.clip(outs[k][i], 0, 1)).permute(2, 0, 1) for k in outs] for i in pick]
    fig_grid(grid, labels, a.out / "compare_grid.png", row_titles=[PEOPLE[who[i]] for i in pick], cell=1.1)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
