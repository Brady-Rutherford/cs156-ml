"""The two picture figures. They need the private data, so they are made once on the Mac and kept as
PNGs: my own face from held-out classes through every face model, and a frame of the final video
with the professor's tiles pixelated (his face is not shown in this repository)."""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figures.palette import CHROME, INK2  # noqa: E402
P = HERE.parent / "private"


def face_ladder():
    import torch
    from faces.ae import evaluate as E
    plt.rcParams.update({**CHROME, "figure.facecolor": "white", "savefig.facecolor": "white"})
    z = np.load(P / "faces/ae_data/stage96.npz", allow_pickle=True)
    im, who, sp, cl, sh = z["images"], z["person"], z["split"], z["class_id"], z["sharp_face"]
    tr, te = np.flatnonzero(sp == 0), np.flatnonzero((sp == 2) & (who == 0))
    pick = []
    for c in np.unique(cl[te])[:8]:                                # the sharpest frame of each held-out class
        ix = te[cl[te] == c]
        pick.append(ix[np.argsort(-sh[ix])[len(ix) // 10]])
    pick = np.array(pick[:4])
    X = im[pick].astype(np.float32) / 255
    mean = np.mean([im[i].astype(np.float32) / 255 for i in tr[::7]], 0)
    cols = [("real", X), ("average\nface", np.repeat(mean[None], len(X), 0))]
    runs = {(m, k): d for m, k, d in E.find_runs(P / "faces/ae_out/runs_stage")}
    print(sorted(runs)[:30])
    want = [("pca", 16, "PCA\n16"), ("pca", 64, "PCA\n64"), ("pca", 128, "PCA\n128"), ("pca", 512, "PCA\n512"), ("conv", 256, "conv net\n256"), ("dae", 256, "denoising\n256")]
    for m, k, name in want:
        key = next((q for q in runs if q[0] == m and (q[1] == k or m == "pca")), None)
        model, _ = E.load_run(runs[key], "cpu")
        with torch.no_grad():
            x = torch.from_numpy(X).permute(0, 3, 1, 2)
            if m == "pca":
                mu, V = model.mean.reshape(-1), model.components if hasattr(model, "components") else model.V
                V = V if V.shape[0] < V.shape[1] else V.T
                f = x.reshape(len(x), -1) - mu
                r = (f @ V[:k].T @ V[:k] + mu).reshape(x.shape)
            else:
                r = model(x, torch.zeros(len(x), dtype=torch.long)) if m == "swap" else model(x)
                r = r[0] if isinstance(r, (tuple, list)) else r
        cols.append((name, r.clamp(0, 1).permute(0, 2, 3, 1).numpy()))
    fig, ax = plt.subplots(len(X), len(cols), figsize=(8.8, 8.8 / len(cols) * len(X) + 0.45))
    for j, (n, A) in enumerate(cols):
        for i in range(len(X)):
            ax[i, j].imshow(A[i], interpolation="lanczos")
            ax[i, j].axis("off")
        ax[0, j].set_title(n, fontsize=9, loc="center", color=INK2, fontweight="normal")
    fig.subplots_adjust(0, 0, 1, 0.85, 0.03, 0.03)
    fig.savefig(HERE / "face_ladder.png", dpi=170)


def video_still(t=388.0):
    cap = cv2.VideoCapture(str(P / "talk/video/AIGEN_debate_final.mp4"))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    for x, y, w, h, n in ((3, 51, 196, 157, 9), (1179, 664, 404, 400, 13)):      # the professor's two tiles
        tile = f[y:y + h, x:x + w]
        f[y:y + h, x:x + w] = cv2.resize(cv2.resize(tile, (n, max(1, n * h // w)), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_NEAREST)
        cv2.putText(f, "Watson-GPT", (x + 8, y + h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45 if w < 300 else 0.8, (255, 255, 255), 1 if w < 300 else 2, cv2.LINE_AA)
    f[2:44, 192:700] = f[20, 900]                                  # the working title of the class
    cv2.imwrite(str(HERE / "video_still.png"), cv2.resize(f, (1600, 900), interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    face_ladder()
    video_still()
