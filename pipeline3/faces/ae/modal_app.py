"""Run the face-autoencoder ladder on a small Modal GPU. Start from `pipeline3/`.

    modal run faces/ae/modal_app.py::upload                  # the cached .npz (+ public YuNet)
    modal run faces/ae/modal_app.py::smoke                   # 2 short epochs: speed, memory
    modal run --detach faces/ae/modal_app.py::ladder         # PCA + 5 models x 5 sizes (resumes)
    modal run --detach faces/ae/modal_app.py::swap           # the two-decoder model (resumes)
    modal run faces/ae/modal_app.py::evaluate                # tables and figures, on the volume
    modal volume get p3-faces-ae eval private/faces/ae_out/  # figures show faces: private only
    modal volume rm p3-faces-ae -r /                         # when finished

What goes up: `private/faces/ae_data/faces48.npz` only (48 x 48 crops of the two people,
person / class / split / speaking per image) and the public YuNet face-detector file used for
the landmark check. No JPEG, index, file name, flagged list or other person's crop leaves the
Mac. The volume also holds the checkpoints and the evaluation; delete it at the end.

FACES_GPU picks the card (default T4; L4 is about twice as fast for a little more per hour).
Modal can interrupt a job: every run saves its state each epoch (`last.pt`), the volume is
committed at most every 2 minutes and at the end of each run, and a retry continues.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

GPU = os.environ.get("FACES_GPU", "T4")
VOL = "/vol"
vol = modal.Volume.from_name("p3-faces-ae", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.14.1", "numpy==2.5.3", "scipy==1.18.1", "scikit-learn==1.9.0",
                    "pandas==3.0.5", "matplotlib==3.11.1", "opencv-python-headless==5.0.0.93")
    .env({"MPLBACKEND": "Agg"})
    .add_local_python_source("faces")
)
app = modal.App("p3-faces-ae", image=image)
common = dict(gpu=GPU, volumes={VOL: vol}, retries=modal.Retries(max_retries=3, initial_delay=10.0))
DATA = f"{VOL}/data/faces48.npz"
YUNET = f"{VOL}/models/face_detection_yunet_2023mar.onnx"


def _committer(every_s: float = 120.0):
    last = [time.time()]

    def commit():
        if time.time() - last[0] >= every_s:
            vol.commit()
            last[0] = time.time()
    return commit


def _train(argv: list[str]) -> list[dict]:
    import argparse

    from faces.ae import train

    ap = argparse.ArgumentParser()
    train.add_args(ap)
    a = ap.parse_args(["--data", DATA, "--out", f"{VOL}/runs", *argv])
    device = train.pick_device(a.device)
    data = train.Data(a.data, device, a.limit, a.seed)
    commit = _committer()
    out = []
    for c in train.configs(a):
        c.face_box = data.face_box
        out.append(train.run(c, data, on_checkpoint=commit))
        vol.commit()
    return out


@app.function(timeout=10 * 60 * 60, **common)
def train_remote(argv: list[str]) -> list[dict]:
    return _train(argv)


@app.function(timeout=30 * 60, **common)
def smoke_remote() -> dict:
    """Two epochs of the conv AE (k=64) and the two-decoder model on 4,000 images."""
    import shutil

    t0 = time.time()
    res = _train(["--models", "conv,swap", "--ks", "64", "--limit", "4000", "--epochs", "2",
                  "--out", f"{VOL}/smoke"])
    logs = {}
    for name in ("conv_k64", "swap_k64"):
        f = Path(VOL) / "smoke" / name / "log.jsonl"
        logs[name] = [json.loads(s) for s in f.read_text().splitlines()] if f.exists() else []
    shutil.rmtree(Path(VOL) / "smoke", ignore_errors=True)
    vol.commit()
    import torch
    return {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "wall_s": round(time.time() - t0, 1), "runs": res, "logs": logs}


@app.function(timeout=3 * 60 * 60, **common)
def evaluate_remote(argv: list[str]) -> str:
    from faces.ae import evaluate

    yunet = YUNET if Path(YUNET).exists() else f"{VOL}/models/missing.onnx"
    evaluate.main(["--runs", f"{VOL}/runs", "--data", DATA, "--out", f"{VOL}/eval",
                   "--yunet", yunet, *argv])
    vol.commit()
    return "\n".join(sorted(p.name for p in (Path(VOL) / "eval").iterdir()))


@app.local_entrypoint()
def upload(data: str = "private/faces/ae_data/faces48.npz",
           yunet: str = "private/models/face_detection_yunet_2023mar.onnx"):
    """Put the cached arrays (and the public detector model) on the volume."""
    src = Path(data)
    assert src.suffix == ".npz" and src.exists(), "build it first: python -m faces.ae.dataset"
    with vol.batch_upload(force=True) as up:
        up.put_file(str(src), "/data/faces48.npz")
        if Path(yunet).exists():
            up.put_file(yunet, f"/models/{Path(yunet).name}")
    print(f"uploaded {src.stat().st_size / 1e6:.0f} MB to data/faces48.npz")


@app.local_entrypoint()
def smoke():
    print(json.dumps(smoke_remote.remote(), indent=1, default=str))


@app.local_entrypoint()
def ladder(models: str = "pca,linear,dense,conv,dae,vae", ks: str = "8,16,32,64,128",
           extra: str = ""):
    """The comparison ladder. `--extra "--epochs 30"` passes options to faces.ae.train."""
    print(json.dumps(train_remote.remote(["--models", models, "--ks", ks, *extra.split()]),
                     indent=1, default=str))


@app.local_entrypoint()
def swap(ks: str = "128", extra: str = ""):
    """The two-decoder model. `--extra "--adv 0.1 --out /vol/runs_adv"` for an ablation."""
    print(json.dumps(train_remote.remote(["--models", "swap", "--ks", ks, *extra.split()]),
                     indent=1, default=str))


@app.local_entrypoint()
def evaluate(extra: str = ""):
    print(evaluate_remote.remote(extra.split()))
