"""Training on invented images: learning, logs, resume, PCA = linear AE, the swap, and a smoke
run of the whole ladder through the evaluator."""

import json

import numpy as np
import pytest
import torch
from synth import blob_dataset, blob_images, write_npz
from scipy.linalg import subspace_angles

from faces.ae import evaluate as E
from faces.ae import models as M
from faces.ae import train as T

SMALL = dict(ch=(8, 16), hidden=(32, 16), batch=64, device="cpu")


def _load(run_dir, size=16):
    st = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    c = st["cfg"]
    m = M.build(c["model"], c["k"], size, tuple(c["ch"]), None, tuple(c["hidden"]), c["in_norm"])
    m.load_state_dict(st["model"])
    return m.eval()


def test_training_reduces_loss_and_logs(blobs, tmp_path):
    cfg = T.Cfg(model="conv", k=8, data=str(blobs), out=str(tmp_path), epochs=4, lr=3e-3, **SMALL)
    res = T.run(cfg, verbose=False)
    d = tmp_path / "conv_k8"
    rows = [json.loads(s) for s in (d / "log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2, 3, 4]
    assert {"train_loss", "val_loss", "val_mse", "lr", "sec"} <= set(rows[0])
    assert rows[-1]["val_loss"] < 0.75 * rows[0]["val_loss"]
    assert rows[-1]["train_loss"] < rows[0]["train_loss"]
    assert (d / "best.pt").exists() and (d / "done.json").exists() and not (d / "last.pt").exists()
    assert res["epochs"] == 4
    assert T.run(cfg, verbose=False)["epochs"] == 4            # finished: skipped, not retrained


@pytest.mark.parametrize("model", ["dae", "swap"])
def test_resume_matches_uninterrupted(blobs, tmp_path, model):
    kw = dict(model=model, k=4, data=str(blobs), epochs=3, lr=3e-3, keep_last=True, **SMALL)
    T.run(T.Cfg(out=str(tmp_path / "a"), **kw), verbose=False)
    # stopped after the first epoch by the time guard, then run again with the same command
    r1 = T.run(T.Cfg(out=str(tmp_path / "b"), max_minutes=1e-9, **kw), verbose=False)
    assert "stopped" in r1 and (tmp_path / "b" / f"{model}_k4" / "last.pt").exists()
    T.run(T.Cfg(out=str(tmp_path / "b"), **kw), verbose=False)
    name = f"{model}_k4"
    la = [json.loads(s) for s in (tmp_path / "a" / name / "log.jsonl").read_text().splitlines()]
    lb = [json.loads(s) for s in (tmp_path / "b" / name / "log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in lb] == [1, 2, 3]
    for ra, rb in zip(la, lb):
        assert ra["train_loss"] == pytest.approx(rb["train_loss"], rel=1e-5)
        assert ra["val_loss"] == pytest.approx(rb["val_loss"], rel=1e-5)
    sa = torch.load(tmp_path / "a" / name / "last.pt", weights_only=False)["model"]
    sb = torch.load(tmp_path / "b" / name / "last.pt", weights_only=False)["model"]
    for key in sa:
        assert torch.allclose(sa[key], sb[key], atol=1e-6), key


def test_resume_refuses_another_architecture(blobs, tmp_path):
    kw = dict(model="conv", k=4, data=str(blobs), out=str(tmp_path), epochs=2, keep_last=True)
    T.run(T.Cfg(max_minutes=1e-9, **kw, **SMALL), verbose=False)
    other = dict(SMALL, ch=(8, 8))
    with pytest.raises(SystemExit):
        T.run(T.Cfg(**kw, **other), verbose=False)


def test_linear_autoencoder_spans_pca_subspace(tmp_path):
    """Rank-4 images plus a little noise: the linear AE's decoder columns and PCA's top 4
    components span (nearly) the same subspace, and both find the planted one."""
    rng = np.random.default_rng(0)
    d, n = 3 * 8 * 8, 2000
    U = np.linalg.qr(rng.standard_normal((d, 4)))[0]
    X = 0.5 + (rng.standard_normal((n, 4)) * [2.0, 1.5, 1.2, 1.0]) @ U.T + rng.normal(0, 0.003, (n, d))
    imgs = (np.clip(X, 0, 1).reshape(n, 3, 8, 8).transpose(0, 2, 3, 1) * 255).round().astype(np.uint8)
    cls = np.repeat(np.arange(6), n // 6 + 1)[:n]
    split = np.select([cls <= 3, cls == 4], [0, 1], 2)
    npz = write_npz(tmp_path / "lowrank.npz", imgs, np.tile([0, 1], n // 2), cls, split)
    T.run(T.Cfg(model="linear", k=4, data=str(npz), out=str(tmp_path), epochs=40, lr=5e-3,
                batch=64, device="cpu"), verbose=False)
    T.run(T.Cfg(model="pca", k=4, k_max=4, data=str(npz), out=str(tmp_path), device="cpu"),
          verbose=False)
    st = torch.load(tmp_path / "linear_k4" / "best.pt", weights_only=False)
    lin = M.build("linear", 4, 8)
    lin.load_state_dict(st["model"])
    ps = torch.load(tmp_path / "pca" / "pca.pt", weights_only=False)
    pca = M.PCA(d, 4)
    pca.load_state_dict(ps["model"])
    Up = pca.components.double().numpy()
    assert np.degrees(subspace_angles(Up, U)).max() < 8                       # PCA finds it
    ang = np.degrees(subspace_angles(lin.basis().double().numpy(), Up))
    assert ang.max() < 10 and np.median(ang) < 3, ang                         # AE spans it too
    x = M.to_float(imgs[split == 2])
    with torch.no_grad():
        e_lin = float((lin(x) - x).pow(2).mean())
        e_pca = float((pca(x) - x).pow(2).mean())
    assert e_pca <= e_lin * 1.02 and e_lin < 2 * e_pca + 1e-5


def _centroid_x(t: torch.Tensor) -> np.ndarray:
    g = (t.mean(1) - 0.15).clamp_min(0)
    u = torch.arange(t.shape[-1], dtype=torch.float32)
    return ((g.sum(1) * u).sum(1) / g.sum((1, 2))).numpy()


def _blue_minus_red(t: torch.Tensor) -> np.ndarray:
    m = (t.mean(1) - 0.15).clamp_min(0) > 0.1
    return np.array([float((t[i, 2][m[i]] - t[i, 0][m[i]]).mean()) for i in range(len(t))])


def test_two_decoders_swap_identity_and_keep_pose(blobs, tmp_path):
    """Identity 0 is a reddish blob, identity 1 a bluish blob with a bar; the planted pose is
    the blob's horizontal position. Each decoder reconstructs its own identity; decoding
    identity 0's code with decoder 1 gives identity 1 at identity 0's position."""
    cfg = T.Cfg(model="swap", k=8, data=str(blobs), out=str(tmp_path), epochs=30, lr=3e-3,
                face_weight=1.0, seed=0, **SMALL)                # default warp, no flip
    T.run(cfg, verbose=False)
    m = _load(tmp_path / "swap_k8")
    rng = np.random.default_rng(9)
    pose = rng.uniform(-1, 1, 200)
    person = np.tile([0, 1], 100)
    x = M.to_float(blob_images(person, pose, 16, None, seed=9))
    who = torch.from_numpy(person)
    with torch.no_grad():
        rec, swp = m(x, who), m.swap(x, who)
    assert float((rec - x).pow(2).mean()) < 0.003
    assert np.corrcoef(pose, _centroid_x(rec))[0, 1] > 0.95
    bmr = _blue_minus_red(swp)
    assert (bmr[person == 0] > 0).mean() > 0.9 and (bmr[person == 1] < 0).mean() > 0.9
    assert np.corrcoef(pose, _centroid_x(swp))[0, 1] > 0.6


def test_augment_keeps_shapes_and_target_unwarped():
    cfg = T.Cfg(rot=0, scale=0, shift=0, flip=0, warp=0.05)
    x = torch.rand(4, 3, 16, 16)
    inp, tgt = T.augment(x, cfg)
    assert inp.shape == x.shape and tgt.shape == x.shape
    assert torch.allclose(tgt, x, atol=1e-5)                   # no similarity transform
    assert not torch.allclose(inp, x, atol=1e-3)               # the input is warped


def test_ladder_and_evaluator_smoke(tmp_path):
    """Every model for one epoch, then the evaluator on the runs (no landmark model)."""
    npz = blob_dataset(tmp_path / "blobs.npz", n=600, size=16)
    runs = tmp_path / "runs"
    for name in ["pca", "linear", "dense", "conv", "dae", "vae", "swap"]:
        T.run(T.Cfg(model=name, k=4, data=str(npz), out=str(runs), epochs=1, **SMALL),
              verbose=False)
    out = tmp_path / "eval"
    E.main(["--runs", str(runs), "--data", str(npz), "--out", str(out), "--grid-k", "4",
            "--device", "cpu", "--yunet", str(tmp_path / "missing.onnx")])
    for f in ["recon_table.csv", "pca_vs_linear.csv", "pca_vs_linear.png", "denoise.csv", "swap.json",
              "speaking_probe.csv", "summary.json", "recon_vs_k.png", "learning_curves.png",
              "recon_grid.png", "eigenfaces.png", "denoise_grid.png", "swap_grid_k4.png",
              "vae_samples.png", "vae_interp.png", "traversal_pca_k4.png", "traversal_vae_k4.png",
              "traversal_swap_k4.png"]:
        assert (out / f).exists(), f
    import pandas as pd
    tab = pd.read_csv(out / "recon_table.csv")
    assert set(tab["model"]) == {"pca", "linear", "dense", "conv", "dae", "vae", "swap"}
    assert tab["psnr"].notna().all() and tab["ssim"].between(-1, 1).all()
