"""The latent-space rungs on invented frames, with a tiny stand-in for the pretrained VAE (no
weights). Two invented identities; the real VAE runs only on the pod."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from synth import blob_images
from test_stage import write_stage

from faces.ae import latent as LT
from faces.ae import stage_data as SD


def x01(imgs):
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255


def two_people(n=60, size=64, seed=0):
    rng = np.random.default_rng(seed)
    person = np.tile([0, 1], n // 2)
    pose = rng.uniform(-1, 1, n)
    import cv2
    small = blob_images(person, pose, 16, None, seed)
    return np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_CUBIC) for f in small]), person


def test_tiny_vae_shapes_and_round_trip():
    vae = LT.TinyVAE()
    imgs, _ = two_people(8)
    x = x01(imgs)
    z = vae.encode(x)
    assert z.shape == (8, 4, 8, 8)
    y = vae.decode(z)
    assert y.shape == x.shape
    coarse = torch.nn.functional.avg_pool2d(x, 8)
    assert torch.allclose(torch.nn.functional.avg_pool2d(y, 8), coarse, atol=0.02)   # keeps the colours
    assert len(vae.finetune_params("last")) == 2


def test_latent_pca_is_a_model_of_its_person():
    vae = LT.TinyVAE()
    imgs, person = two_people(120)
    z = vae.encode(x01(imgs)).numpy()
    pca = {p: LT.LatentPCA.fit(z[person == p], 3) for p in (0, 1)}
    for p in (0, 1):
        own = torch.from_numpy(z[person == p])
        other = torch.from_numpy(z[person == 1 - p])
        e_own = (pca[p](own, 3) - own).pow(2).mean()
        e_oth = (pca[p](other, 3) - other).pow(2).mean()
        assert e_oth > 3 * e_own                       # a person's bottleneck fails on the other


def test_latent_ae_heads_and_shapes():
    m = LT.LatentAE(16, 8, heads=2)
    z = torch.randn(6, 4, 8, 8)
    who = torch.tensor([0, 1, 0, 1, 1, 0])
    assert m(z, who).shape == z.shape and m.encode(z).shape == (6, 16)
    assert m(z, 0).shape == z.shape


def _setup(tmp_path):
    """An invented main-stage store -> the 96 px cache -> manifest -> latents (tiny VAE)."""
    src = tmp_path / "faces_stage_dense"
    specs = [("brady", c, 0.0) for c in (1, 2, 3, 4, 5)] + [("watson", 9, 100.0 * j) for j in range(3)]
    write_stage(src, specs, n=72)
    root = tmp_path / "p3a"
    (root / "data").mkdir(parents=True)
    SD.build(src, root / "data" / "stage96.npz", SD.StageRule(size=96, block_s=0.5, gap_s=0.1))
    LT.manifest(root / "data" / "stage96.npz", src, root / "data" / "stage96_manifest.csv")
    vae = LT.TinyVAE()
    info = LT.encode(root / "data" / "stage96.npz", root / "data" / "stage96_manifest.csv", src,
                     root / "latent" / "latents.npz", vae, batch=16)
    return root, vae, info


def test_manifest_and_encode_follow_the_cache(tmp_path):
    root, vae, info = _setup(tmp_path)
    m = pd.read_csv(root / "data" / "stage96_manifest.csv")
    z = np.load(root / "data" / "stage96.npz")
    assert len(m) == len(z["person"]) and m["row"].tolist() == list(range(len(m)))
    assert np.allclose(m[["x0", "y0", "side"]].to_numpy(), [15, 5, 130])     # the rule's square
    assert info["size"] == 128 and info["latent"] == [4, 16, 16]
    lat = np.load(root / "latent" / "latents.npz")
    # the VAE input, shrunk to 96, is the cache's own image of that row
    import cv2
    small = np.stack([cv2.resize(f, (96, 96), interpolation=cv2.INTER_AREA) for f in lat["images"][:5]])
    assert np.abs(small.astype(int) - z["images"][lat["row"][:5]].astype(int)).mean() < 3


def test_fit_and_report_end_to_end(tmp_path):
    root, vae, _ = _setup(tmp_path)
    before = {k: v.clone() for k, v in vae.state("last").items()}
    LT.fit(root, vae, ks=(16, 128), ae_epochs=2, ft_steps=4, pix_steps=4, log=lambda *a: None)
    after = vae.state("last")
    assert all(torch.equal(before[k], after[k]) for k in before)            # the shared VAE is restored
    runs = root / "latent_runs"
    for name in ("lae_joint_k16", "lae_brady_k128", "lae_watson_k128", "lae_pix_joint_k128", "vae_ft",
                 "lae_ft_joint_k128", "lswap_k128"):
        assert (runs / name / "done.json").exists(), name
    assert (runs / "vae_ft" / "decoder_last.pt").exists()
    summ = LT.report(root, vae, ks=(16, 128), run_dirs={"stage96": root / "none", "stage48": root / "none",
                                                          "strip48": root / "none"}, log=lambda *a: None)
    ev = root / "latent_eval"
    tab = pd.read_csv(ev / "table.csv")
    assert {"vae", "lpca_joint_k16", "lpca_brady_k128", "lae_watson_k128", "lae_ft_joint_k128"} <= set(tab["model"])
    assert set(tab["display"]) == {96, 48} and tab["psnr"].notna().all()
    ident = pd.read_csv(ev / "identity.csv")
    assert {"drop_db", "p_person", "nn_ratio"} <= set(ident.columns)
    s = np.load(ev / "samples.npz")
    assert s["images"].shape[2:] == (96, 96, 3) and len(s["columns"]) >= 5
    assert summ["latent"] == [4, 16, 16]
    out = LT.figure(ev)
    assert out.exists()


def test_report_reads_lipsync_frames(tmp_path):
    root, vae, _ = _setup(tmp_path)
    LT.fit(root, vae, ks=(16, 128), ae_epochs=1, ft_steps=2, pix_steps=2, log=lambda *a: None)
    imgs, person = two_people(20, size=128)
    np.savez(root / "data" / "lipsync_frames.npz", frames=imgs, person=person.astype(np.int8),
             clip=np.where(person == 0, "a/clip0", "b/clip1"))
    LT.report(root, vae, ks=(16, 128), run_dirs={"stage96": root / "x", "stage48": root / "x", "strip48": root / "x"},
              lipsync=root / "data" / "lipsync_frames.npz", log=lambda *a: None)
    lip = json.loads((root / "latent_eval" / "lipsync.json").read_text())
    assert lip and {"mouth_motion_r", "change_in_mask", "nn_ratio_before", "nn_ratio_after"} <= set(lip[0])
    assert {r["model"] for r in lip} >= {"vae", "lpca_joint_k128", "lae_joint_k128"}
