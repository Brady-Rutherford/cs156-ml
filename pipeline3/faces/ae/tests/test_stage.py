"""The higher-resolution ladder's pieces on invented frames: the stage cache (class split for
one person, time blocks for the other, thinning), the eigenfaces trick for PCA, the sharper loss."""

import json

import cv2
import pytest
import numpy as np
import pandas as pd
import torch

from faces.ae import models as M
from faces.ae import stage_data as SD
from faces.ae import train as T


def write_stage(root, specs, n=36, size=160):
    """specs: (person, class_id, clip_start_s). Each clip: n frames at 24 fps of an invented
    face (a blob that moves a little), 160 x 160, face about 100 px wide."""
    rows = []
    for person, cid, start in specs:
        rng = np.random.default_rng(cid + int(start))
        for k in range(n):
            img = np.full((size, size, 3), 90, np.uint8)
            cx, cy = 80 + int(3 * np.sin(k / 5)), 82
            col = (90, 140, 200) if person == "brady" else (200, 160, 140)
            cv2.ellipse(img, (cx, cy), (48, 62), 0, 0, 360, col, -1)
            img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
            f = f"{person}/{cid}/{int(start * 1000):09d}/f_{k:05d}.jpg"
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(root / f), img)
            rows.append({"class_id": cid, "person": person, "clip_start_s": float(start),
                         "frame_t_s": start + k / 24, "k": k, "file": f, "face_w": 96.0,
                         "face_score": 0.9, "speaking": bool(k % 2), "speech_share": 0.5,
                         "sharp_face": 50.0, "hand_over_mouth": k == 7, "overlay": k == 9})
    df = pd.DataFrame(rows)
    (root / "index").mkdir(parents=True, exist_ok=True)
    for cid, g in df.groupby("class_id"):
        g.to_parquet(root / "index" / f"{cid}.parquet", index=False)
    return df


def test_stage_cache_splits_and_thinning(tmp_path):
    specs = [("brady", c, 10.0 * j) for c in (1, 2, 3, 4, 5) for j in range(2)]
    specs += [("watson", 9, 100.0 * j) for j in range(3)]           # one class: time blocks
    write_stage(tmp_path, specs, n=72)                             # 3 s per clip
    rule = SD.StageRule(size=64, block_s=0.5, gap_s=0.1)
    out = tmp_path / "stage64.npz"
    rep = SD.build(tmp_path, out, rule)
    z = np.load(out)
    meta = json.loads(str(z["meta"]))
    assert z["images"].shape[1:] == (64, 64, 3)
    # brady: whole classes; no class in two splits
    b = z["person"] == 0
    for c in np.unique(z["class_id"][b]):
        assert len(set(z["split"][b & (z["class_id"] == c)].tolist())) == 1
    assert meta["split_by"]["brady"]["by"] == "class"
    # watson: one session, held out in contiguous blocks, never next to a different block
    assert "same session" in meta["split_by"]["watson"]["note"]
    w = np.flatnonzero(z["person"] == 1)
    assert set(z["split"][w].tolist()) == {0, 1, 2}
    order = w[np.argsort(z["t_s"][w])]
    t, s = z["t_s"][order], z["split"][order]
    for i in range(1, len(order)):
        if s[i] != s[i - 1] and t[i] - t[i - 1] < 1.0:                 # within a clip
            assert t[i] - t[i - 1] >= 2 * rule.gap_s - 1e-6           # nothing within gap_s of the edge
    # thinning (every 3rd frame) and the hand-over-mouth frame dropped
    assert rep["dropped"]["hand_over_mouth"]["brady"] == 10
    assert rep["dropped"]["overlay"]["brady"] == 10
    assert meta["crop"] == "rule" and meta["face_box"][1] == pytest.approx(0.5 - 0.4 / 1.3)
    assert rep["cached"]["brady"]["train"] + rep["cached"]["brady"]["val"] + rep["cached"]["brady"]["test"] \
        <= 10 * 72 // 3
    assert meta["effective"]["watson"]["clips"] == 3


def test_stage_crop_follows_the_rule():
    img = np.zeros((160, 160, 3), np.uint8)
    cv2.circle(img, (80, 80), 30, (255, 255, 255), -1)
    x0, y0, side = SD.crop_box(160, 235.0, SD.StageRule())       # face_w is in source pixels
    assert (x0, y0, side) == pytest.approx((15.0, 5.0, 130.0))   # face box 100 px high in the crop
    lx, ly, ls = SD.crop_box(160, 60.0, SD.StageRule(crop="legacy"))
    assert ls == min(160, 1.3 * 60 / 0.77)
    out = SD.crop_stage(img, x0, y0, side, 96)
    assert out.shape == (96, 96, 3) and out[48, 48].mean() > 200


def test_eigenfaces_trick_matches_the_covariance_path():
    rng = np.random.default_rng(0)
    X = (rng.random((60, 8, 8, 3)) * 255).astype(np.uint8)            # N = 60 < D = 192
    rows = np.arange(60)
    a = M.PCA.fit(X, 10)
    b = M.PCA._fit_gram(X, rows, 10)
    assert np.allclose(a.eigvals.numpy(), b.eigvals.numpy(), rtol=1e-3)
    ov = np.abs(a.components.double().numpy().T @ b.components.double().numpy())
    assert np.allclose(np.diag(ov), 1, atol=1e-3)
    x = M.to_float(X[:5])
    assert torch.allclose(a.with_k(10)(x), b.with_k(10)(x), atol=1e-4)


def test_sharp_loss_prefers_an_edge_to_a_blur():
    x = torch.zeros(1, 1, 16, 16)
    x[..., 8:] = 1.0                                                   # a sharp edge
    blur = torch.nn.functional.avg_pool2d(x, 3, 1, 1)
    shifted = torch.roll(x, 1, -1)                                     # the edge, one pixel off
    cfg = T.Cfg()
    assert T.grad_l1(shifted, x) < T.grad_l1(blur, x) * 4             # edges matched in kind
    assert T.sharp_loss(x, x, cfg) == 0


def test_sharp_rung_trains(tmp_path):
    from synth import blob_dataset
    npz = blob_dataset(tmp_path / "b.npz", n=600, size=16)
    res = T.run(T.Cfg(model="sharp", k=4, data=str(npz), out=str(tmp_path), epochs=3, lr=3e-3,
                      ch=(8, 16), batch=64, device="cpu"), verbose=False)
    rows = [json.loads(s) for s in (tmp_path / "sharp_k4" / "log.jsonl").read_text().splitlines()]
    assert res["epochs"] == 3 and rows[-1]["val_loss"] < rows[0]["val_loss"]
    assert "val_mse" in rows[0] and "train_mse" in rows[0]


def test_compare_shows_every_resolution_at_one_size():
    from faces.ae import compare as C
    rng = np.random.default_rng(0)
    frames = np.stack([np.clip(cv2.GaussianBlur(rng.random((96, 96, 3)).astype(np.float32), (0, 0), 1.5)
                               * 2 - 0.5, 0, 1) for _ in range(4)]).astype(np.float32)
    fns = {"stage96:perfect": (96, lambda x: x), "stage48:perfect": (48, lambda x: x)}
    outs = C.compare(frames, fns)
    assert set(outs) == {"bicubic from 48", "stage96:perfect", "stage48:perfect"}
    assert all(v.shape == frames.shape for v in outs.values())
    sc = C.scores(frames, outs)
    assert sc["stage96:perfect"]["psnr"].mean() > 60                         # exact at 96
    assert np.allclose(sc["stage48:perfect"]["psnr"], sc["bicubic from 48"]["psnr"])   # 48 px caps it
    assert sc["bicubic from 48"]["sharp"].mean() < 0.9                       # softer than the original
