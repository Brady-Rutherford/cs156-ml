"""Detail-keeping projection on invented frames."""

import cv2
import numpy as np
import pytest
import torch

from faces.ae import models as M
from faces.ae import project as P


def faces96(n=12, seed=0, cast=(0.0, 0.0, 0.0), texture=0.0):
    """Invented 96 px 'faces': a smooth coloured blob that moves a little, optional fine
    checker texture (period 2 px: invisible at 48 px) and an optional colour cast."""
    rng = np.random.default_rng(seed)
    v, u = np.mgrid[0:96, 0:96].astype(np.float32)
    out = []
    for i in range(n):
        cx, cy = 48 + rng.uniform(-3, 3), 52 + rng.uniform(-3, 3)
        blob = np.exp(-(((u - cx) / 22) ** 2 + ((v - cy) / 28) ** 2))
        img = 0.2 + 0.6 * blob[..., None] * np.array([0.9, 0.6, 0.5], np.float32)
        mouth = (np.abs(v - (cy + 18)) < 3 + 2 * (i % 3)) & (np.abs(u - cx) < 8)
        img[mouth] *= 0.5
        img += texture * (((u.astype(int) + v.astype(int)) % 2) * 2 - 1)[..., None]
        img += np.array(cast, np.float32)
        out.append(np.clip(img, 0, 1))
    return (np.stack(out) * 255 + 0.5).astype(np.uint8)


def test_mask_is_one_inside_zero_outside():
    m = P.face_mask(96)
    assert m.shape == (96, 96) and m[55, 48] == 1.0 and m[2, 2] == 0.0
    assert 0 < m[(m > 0) & (m < 1)].size < m.size


def test_identity_on_frames_the_model_reproduces():
    x = faces96(8)
    exact = P.project_keep_detail(x, lambda lo: lo, strength=1.0)          # R(x) = x
    assert np.abs(exact.astype(int) - x.astype(int)).max() <= 1
    lo = np.stack([cv2.resize(f, (48, 48), interpolation=cv2.INTER_AREA) for f in x])
    pca = M.PCA.fit(lo, 8)                                                 # these frames span it
    out = P.project_keep_detail(x, pca)
    assert np.abs(out.astype(int) - x.astype(int)).mean() < 1.5
    assert np.array_equal(P.project_keep_detail(x, lambda lo: lo * 0, strength=0.0), x)


def test_a_planted_coarse_colour_error_is_corrected():
    true = faces96(6, texture=0.03)
    cast = np.array([0.12, 0.0, -0.05], np.float32)
    wrong = faces96(6, cast=tuple(cast), texture=0.03)

    def knows_the_colours(lo):                     # our model: the person's real colouring
        return np.clip(lo.astype(np.float32) / 255 - cast, 0, 1)

    out = P.project_keep_detail(wrong, knows_the_colours)
    m = P.face_mask(96) > 0.99
    err_before = np.abs(wrong[:, m].astype(float) - true[:, m].astype(float)).mean() / 255
    err_after = np.abs(out[:, m].astype(float) - true[:, m].astype(float)).mean() / 255
    assert err_before > 0.05 and err_after < 0.25 * err_before
    outside = P.face_mask(96) == 0
    assert np.array_equal(out[:, outside], wrong[:, outside])               # untouched off the face


def test_fine_detail_is_kept_where_the_plain_projection_loses_it():
    x = faces96(6, texture=0.05)

    def soft_model(lo):                            # a model that cannot draw fine detail
        return np.stack([cv2.GaussianBlur(f.astype(np.float32) / 255, (0, 0), 1.0) for f in lo])

    out, parts = P.project_keep_detail(x, soft_model, return_parts=True)
    m = P.face_mask(96) > 0.99

    def hp(img):
        g = img.astype(np.float32).mean(-1)
        return np.stack([f - cv2.GaussianBlur(f, (0, 0), 1.0) for f in g])[:, m].ravel()

    r_keep = np.corrcoef(hp(out), hp(x))[0, 1]
    r_plain = np.corrcoef(hp(parts["plain"]), hp(x))[0, 1]
    assert r_keep > 0.9 and r_plain < 0.3, (r_keep, r_plain)


def test_measures_and_model_kinds():
    x = faces96(10)
    same = P.measure(x, x)
    assert same["mouth_motion_r"] == pytest.approx(1.0) and same["change_in_mask"] == 0
    lo = np.stack([cv2.resize(f, (48, 48), interpolation=cv2.INTER_AREA) for f in x])
    torch.manual_seed(0)
    conv = M.ConvAE(8, 48)
    out = P.project_keep_detail(x, conv)                                   # a faces.ae model
    assert out.shape == x.shape and out.dtype == np.uint8
    swap = M.TwoDecoderAE(8, 48)
    assert P.project_keep_detail(x[:2], swap, person="watson").shape == (2, 96, 96, 3)

    class FaceLike:                                                       # talk.common.Face's API
        def encode(self, imgs):
            return imgs.reshape(len(imgs), -1).astype(np.float32)

        def decode(self, z, person=0):
            return z.reshape(len(z), 48, 48, 3).astype(np.uint8)

    assert np.abs(P.project_keep_detail(x, FaceLike()).astype(int) - x.astype(int)).max() <= 1
    full = P.measure(x, out, model=lambda v: v, real=x)
    assert {"manifold_rmse_before", "manifold_rmse_after", "nn_ratio_before", "nn_ratio_after"} <= set(full)
    assert full["nn_ratio_before"] == pytest.approx(0.0, abs=1e-6)          # its own frames
    with pytest.raises(ValueError):
        P.project_keep_detail(lo, conv, size=96)
