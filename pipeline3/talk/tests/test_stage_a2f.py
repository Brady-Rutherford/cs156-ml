from types import SimpleNamespace

import numpy as np
import torch

from talk import stage_a2f as SA


def _fake_pca(size: int = 16):
    """A linear decoder whose first 6 columns draw only inside the mouth region and whose last
    6 draw only outside it (disjoint supports, orthonormal)."""
    from talk import versus as V
    x0, y0, x1, y1 = V.geometry(size)["face_box"]
    w, h = x1 - x0, y1 - y0
    v, u = (np.mgrid[0:size, 0:size] + 0.5) / size
    inside = ((u > x0 + 0.3 * w) & (u < x0 + 0.7 * w) & (v > y0 + 0.72 * h) & (v < y1 - 0.02)).ravel()
    outside = ((u < x0) | (v < y0 + 0.3 * h)).ravel()
    rng = np.random.default_rng(0)
    cols = []
    for sup in (inside, outside):
        m = np.zeros((3 * size * size, 6))
        m[np.tile(sup, 3)] = rng.normal(size=(int(np.tile(sup, 3).sum()), 6))
        cols.append(np.linalg.qr(m)[0])
    D = np.concatenate(cols, 1)
    return SimpleNamespace(model=SimpleNamespace(components=torch.from_numpy(D)), k=12, size=size, spec="fake")


def test_mouth_projector_keeps_mouth_changes_and_drops_the_rest():
    P = SA.mouth_projector(_fake_pca(), lam_out=20.0, eps=1e-6)
    assert np.allclose(P[:6, :6], np.eye(6), atol=0.05)          # mouth-only directions kept
    assert np.abs(P[:, 6:]).max() < 0.05                          # changes elsewhere removed
    assert np.abs(P[6:, :6]).max() < 0.05


def test_auc_and_offset_free_helpers():
    assert abs(SA.auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) - 1.0) < 1e-9
    assert abs(SA.auc(np.array([0.0, 1.0]), np.array([2.0, 3.0]))) < 1e-9
