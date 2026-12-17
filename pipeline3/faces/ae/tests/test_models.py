"""Model shapes, closed-form PCA, metrics. Invented data only."""

import numpy as np
import pytest
import torch

from faces.ae import evaluate as E
from faces.ae import models as M

CH = (8, 16)


@pytest.mark.parametrize("name", ["linear", "dense", "conv", "dae", "vae", "swap"])
@pytest.mark.parametrize("k", [2, 8])
def test_shapes(name, k):
    m = M.build(name, k, 16, CH, torch.zeros(3 * 16 * 16), (32, 16))
    x = torch.rand(5, 3, 16, 16)
    who = torch.tensor([0, 1, 0, 1, 1])
    y = m(x, who) if name == "swap" else m(x)
    z = m.encode(x)
    assert y.shape == x.shape and z.shape == (5, k) and m.latent_dim == k
    if name == "swap":
        assert m.decode(z, 1).shape == x.shape and m.swap(x, who).shape == x.shape
    if name in ("conv", "dae", "vae", "swap"):
        assert float(y.detach().min()) >= 0 and float(y.detach().max()) <= 1


def test_pca_matches_dense_eigendecomposition():
    rng = np.random.default_rng(0)
    X = (rng.random((400, 4, 4, 3)) * 255).astype(np.uint8)
    p = M.PCA.fit(X, 6, chunk=64)
    F = M.to_float(X).reshape(400, -1).double().numpy()
    w, V = np.linalg.eigh(np.cov(F.T, bias=True))
    assert np.allclose(p.eigvals.numpy(), w[::-1][:6], rtol=1e-4)
    U = p.components.double().numpy()
    assert np.allclose(np.abs(U.T @ V[:, ::-1][:, :6]), np.eye(6), atol=1e-4)
    x = M.to_float(X[:10])
    assert p.with_k(6)(x).shape == x.shape
    assert 0 < p.explained(3) < p.explained(6) <= 1
    sub = M.PCA.fit(X, 6, rows=np.arange(0, 400, 2))
    assert not np.allclose(sub.eigvals.numpy(), p.eigvals.numpy())


def test_psnr_and_ssim():
    g = torch.Generator().manual_seed(0)
    x = torch.rand(3, 3, 24, 24, generator=g)
    assert torch.allclose(E.ssim(x, x), torch.ones(3), atol=1e-5)
    s1 = E.ssim((x + 0.05 * torch.randn(x.shape, generator=g)).clamp(0, 1), x)
    s2 = E.ssim((x + 0.2 * torch.randn(x.shape, generator=g)).clamp(0, 1), x)
    assert (s1 < 1).all() and (s2 < s1).all()
    assert torch.allclose(E.psnr(torch.tensor([0.01])), torch.tensor([20.0]))
    sc = E.image_scores(x * 0 + 0.5, x)
    assert set(sc) == {"mse", "psnr", "ssim", "sharp"} and sc["mse"].shape == (3,)
    assert torch.allclose(E.image_scores(x, x)["sharp"], torch.ones(3))     # as sharp as itself


def test_standardize_removes_colour_cue():
    x = torch.rand(2, 3, 8, 8)
    y = x * torch.tensor([0.5, 1.0, 0.8])[None, :, None, None] + 0.2   # recoloured copy
    a, b = M.standardize(x), M.standardize(y)
    assert torch.allclose(a.mean((2, 3)), torch.zeros(2, 3), atol=1e-5)
    cos = torch.nn.functional.cosine_similarity(a.flatten(2), b.flatten(2), dim=2)
    assert (cos > 0.999).all()                    # same picture up to a per-channel scale
