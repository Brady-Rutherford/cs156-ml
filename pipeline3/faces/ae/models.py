"""The ladder of face models, all with the same interface.

Images are float tensors (B, 3, H, W) in [0, 1]. Every model has `latent_dim`, `encode(x)`,
`decode(z)` and `forward(x)` (the reconstruction). The two-decoder model takes `who` (0 or 1,
or one per image) in `decode` and `forward`.

    PCA            closed form on the training images (eigenvectors of the covariance)
    LinearAE       x^ = mu + D (E (x - mu)); trained by gradient descent; no nonlinearity
    DenseAE        the same with hidden layers and GELU
    ConvAE         strided convolutions down to 3 x 3, then a dense bottleneck of size k
    VAE            ConvAE whose encoder gives a mean and a log-variance; z = mean + sd * eps
    TwoDecoderAE   one ConvAE encoder shared by both people, one decoder per person

The denoising model is a ConvAE trained on corrupted inputs (see train.py).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# --------------------------------------------------------------------------- helpers


def to_float(images: np.ndarray | torch.Tensor) -> torch.Tensor:
    """uint8 (N, H, W, 3) or (N, 3, H, W) to float (N, 3, H, W) in [0, 1]."""
    t = torch.as_tensor(images)
    if t.ndim == 4 and t.shape[-1] == 3 and t.shape[1] != 3:
        t = t.permute(0, 3, 1, 2)
    return t.float().div_(255.0) if t.dtype == torch.uint8 else t.float()


def _groups(c: int) -> int:
    for g in (8, 4, 2):
        if c % g == 0 and c // g >= 2:
            return g
    return 1


def _block(cin: int, cout: int, stride: int) -> nn.Sequential:
    k, p = (4, 1) if stride == 2 else (3, 1)
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, p), nn.GroupNorm(_groups(cout), cout),
                         nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, 1, 1), nn.GroupNorm(_groups(cout), cout),
                         nn.SiLU())


def _up(cin: int, cout: int) -> nn.Sequential:
    """Nearest-neighbour upsampling then convolution (no checkerboard from transposed convs)."""
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                         nn.Conv2d(cin, cout, 3, 1, 1), nn.GroupNorm(_groups(cout), cout),
                         nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, 1, 1), nn.GroupNorm(_groups(cout), cout),
                         nn.SiLU())


# --------------------------------------------------------------------------- PCA


class PCA(nn.Module):
    """Eigenfaces. `fit` is closed form: the top eigenvectors of the training covariance.
    `k` selects how many of the stored components are used."""

    def __init__(self, dim: int, k_max: int, k: int | None = None):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("components", torch.zeros(dim, k_max))   # columns, by variance
        self.register_buffer("eigvals", torch.zeros(k_max))
        self.register_buffer("total_var", torch.zeros(()))
        self.k = k or k_max

    @property
    def latent_dim(self) -> int:
        return self.k

    def with_k(self, k: int) -> PCA:
        m = PCA(self.mean.numel(), self.components.shape[1], k)
        m.load_state_dict(self.state_dict())
        return m.to(self.mean.device)

    @staticmethod
    def fit(images: np.ndarray, k_max: int, rows: np.ndarray | None = None,
            chunk: int = 1024) -> PCA:
        """images: uint8 (N, H, W, 3), optionally only `rows` of it. The covariance (D x D) is
        accumulated in float64 chunks, then only the top k_max eigenpairs are computed
        (LAPACK syevr, `subset_by_index`). About 0.4 GB at 48 x 48 x 3."""
        from scipy.linalg import eigh

        rows = np.arange(len(images)) if rows is None else np.sort(np.asarray(rows))
        n = len(rows)
        d = int(np.prod(images.shape[1:]))
        if d > 8192 and n < d:                      # e.g. 96 x 96 x 3: the eigenfaces trick
            return PCA._fit_gram(images, rows, k_max, chunk)

        def chunks():
            for a in range(0, n, chunk):
                yield to_float(images[rows[a:a + chunk]]).reshape(-1, d).double().numpy()

        from scipy.linalg.blas import dsyrk

        mean = sum(x.sum(0) for x in chunks()) / n
        # upper triangle of sum (x - mean)^T (x - mean), updated in place (BLAS syrk): one
        # D x D buffer in Fortran order, which LAPACK then uses without a copy
        cov = np.zeros((d, d), order="F")
        for x in chunks():
            x -= mean
            cov = dsyrk(1.0 / n, np.asfortranarray(x), beta=1.0, c=cov, trans=1, lower=0,
                        overwrite_c=1)
        total = float(np.trace(cov))
        k_max = min(k_max, d)
        vals, vecs = eigh(cov, lower=False, subset_by_index=[d - k_max, d - 1],
                          overwrite_a=True, driver="evr", check_finite=False)
        del cov
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:, order]
        # a fixed sign per component (largest entry positive) so runs are comparable
        sign = np.sign(vecs[np.abs(vecs).argmax(0), np.arange(k_max)])
        vecs = vecs * np.where(sign == 0, 1, sign)
        m = PCA(d, k_max)
        m.mean.copy_(torch.from_numpy(mean).float())
        m.components.copy_(torch.from_numpy(vecs).float())
        m.eigvals.copy_(torch.from_numpy(vals).float())
        m.total_var.fill_(total)
        return m

    @staticmethod
    def _fit_gram(images: np.ndarray, rows: np.ndarray, k_max: int, chunk: int = 1024) -> PCA:
        """For D larger than N (Turk and Pentland's eigenfaces trick): the non-zero eigenvalues
        of the D x D covariance X^T X / N are those of the N x N Gram matrix X X^T / N, and an
        eigenvector v of the Gram matrix gives u = X^T v / sqrt(N lambda) of the covariance."""
        from scipy.linalg import eigh

        n = len(rows)
        d = int(np.prod(images.shape[1:]))
        X = np.empty((n, d), np.float32)
        for a in range(0, n, chunk):
            X[a:a + chunk] = to_float(images[rows[a:a + chunk]]).reshape(-1, d).numpy()
        mean = X.mean(0, dtype=np.float64)
        X -= mean.astype(np.float32)
        G = (X @ X.T).astype(np.float64) / n
        total = float(np.trace(G))
        k_max = min(k_max, n - 1)
        vals, vecs = eigh(G, subset_by_index=[n - k_max, n - 1], overwrite_a=True, check_finite=False)
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:, order]
        U = (X.T @ vecs.astype(np.float32)).astype(np.float64)
        U /= np.linalg.norm(U, axis=0, keepdims=True)
        sign = np.sign(U[np.abs(U).argmax(0), np.arange(k_max)])
        U = U * np.where(sign == 0, 1, sign)
        m = PCA(d, k_max)
        m.mean.copy_(torch.from_numpy(mean).float())
        m.components.copy_(torch.from_numpy(U).float())
        m.eigvals.copy_(torch.from_numpy(vals).float())
        m.total_var.fill_(total)
        return m

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return (x.reshape(len(x), -1) - self.mean) @ self.components[:, :self.k]

    def decode(self, z: torch.Tensor, shape: tuple[int, ...] | None = None) -> torch.Tensor:
        out = self.mean + z @ self.components[:, :z.shape[1]].T
        return out.reshape(len(z), *(shape or self._shape()))

    def _shape(self) -> tuple[int, int, int]:
        side = int(round(math.sqrt(self.mean.numel() / 3)))
        return (3, side, side)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x), tuple(x.shape[1:]))

    def explained(self, k: int) -> float:
        return float(self.eigvals[:k].sum() / self.total_var)


# --------------------------------------------------------------------------- dense models


class LinearAE(nn.Module):
    """z = E (x - mu) + b_e,  x^ = mu + D z + b_d. With squared error its optimum spans the
    same subspace as PCA's top k components (Baldi and Hornik 1989), though E and D need not
    be orthogonal: the check compares column spaces (principal angles)."""

    def __init__(self, dim: int, k: int, mean: torch.Tensor | None = None):
        super().__init__()
        self.enc = nn.Linear(dim, k)
        self.dec = nn.Linear(k, dim)
        self.register_buffer("mean", torch.zeros(dim) if mean is None else mean.clone().float())
        self.latent_dim = k

    def encode(self, x):
        return self.enc(x.reshape(len(x), -1) - self.mean)

    def decode(self, z, shape=None):
        out = self.mean + self.dec(z)
        side = int(round(math.sqrt(self.mean.numel() / 3)))
        return out.reshape(len(z), *(shape or (3, side, side)))

    def forward(self, x):
        return self.decode(self.encode(x), tuple(x.shape[1:]))

    def basis(self) -> torch.Tensor:
        """The decoder's columns (D x k): the subspace the reconstructions live in."""
        return self.dec.weight.detach()


class DenseAE(nn.Module):
    """A deep (fully connected) autoencoder: D -> h1 -> h2 -> k -> h2 -> h1 -> D, GELU."""

    def __init__(self, dim: int, k: int, hidden: tuple[int, ...] = (512, 256),
                 mean: torch.Tensor | None = None):
        super().__init__()
        enc, d = [], dim
        for h in hidden:
            enc += [nn.Linear(d, h), nn.GELU()]
            d = h
        enc.append(nn.Linear(d, k))
        dec, d = [], k
        for h in reversed(hidden):
            dec += [nn.Linear(d, h), nn.GELU()]
            d = h
        dec.append(nn.Linear(d, dim))
        self.enc, self.dec = nn.Sequential(*enc), nn.Sequential(*dec)
        self.register_buffer("mean", torch.zeros(dim) if mean is None else mean.clone().float())
        self.latent_dim = k

    def encode(self, x):
        return self.enc(x.reshape(len(x), -1) - self.mean)

    def decode(self, z, shape=None):
        side = int(round(math.sqrt(self.mean.numel() / 3)))
        return (self.mean + self.dec(z)).reshape(len(z), *(shape or (3, side, side)))

    def forward(self, x):
        return self.decode(self.encode(x), tuple(x.shape[1:]))


# --------------------------------------------------------------------------- convolutional


class ConvEncoder(nn.Module):
    def __init__(self, k_out: int, size: int, ch: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        layers, c = [], 3
        for co in ch:
            layers.append(_block(c, co, 2))
            c = co
        self.body = nn.Sequential(*layers)
        self.side = size // 2 ** len(ch)
        assert self.side * 2 ** len(ch) == size, f"size {size} must divide by {2 ** len(ch)}"
        self.fc = nn.Linear(c * self.side ** 2, k_out)

    def forward(self, x):
        return self.fc(self.body(x).flatten(1))


class ConvDecoder(nn.Module):
    def __init__(self, k: int, size: int, ch: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        self.side, self.c0 = size // 2 ** len(ch), ch[-1]
        self.fc = nn.Linear(k, ch[-1] * self.side ** 2)
        rev = list(reversed(ch))
        self.body = nn.Sequential(*[_up(a, b) for a, b in zip(rev, rev[1:] + [rev[-1]])])
        self.out = nn.Conv2d(rev[-1], 3, 3, 1, 1)

    def forward(self, z):
        h = F.silu(self.fc(z)).view(len(z), self.c0, self.side, self.side)
        return torch.sigmoid(self.out(self.body(h)))


class ConvAE(nn.Module):
    def __init__(self, k: int, size: int = 48, ch: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        self.encoder = ConvEncoder(k, size, ch)
        self.decoder = ConvDecoder(k, size, ch)
        self.latent_dim = k

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decoder(self.encoder(x))


class VAE(nn.Module):
    """q(z|x) = N(mu(x), diag sd(x)^2), p(z) = N(0, I), p(x|z) = N(decoder(z), sigma^2 I).
    Loss per image (negative ELBO up to a constant):
        ||x - x^||^2 / (2 sigma^2) + KL(q(z|x) || p(z)),
        KL = -1/2 sum_j (1 + log sd_j^2 - mu_j^2 - sd_j^2)."""

    def __init__(self, k: int, size: int = 48, ch: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        self.encoder = ConvEncoder(2 * k, size, ch)
        self.decoder = ConvDecoder(k, size, ch)
        self.latent_dim = k

    def posterior(self, x):
        h = self.encoder(x)
        mu, logvar = h.chunk(2, dim=1)
        return mu, logvar.clamp(-12, 8)

    def encode(self, x):
        return self.posterior(x)[0]

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decoder(self.encode(x))

    def elbo_terms(self, x, sigma: float, gen: torch.Generator | None = None):
        mu, logvar = self.posterior(x)
        eps = torch.randn(mu.shape, generator=gen, device="cpu").to(mu.device)   # CPU: same on
        # every device (gen=None: the global generator, reseeded every epoch by train.py)
        z = mu + torch.exp(0.5 * logvar) * eps
        xh = self.decoder(z)
        sq = (xh - x).pow(2).flatten(1).sum(1)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)
        return sq / (2 * sigma ** 2), kl, xh


# --------------------------------------------------------------------------- face swap


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def standardize(x: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
    """Per image and channel: subtract the mean, divide by the standard deviation. The encoder
    then cannot tell the two people apart by overall colour, brightness or contrast."""
    m = x.mean(dim=(2, 3), keepdim=True)
    s = x.std(dim=(2, 3), keepdim=True)
    return (x - m) / (s + eps)


class TwoDecoderAE(nn.Module):
    """One encoder for both people, one decoder per person (the classic face-swap model).
    Decoder p is trained only on person p's images, through the shared encoder:
        L = sum_p E_{x ~ person p} || w * (dec_p(enc(warp(x))) - x) ||^2.
    A swap encodes a frame of one person and decodes it with the other person's decoder."""

    def __init__(self, k: int, size: int = 48, ch: tuple[int, ...] = (32, 64, 128, 256),
                 n_people: int = 2, in_norm: bool = True, adv_hidden: int = 64):
        super().__init__()
        self.encoder = ConvEncoder(k, size, ch)
        self.decoders = nn.ModuleList([ConvDecoder(k, size, ch) for _ in range(n_people)])
        self.in_norm = in_norm
        self.latent_dim = k
        # optional: a small classifier that tries to tell the person from z; trained through a
        # gradient-reversal layer, it pushes the encoder towards a person-free code
        self.critic = nn.Sequential(nn.Linear(k, adv_hidden), nn.SiLU(),
                                    nn.Linear(adv_hidden, n_people))

    def encode(self, x):
        return self.encoder(standardize(x) if self.in_norm else x)

    def decode(self, z, who):
        if isinstance(who, int):
            return self.decoders[who](z)
        who = who.to(z.device).long()
        out = None
        for p, dec in enumerate(self.decoders):
            m = who == p
            if m.any():
                y = dec(z[m])
                if out is None:
                    out = z.new_zeros((len(z),) + tuple(y.shape[1:]))
                out[m] = y
        return out

    def forward(self, x, who):
        return self.decode(self.encode(x), who)

    def swap(self, x, who_from):
        """Decode with the other person's decoder (two people)."""
        other = 1 - who_from if isinstance(who_from, int) else 1 - who_from.long()
        return self.decode(self.encode(x), other)

    def critic_logits(self, z, lam: float):
        return self.critic(GradReverse.apply(z, lam))


# --------------------------------------------------------------------------- factory

LADDER = ("pca", "linear", "dense", "conv", "dae", "vae")
ALL_MODELS = LADDER + ("swap", "sharp")       # sharp: the conv AE under a sharper loss


def build(name: str, k: int, size: int, ch: tuple[int, ...] = (32, 64, 128, 256),
          mean: torch.Tensor | None = None, hidden: tuple[int, ...] = (512, 256),
          in_norm: bool = True) -> nn.Module:
    dim = 3 * size * size
    if name == "linear":
        return LinearAE(dim, k, mean)
    if name == "dense":
        return DenseAE(dim, k, hidden, mean)
    if name in ("conv", "dae", "sharp"):
        return ConvAE(k, size, ch)
    if name == "vae":
        return VAE(k, size, ch)
    if name == "swap":
        return TwoDecoderAE(k, size, ch, in_norm=in_norm)
    raise ValueError(f"unknown model {name}")


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
