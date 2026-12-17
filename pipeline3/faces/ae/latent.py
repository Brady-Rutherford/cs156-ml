"""Transfer learning for the face model: OUR model of each face in the latent space of a
pretrained image autoencoder, whose decoder draws the pixels.

    x -> E(x) = z (frozen) -> our model: z -> k numbers -> z^ -> D(z^) = x^ (frozen, or fine-tuned)

E and D are the VAE that the lip-sync model itself uses (LatentSync 1.6 loads
stabilityai/sd-vae-ft-mse; pinned revision below), loaded offline from the talk pod's Hugging
Face cache. Its latents are 4 channels at 1/8 of the image size: the 128 px rule crop (the
strip cache's crop rule, cut from the 160 px main-stage crops; native, no enlarging) gives
16 x 16 x 4 = 1,024 numbers. Rungs, all scored on the held-out frames of the 96 px main-stage
cache (brady: two held-out classes; watson: held-out time blocks of his one session):

  a  vae        D(E(x)). The ceiling of this route, and a codec: not a model of anyone.
  b  lpca       PCA of the latents, k = 16 ... 512; per person and both together.
  c  lae        a small convolutional autoencoder on the latents (16x16x4 -> k -> 16x16x4),
                squared error in latent space, same k, same scopes. lae_pix: k = 128, trained
                further with the error measured after the frozen decoder (pixel squared error
                + the multi-scale edge term of train.py).
  d  ft         the decoder's last up-block fine-tuned on the training frames (300 steps at
                lr 1e-5, same pixel loss): behind E alone (vae_ft), and behind lae (lae_ft).
  e  lswap      one latent encoder, one head per person (k = 128): the two-person swap here.

    ../.venv/bin/python -m faces.ae.latent manifest                      # Mac: rows -> JPEG files
    ../.venv/bin/python -m faces.ae.latent lipsync-prep                  # Mac: lip-synced frames
    python -m faces.ae.latent encode --root ~/p3a                        # pod, the LatentSync env
    python -m faces.ae.latent fit --root ~/p3a
    python -m faces.ae.latent report --root ~/p3a
    ../.venv/bin/python -m faces.ae.latent figure                        # Mac, after the pull

`--vae tiny` swaps in a small stand-in (tests, a smoke run without weights).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

VAE_NAME = "stabilityai/sd-vae-ft-mse"
VAE_REV = "31f26fdeee1355a5c34592e401dd41e45d25a493"     # talk/pins.py: what LatentSync loads
KS = (16, 32, 64, 128, 256, 512)
SCOPES = ("joint", "brady", "watson")
PEOPLE = ("brady", "watson")
SPLITS = ("train", "val", "test")
HERE = Path(__file__).resolve().parent
P3 = HERE.parents[1]
MAC_DATA = P3 / "private" / "faces" / "ae_data"
MAC_OUT = P3 / "private" / "faces" / "ae_out"


# --------------------------------------------------------------------------- the autoencoders


class PretrainedVAE:
    """The pretrained VAE: x in [0, 1] -> latent mean (4 x H/8 x W/8) -> x in [0, 1]."""

    factor, channels = 8, 4

    def __init__(self, name: str = VAE_NAME, revision: str | None = VAE_REV, device="cuda"):
        from diffusers import AutoencoderKL
        self.vae = AutoencoderKL.from_pretrained(name, revision=revision, torch_dtype=torch.float32)
        self.vae = self.vae.to(device).eval().requires_grad_(False)
        self.device = torch.device(device)
        self.name = f"{name}@{(revision or 'main')[:8]}"

    def encode(self, x):
        return self.vae.encode(x * 2 - 1).latent_dist.mean

    def decode(self, z):
        return (self.vae.decode(z).sample + 1) / 2

    def finetune_params(self, scope: str = "last"):
        d = self.vae.decoder
        mods = [d.up_blocks[-1], d.conv_norm_out, d.conv_out] if scope == "last" else [d, self.vae.post_quant_conv]
        return [p for m in mods for p in m.parameters()]

    def state(self, scope: str = "last") -> dict:
        keep = {id(p) for p in self.finetune_params(scope)}
        return {k: v.detach().cpu().clone() for k, v in self.vae.named_parameters() if id(v) in keep}

    def load(self, state: dict) -> None:
        self.vae.load_state_dict(state, strict=False)


class TinyVAE(nn.Module):
    """A stand-in with the same interface for tests and smoke runs: 8 x 8 patches to 4 numbers
    and back, plus a small 'last block' to fine-tune. No weights to download."""

    factor, channels = 8, 4

    def __init__(self, device="cpu"):
        super().__init__()
        self.enc = nn.Conv2d(3, 4, 8, 8)
        self.dec = nn.ConvTranspose2d(4, 3, 8, 8)
        self.last = nn.Conv2d(3, 3, 3, 1, 1)
        with torch.no_grad():
            g = torch.Generator().manual_seed(0)
            mix = torch.linalg.qr(torch.randn(4, 4, generator=g))[0][:, :3]  # 3 colours -> 4 channels
            self.enc.weight.copy_(mix[:, :, None, None].expand(4, 3, 8, 8) / 64)
            self.enc.bias.zero_()
            self.dec.weight.copy_(torch.linalg.pinv(mix).T[:, :, None, None].expand(4, 3, 8, 8).clone())
            self.dec.bias.zero_()
            self.last.weight.zero_()
            self.last.weight[:, :, 1, 1] = torch.eye(3)
            self.last.bias.zero_()
        self.to(device).eval().requires_grad_(False)
        self.device = torch.device(device)
        self.name = "tiny stand-in"

    def encode(self, x):
        return self.enc(x * 2 - 1)

    def decode(self, z):
        return (self.last(self.dec(z)) + 1) / 2

    def finetune_params(self, scope: str = "last"):
        return list(self.last.parameters()) if scope == "last" else list(self.dec.parameters()) + list(self.last.parameters())

    def state(self, scope: str = "last") -> dict:
        keep = {id(p) for p in self.finetune_params(scope)}
        return {k: v.detach().cpu().clone() for k, v in self.named_parameters() if id(v) in keep}

    def load(self, state: dict) -> None:
        self.load_state_dict(state, strict=False)


def load_vae(kind: str, device) -> PretrainedVAE | TinyVAE:
    return TinyVAE(device) if kind == "tiny" else PretrainedVAE(device=device)


# --------------------------------------------------------------------------- our models


class LatentPCA:
    """PCA of flattened latents (closed form, covariance eigenvectors)."""

    def __init__(self, mean: np.ndarray, comps: np.ndarray, eigvals: np.ndarray, shape):
        self.mean, self.comps, self.eigvals, self.shape = mean, comps, eigvals, tuple(shape)

    @staticmethod
    def fit(z: np.ndarray, k_max: int) -> LatentPCA:
        from scipy.linalg import eigh
        x = z.reshape(len(z), -1).astype(np.float64)
        mean = x.mean(0)
        x -= mean
        cov = x.T @ x / len(x)
        d = cov.shape[0]
        k_max = min(k_max, d, len(z) - 1)
        vals, vecs = eigh(cov, subset_by_index=[d - k_max, d - 1])
        order = np.argsort(vals)[::-1]
        return LatentPCA(mean.astype(np.float32), vecs[:, order].astype(np.float32),
                         vals[order].astype(np.float32), z.shape[1:])

    def __call__(self, z: torch.Tensor, k: int) -> torch.Tensor:
        m = torch.as_tensor(self.mean, device=z.device)
        c = torch.as_tensor(self.comps[:, :k], device=z.device)
        x = z.reshape(len(z), -1) - m
        return ((x @ c) @ c.T + m).reshape(len(z), *self.shape)

    def save(self, path: Path) -> None:
        np.savez(path, mean=self.mean, comps=self.comps, eigvals=self.eigvals, shape=np.array(self.shape))

    @staticmethod
    def load(path: Path) -> LatentPCA:
        z = np.load(path)
        return LatentPCA(z["mean"], z["comps"], z["eigvals"], z["shape"].tolist())


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(8 if c % 8 == 0 else 1, c)


class LatentAE(nn.Module):
    """A small convolutional autoencoder on 4 x v x v latents: v -> v/2 -> v/4 -> k numbers and
    back. Inputs are standardised per channel (training means and sds kept as buffers).
    heads = 2: one shared encoder, one decoder head per person (the swap model, rung e)."""

    def __init__(self, k: int, v: int, c: int = 4, width: int = 128, heads: int = 1):
        super().__init__()
        assert v % 4 == 0, "latent side must divide by 4"
        self.k, self.v, self.c = k, v, c
        w2 = 2 * width
        self.enc = nn.Sequential(nn.Conv2d(c, width, 3, 1, 1), _gn(width), nn.SiLU(),
                                 nn.Conv2d(width, w2, 4, 2, 1), _gn(w2), nn.SiLU(),
                                 nn.Conv2d(w2, w2, 4, 2, 1), _gn(w2), nn.SiLU(),
                                 nn.Flatten(), nn.Linear(w2 * (v // 4) ** 2, k))

        def head():
            return nn.ModuleDict({
                "fc": nn.Linear(k, w2 * (v // 4) ** 2),
                "body": nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(w2, w2, 3, 1, 1), _gn(w2), nn.SiLU(),
                                      nn.Upsample(scale_factor=2), nn.Conv2d(w2, width, 3, 1, 1), _gn(width), nn.SiLU(),
                                      nn.Conv2d(width, c, 3, 1, 1))})
        self.heads = nn.ModuleList([head() for _ in range(heads)])
        self.register_buffer("mu", torch.zeros(1, c, 1, 1))
        self.register_buffer("sd", torch.ones(1, c, 1, 1))

    def set_norm(self, z: np.ndarray) -> None:
        self.mu.copy_(torch.as_tensor(z.mean((0, 2, 3)), dtype=torch.float32).view(1, -1, 1, 1))
        self.sd.copy_(torch.as_tensor(z.std((0, 2, 3)) + 1e-6, dtype=torch.float32).view(1, -1, 1, 1))

    def encode(self, z):
        return self.enc((z - self.mu) / self.sd)

    def decode(self, code, who=0):
        if not isinstance(who, int):                       # per-row heads
            out = torch.empty(len(code), self.c, self.v, self.v, device=code.device)
            for h in range(len(self.heads)):
                m = who == h
                if m.any():
                    out[m] = self.decode(code[m], h)
            return out
        hd = self.heads[who]
        x = hd["fc"](code).view(len(code), -1, self.v // 4, self.v // 4)
        return hd["body"](F.silu(x)) * self.sd + self.mu

    def forward(self, z, who=0):
        return self.decode(self.encode(z), who)


# --------------------------------------------------------------------------- data


def manifest(cache: Path = MAC_DATA / "stage96.npz", root: Path | None = None,
             out: Path | None = None) -> pd.DataFrame:
    """Mac: each row of the stage cache -> its 160 px JPEG and the square the cache cut from it."""
    from . import stage_data as SD
    root = root or SD.ROOT
    z = np.load(cache)
    meta = json.loads(str(z["meta"]))
    rule = SD.StageRule(crop=meta.get("crop", "legacy"))
    idx = SD.load_index(root)
    people = meta["people"]
    rows = []
    for (cid, person), g in idx.groupby(["class_id", "person"]):
        sel = np.flatnonzero((z["class_id"] == cid) & (z["person"] == people.index(person)))
        if not len(sel):
            continue
        t = g["frame_t_s"].to_numpy(float)
        order = np.argsort(t)
        for r in sel:
            j = order[np.clip(np.searchsorted(t[order], float(z["t_s"][r])), 1, len(t) - 1) - 1:][:2]
            j = j[np.argmin(np.abs(t[j] - float(z["t_s"][r])))]
            if abs(t[j] - float(z["t_s"][r])) > 0.01:
                raise SystemExit(f"cache row {r} has no frame in the index")
            src = g.iloc[j]
            x0, y0, side = SD.crop_box(160, float(src["face_w"]), rule)
            rows.append({"row": int(r), "file": src["file"], "x0": x0, "y0": y0, "side": side,
                         "person": person, "class_id": int(cid), "split": SPLITS[int(z["split"][r])],
                         "t_s": float(src["frame_t_s"])})
    m = pd.DataFrame(rows).sort_values("row").reset_index(drop=True)
    assert len(m) == len(z["person"]), (len(m), len(z["person"]))
    out = out or cache.with_name(cache.stem + "_manifest.csv")
    m.to_csv(out, index=False)
    return m


def vae_size(meta: dict) -> int:
    """The VAE's input: the cache's crop square at its native size, rounded to a multiple of 8
    (rule crop: 130 px -> 128; the first build's whole crop: 160)."""
    return 128 if meta.get("crop") == "rule" else 160


@torch.no_grad()
def encode(cache: Path, man: Path, frames: Path, out: Path, vae, batch: int = 64) -> dict:
    """Pod: every cache row's square at the VAE's size, its latent mean, cached once."""
    import cv2

    from .stage_data import crop_stage
    z = np.load(cache)
    meta = json.loads(str(z["meta"]))
    size = vae_size(meta)
    m = pd.read_csv(man)
    imgs = np.zeros((len(m), size, size, 3), np.uint8)
    for i, r in enumerate(m.itertuples()):
        img = cv2.imread(str(frames / r.file), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"missing frame for row {r.row}")
        imgs[i] = crop_stage(img, r.x0, r.y0, r.side, size)
    lat = []
    t0 = time.time()
    for a in range(0, len(imgs), batch):
        x = torch.from_numpy(imgs[a:a + batch]).permute(0, 3, 1, 2).float().div(255).to(vae.device)
        lat.append(vae.encode(x).cpu().numpy().astype(np.float32))
    lat = np.concatenate(lat)
    rows = m["row"].to_numpy()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, images=imgs, latents=lat, row=rows, person=z["person"][rows], split=z["split"][rows],
             class_id=z["class_id"][rows], t_s=z["t_s"][rows],
             meta=np.array(json.dumps({"vae": vae.name, "size": size, "latent": list(lat.shape[1:]),
                                       "crop": meta.get("crop", "legacy"), "cache": cache.name,
                                       "face_box": meta.get("face_box")})))
    return {"frames": len(imgs), "size": size, "latent": list(lat.shape[1:]), "seconds": round(time.time() - t0, 1)}


class Latents:
    def __init__(self, path: Path, device):
        z = np.load(path)
        self.meta = json.loads(str(z["meta"]))
        self.images, self.z = z["images"], z["latents"]
        self.person, self.split, self.row = z["person"].astype(int), z["split"].astype(int), z["row"]
        self.class_id = z["class_id"]
        self.device = device

    def rows(self, split: str, scope: str = "joint") -> np.ndarray:
        m = self.split == SPLITS.index(split)
        if scope != "joint":
            m &= self.person == PEOPLE.index(scope)
        return np.flatnonzero(m)

    def zb(self, ix) -> torch.Tensor:
        return torch.from_numpy(self.z[ix]).to(self.device)

    def xb(self, ix) -> torch.Tensor:
        return torch.from_numpy(self.images[ix]).permute(0, 3, 1, 2).float().div(255).to(self.device)


# --------------------------------------------------------------------------- training


def pixel_loss(xh, x, grad_w: float = 1.0):
    from .train import grad_l1
    return F.mse_loss(xh, x) + grad_w * grad_l1(xh, x)


def _done(d: Path) -> bool:
    return (d / "done.json").exists()


def train_lae(L: Latents, scope: str, k: int, out: Path, epochs: int = 150, lr: float = 1e-3,
              batch: int = 128, heads: int = 1, seed: int = 0, log=print) -> Path:
    """Rung c (heads = 1) or e (heads = 2, scope joint): latent squared error, best on validation."""
    name = ("lswap" if heads == 2 else f"lae_{scope}") + f"_k{k}"
    d = out / name
    if _done(d):
        return d / "best.pt"
    d.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    tr, va = L.rows("train", scope), L.rows("val", scope)
    v = L.z.shape[-1]
    model = LatentAE(k, v, L.z.shape[1], heads=heads).to(L.device)
    model.set_norm(L.z[tr])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    who_all = torch.from_numpy(L.person).to(L.device)
    best, rows_log = math.inf, []
    for ep in range(epochs):
        torch.manual_seed(seed * 1000 + ep)
        for g in opt.param_groups:
            g["lr"] = lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * ep / max(1, epochs - 1))))
        model.train()
        perm = tr[torch.randperm(len(tr)).numpy()]
        tot = 0.0
        for a in range(0, len(perm), batch):
            ix = perm[a:a + batch]
            z = L.zb(ix)
            who = who_all[ix] if heads == 2 else 0
            loss = F.mse_loss((model(z, who) - model.mu) / model.sd, (z - model.mu) / model.sd)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(ix)
        model.eval()
        with torch.no_grad():
            vl = sum(F.mse_loss((model(L.zb(va[a:a + 512]), who_all[va[a:a + 512]] if heads == 2 else 0) - model.mu) / model.sd,
                                (L.zb(va[a:a + 512]) - model.mu) / model.sd, reduction="sum").item()
                     for a in range(0, len(va), 512)) / max(1, len(va) * L.z[0].size)
        row = {"epoch": ep + 1, "train_loss": tot / len(tr), "val_loss": vl}
        rows_log.append(row)
        if vl < best:
            best = vl
            torch.save({"model": model.state_dict(), "k": k, "v": v, "heads": heads, "scope": scope}, d / "best.pt")
    (d / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_log))
    (d / "done.json").write_text(json.dumps({"best_val": best, "epochs": epochs}))
    log(f"{name}: best latent val {best:.4f}")
    return d / "best.pt"


def load_lae(path: Path, device) -> LatentAE:
    st = torch.load(path, map_location="cpu", weights_only=False)
    m = LatentAE(st["k"], st["v"], heads=st["heads"])
    m.load_state_dict(st["model"])
    return m.to(device).eval()


def train_through_decoder(L: Latents, vae, out: Path, name: str, lae: LatentAE | None,
                          tune_lae: bool, tune_decoder: bool, steps: int, lr: float,
                          batch: int = 16, scope: str = "joint", seed: int = 0, log=print) -> Path:
    """The pixel-loss rungs: lae_pix (tune the latent AE through the frozen decoder) and the
    fine-tuning rungs (tune the decoder's last block; lae in front or not)."""
    d = out / name
    if _done(d):
        return d
    d.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    tr, va = L.rows("train", scope), L.rows("val", scope)
    params = []
    if tune_lae:
        lae.train().requires_grad_(True)
        params += list(lae.parameters())
    if tune_decoder:
        dec_params = vae.finetune_params("last")
        for p in dec_params:
            p.requires_grad_(True)
        params += dec_params
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(seed)

    def run(ix):
        z = L.zb(ix)
        if lae is not None:
            z = lae(z)
        return vae.decode(z)

    rows_log, t0 = [], time.time()
    for step in range(steps):
        ix = rng.choice(tr, batch, replace=False)
        loss = pixel_loss(run(ix), L.xb(ix))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 50 == 0 or step + 1 == steps:
            with torch.no_grad():
                vix = va[:256]
                vl = float(np.mean([pixel_loss(run(vix[a:a + 32]), L.xb(vix[a:a + 32])).item()
                                    for a in range(0, len(vix), 32)]))
            rows_log.append({"step": step + 1, "train_loss": loss.item(), "val_loss": vl,
                             "sec": round(time.time() - t0, 1)})
    if tune_lae:
        lae.eval().requires_grad_(False)
        torch.save({"model": lae.state_dict(), "k": lae.k, "v": lae.v, "heads": len(lae.heads), "scope": scope},
                   d / "lae.pt")
    if tune_decoder:
        torch.save(vae.state("last"), d / "decoder_last.pt")
        for p in vae.finetune_params("last"):
            p.requires_grad_(False)
    (d / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_log))
    (d / "done.json").write_text(json.dumps({"steps": steps, "lr": lr, "last": rows_log[-1] if rows_log else None}))
    log(f"{name}: {rows_log[-1] if rows_log else ''}")
    return d


def fit(root: Path, vae, ks=KS, ae_epochs: int = 150, ft_steps: int = 300, pix_steps: int = 2000,
        log=print) -> None:
    out = root / "latent_runs"
    out.mkdir(parents=True, exist_ok=True)
    L = Latents(root / "latent" / "latents.npz", vae.device)
    for scope in SCOPES:                                                     # b
        p = out / f"lpca_{scope}.npz"
        if not p.exists():
            tr = L.rows("train", scope)
            LatentPCA.fit(L.z[tr], max(ks)).save(p)
            log(f"lpca_{scope}: {len(tr)} training frames")
    for scope in SCOPES:                                                     # c
        for k in ks:
            train_lae(L, scope, k, out, epochs=ae_epochs, log=log)
    base = load_lae(out / "lae_joint_k128" / "best.pt", vae.device)          # c, through D
    train_through_decoder(L, vae, out, "lae_pix_joint_k128", base, True, False, pix_steps, 1e-4, log=log)
    vae.load(vae_state_backup := vae.state("last"))                          # d (decoder state kept)
    train_through_decoder(L, vae, out, "vae_ft", None, False, True, ft_steps, 1e-5, log=log)
    vae.load(vae_state_backup)
    base = load_lae(out / "lae_joint_k128" / "best.pt", vae.device)
    train_through_decoder(L, vae, out, "lae_ft_joint_k128", base, False, True, ft_steps, 1e-5, log=log)
    vae.load(vae_state_backup)
    train_lae(L, "joint", 128, out, epochs=ae_epochs, heads=2, log=log)       # e


# --------------------------------------------------------------------------- report


def _to(x: np.ndarray, size: int) -> np.ndarray:
    import cv2
    if x.shape[1] == size:
        return x
    interp = cv2.INTER_AREA if x.shape[1] > size else cv2.INTER_CUBIC
    return np.stack([cv2.resize(f, (size, size), interpolation=interp) for f in x])


def face_feats(x: np.ndarray, box, n: int = 12) -> np.ndarray:
    """Face-box pixels only, n x n, flattened (as evaluate.py's identity check)."""
    import cv2
    s = x.shape[1]
    x0, y0, x1, y1 = (int(round(v * s)) for v in box)
    return np.stack([cv2.resize(f[y0:y1, x0:x1], (n, n), interpolation=cv2.INTER_AREA) for f in x]).reshape(len(x), -1)


class Rungs:
    """Every rung as a function: row indices -> uint8 (N, 96, 96, 3) at the display size."""

    def __init__(self, root: Path, L: Latents, vae, ks=KS, device="cuda"):
        self.root, self.L, self.vae, self.ks, self.device = root, L, vae, ks, device
        self.out = root / "latent_runs"
        self.base_state = vae.state("last")
        self.pca = {s: LatentPCA.load(self.out / f"lpca_{s}.npz") for s in SCOPES
                    if (self.out / f"lpca_{s}.npz").exists()}

    @torch.no_grad()
    def _decode(self, z: torch.Tensor, state: dict | None = None) -> np.ndarray:
        if state is not None:
            self.vae.load(state)
        out = []
        for a in range(0, len(z), 64):
            out.append(self.vae.decode(z[a:a + 64]).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy())
        if state is not None:
            self.vae.load(self.base_state)
        return (np.concatenate(out) * 255 + 0.5).astype(np.uint8)

    @torch.no_grad()
    def latent(self, name: str, ix: np.ndarray, who: int | None = None) -> np.ndarray | None:
        """name: vae | lpca_<scope>_k<k> | lae_<scope>_k<k> | lae_pix_joint_k128 | vae_ft |
        lae_ft_joint_k128 | lswap_k128 (who: the head; default the frame's own person)."""
        L = self.L
        z = L.zb(ix)
        state = None
        if name == "vae":
            pass
        elif name.startswith("lpca_"):
            scope, k = name[5:].rsplit("_k", 1)
            if scope not in self.pca:
                return None
            z = self.pca[scope](z, int(k))
        elif name in ("vae_ft",):
            p = self.out / "vae_ft" / "decoder_last.pt"
            if not p.exists():
                return None
            state = torch.load(p, map_location="cpu")
        else:
            if name == "lae_pix_joint_k128":
                p = self.out / name / "lae.pt"
            elif name == "lae_ft_joint_k128":
                p = self.out / "lae_joint_k128" / "best.pt"
                q = self.out / name / "decoder_last.pt"
                if not q.exists():
                    return None
                state = torch.load(q, map_location="cpu")
            else:
                p = self.out / name / "best.pt"
            if not p.exists():
                return None
            m = load_lae(p, self.device)
            heads = len(m.heads)
            w = torch.from_numpy(L.person[ix]).to(self.device) if who is None else torch.full((len(ix),), who, device=self.device)
            zs = [m(z[a:a + 256], w[a:a + 256] if heads == 2 else 0) for a in range(0, len(z), 256)]
            z = torch.cat(zs)
        return _to(self._decode(z, state), 96)


def model_names(ks=KS) -> list[str]:
    names = ["vae"]
    for s in SCOPES:
        names += [f"lpca_{s}_k{k}" for k in ks] + [f"lae_{s}_k{k}" for k in ks]
    return names + ["lae_pix_joint_k128", "vae_ft", "lae_ft_joint_k128", "lswap_k128"]


PIXEL = ("stage96:pca_k128", "stage96:pca_k512", "stage96:conv_k128", "stage96:dae_k128",
         "stage96:sharp_k128", "stage96:conv_k64", "stage96:conv_k256", "stage48:conv_k128",
         "stage48:pca_k128", "strip48:conv_k128", "strip48:pca_k128")
FIGURE = ("strip48:conv_k128", "stage48:conv_k128", "stage96:conv_k128", "stage96:sharp_k128", "vae",
          "lpca_joint_k128", "lae_joint_k128", "lae_pix_joint_k128", "vae_ft", "lae_ft_joint_k128")


def _scores(y: np.ndarray, ref: np.ndarray) -> dict:
    from .evaluate import image_scores
    sc = image_scores(torch.from_numpy(y).permute(0, 3, 1, 2).float() / 255,
                      torch.from_numpy(ref).permute(0, 3, 1, 2).float() / 255)
    return {k: v.numpy() for k, v in sc.items()}


def report(root: Path, vae, ks=KS, cache: Path | None = None, run_dirs: dict | None = None,
           lipsync: Path | None = None, n_train_check: int = 600, log=print) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .compare import model_fn
    from .project import measure, nn_ratio
    out = root / "latent_eval"
    out.mkdir(parents=True, exist_ok=True)
    device = vae.device
    L = Latents(root / "latent" / "latents.npz", device)
    cz = np.load(cache or root / "data" / "stage96.npz")
    ref_all = cz["images"]                                     # the 96 px cache: the reference
    box = L.meta.get("face_box") or json.loads(str(cz["meta"]))["face_box"]
    R = Rungs(root, L, vae, ks, device)
    test = L.rows("test")
    rng = np.random.default_rng(0)
    trchk = np.sort(rng.choice(L.rows("train"), min(n_train_check, len(L.rows("train"))), replace=False))
    ref = {"test": ref_all[L.row[test]], "train": ref_all[L.row[trchk]]}
    who = {"test": L.person[test], "train": L.person[trchk]}
    run_dirs = run_dirs or {"stage96": root / "runs_stage", "stage48": root / "runs_stage48", "strip48": root / "runs"}
    rows, outs = [], {}

    def add(name, family, split, y):
        for disp in (96, 48):
            yy, rr = (y, ref[split]) if disp == 96 else (_to(y, 48), _to(ref[split], 48))
            sc = _scores(yy, rr)
            for p in (None, 0, 1):
                m = np.ones(len(yy), bool) if p is None else who[split] == p
                if m.any():
                    rows.append({"model": name, "family": family, "split": split, "display": disp,
                                 "person": "all" if p is None else PEOPLE[p], "n": int(m.sum()),
                                 **{k: float(v[m].mean()) for k, v in sc.items()}})

    for name in model_names(ks):
        for split, ix in (("test", test), ("train", trchk)):
            if split == "train" and not (name in FIGURE or name.endswith("_k128")):
                continue
            y = R.latent(name, ix)
            if y is None:
                continue
            add(name, "latent (pretrained VAE)", split, y)
            if split == "test" and name in FIGURE:
                outs[name] = y
        log(f"scored {name}")
    for spec in PIXEL:
        got = model_fn(spec, run_dirs, device=str(device))
        if got is None:
            log(f"{spec}: no weights; skipped")
            continue
        size, f = got
        for split in ("test", "train"):
            x = _to(ref[split], size).astype(np.float32) / 255
            y = (np.clip(f(x), 0, 1) * 255 + 0.5).astype(np.uint8)
            y = _to(y, 96)
            add(spec, "pixel space (ours)", split, y)
            if split == "test" and spec in FIGURE:
                outs[spec] = y
    tab = pd.DataFrame(rows)
    tab["note"] = np.where(tab["person"] == "watson", "same session as his training frames", "")
    tab.to_csv(out / "table.csv", index=False)

    # (i) a person's bottleneck on the other person's frames; (ii) identity check, nearest real
    real = {p: ref_all[L.row[L.rows("train", PEOPLE[p])]] for p in (0, 1)}
    real_sub = {p: real[p][rng.choice(len(real[p]), min(800, len(real[p])), replace=False)] for p in (0, 1)}
    Xtr = np.concatenate([face_feats(real_sub[p], box) for p in (0, 1)])
    ytr = np.concatenate([np.full(len(real_sub[p]), p) for p in (0, 1)])
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(Xtr, ytr)
    ident = []
    for p in (0, 1):
        own = test[L.person[test] == p]
        other = test[L.person[test] == 1 - p]
        for name in [f"lpca_{PEOPLE[p]}_k{k}" for k in ks] + [f"lae_{PEOPLE[p]}_k{k}" for k in ks] + ["vae"]:
            y_own, y_oth = R.latent(name, own), R.latent(name, other)
            if y_own is None:
                continue
            s_own = _scores(y_own, ref_all[L.row[own]])["psnr"].mean()
            s_oth = _scores(y_oth, ref_all[L.row[other]])["psnr"].mean()
            ident.append({"bottleneck": name, "of": PEOPLE[p], "psnr_own": float(s_own),
                          "psnr_other_person": float(s_oth), "drop_db": float(s_own - s_oth)})
    for name in ["vae", "lpca_joint_k128", "lae_joint_k128", "lae_pix_joint_k128", "vae_ft", "lae_ft_joint_k128"]:
        for p in (0, 1):
            ix = test[L.person[test] == p][:300]
            y = R.latent(name, ix)
            if y is None:
                continue
            ident.append({"bottleneck": name, "of": PEOPLE[p], "p_person": float(clf.predict_proba(face_feats(y, box))[:, p].mean()),
                          "nn_ratio": float(np.median(nn_ratio(y, real_sub[p])))})
    for p in (0, 1):
        ix = test[L.person[test] == p][:300]
        y = ref_all[L.row[ix]]
        ident.append({"bottleneck": "real frames", "of": PEOPLE[p],
                      "p_person": float(clf.predict_proba(face_feats(y, box))[:, p].mean()),
                      "nn_ratio": float(np.median(nn_ratio(y, real_sub[p])))})
    sw = []
    for p in (0, 1):                                                  # e: the latent swap
        ix = test[L.person[test] == p][:300]
        y = R.latent("lswap_k128", ix, who=1 - p)
        if y is not None:
            sw.append({"from": PEOPLE[p], "to": PEOPLE[1 - p],
                       "p_target": float(clf.predict_proba(face_feats(y, box))[:, 1 - p].mean())})
            outs.setdefault("lswap_k128 (swap)", {})[p] = y[:4]
    pd.DataFrame(ident).to_csv(out / "identity.csv", index=False)

    # (iii) the pretrained lip-synced frames through our latent models
    lip = []
    if lipsync is not None and Path(lipsync).exists():
        lz = np.load(lipsync)
        frames, lp, clips = lz["frames"], lz["person"], lz["clip"]
        for c in np.unique(clips):
            m = clips == c
            p = int(lp[m][0])
            x = torch.from_numpy(_to(frames[m], L.images.shape[1])).permute(0, 3, 1, 2).float().div(255).to(device)
            with torch.no_grad():
                zc = torch.cat([vae.encode(x[a:a + 64]) for a in range(0, len(x), 64)])
            before = _to(frames[m], 96)
            for name in ("vae", f"lpca_{PEOPLE[p]}_k128", f"lae_{PEOPLE[p]}_k128", "lpca_joint_k128", "lae_joint_k128"):
                if name == "vae":
                    zz = zc
                elif name.startswith("lpca_"):
                    scope = name[5:].rsplit("_k", 1)[0]
                    if scope not in R.pca:
                        continue
                    zz = R.pca[scope](zc, 128)
                else:
                    pth = R.out / name / "best.pt"
                    if not pth.exists():
                        continue
                    with torch.no_grad():
                        zz = load_lae(pth, device)(zc)
                after = _to(R._decode(zz), 96)
                meas = measure(before, after, real=real_sub[p])
                lip.append({"clip": str(c), "person": PEOPLE[p], "model": name, **meas})
        (out / "lipsync.json").write_text(json.dumps(lip, indent=1, default=float))

    pick = []
    for p in (0, 1):
        ix = np.flatnonzero(who["test"] == p)
        pick += list(ix[np.linspace(0, len(ix) - 1, 6).astype(int)[1:-1]])
    keys = [k for k in FIGURE if k in outs]
    np.savez_compressed(out / "samples.npz", original=ref["test"][pick], person=who["test"][pick],
                        columns=np.array(keys), images=np.stack([outs[k][pick] for k in keys], 1),
                        swap=np.concatenate([outs["lswap_k128 (swap)"][p] for p in (0, 1)])
                        if "lswap_k128 (swap)" in outs and len(outs["lswap_k128 (swap)"]) == 2 else np.zeros(0))
    summ = {"vae": vae.name, "latent": L.meta.get("latent"), "size": L.meta.get("size"),
            "test_frames": {PEOPLE[p]: int((who["test"] == p).sum()) for p in (0, 1)},
            "swap": sw, "lipsync_rows": len(lip)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    return summ


# --------------------------------------------------------------------------- Mac: inputs, figure


def lipsync_prep(base: Path | None = None, out: Path | None = None, size: int = 128,
                 pattern: str = "loop_*__gfpgan__g2") -> dict:
    """Mac: the lip-synced clips (AIGEN_*_raw.mp4) as rule crops at `size`, one npz."""
    from talk import lipsync as TL

    from .dataset import RULE
    from .stage_data import crop_stage
    base = base or P3 / "private" / "talk" / "lipsync" / "out" / "latentsync"
    out = out or MAC_DATA / "lipsync_frames.npz"
    det = TL.Yunet()
    frames, person, clip = [], [], []
    for p in PEOPLE:
        for vid in sorted((base / p).glob(f"{pattern}/AIGEN_*_raw.mp4")):
            fr, fps = TL.read_video(vid)
            boxes = TL.smooth_track([det.detect(f) for f in fr])
            for f, b in zip(fr, boxes):
                x, y, w, h = b
                side = RULE.side * h
                crop = crop_stage(np.ascontiguousarray(f[..., ::-1]), x + w / 2 - side / 2,
                                  y + h / 2 - RULE.lift * h - side / 2, side, size)
                frames.append(crop)
                person.append(PEOPLE.index(p))
                clip.append(f"{vid.parent.name}/{vid.stem}")
    np.savez_compressed(out, frames=np.stack(frames), person=np.array(person, np.int8), clip=np.array(clip))
    return {"frames": len(frames), "clips": len(set(clip)), "mb": round(out.stat().st_size / 1e6, 1)}


def figure(ev: Path = MAC_OUT / "latent_eval") -> Path:
    """One figure: held-out frames through every rung, and error against k."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = np.load(ev / "samples.npz")
    cols = ["original"] + [str(c) for c in s["columns"]]
    imgs = np.concatenate([s["original"][:, None], s["images"]], 1)
    tab = pd.read_csv(ev / "table.csv")
    nr, nc = imgs.shape[:2]
    fig = plt.figure(figsize=(1.0 * nc, 1.05 * nr + 3.2))
    gs = fig.add_gridspec(nr + 2, nc, height_ratios=[1] * nr + [0.4, 2.6], hspace=0.06, wspace=0.04)
    short = {"strip48:conv_k128": "conv 48 px\n(strip)", "stage48:conv_k128": "conv 48 px\n(stage)",
             "stage96:conv_k128": "conv 96 px", "stage96:sharp_k128": "conv 96 px\nsharper loss",
             "vae": "pretrained\nVAE alone", "lpca_joint_k128": "latent PCA", "lae_joint_k128": "latent AE",
             "lae_pix_joint_k128": "latent AE\npixel loss", "vae_ft": "VAE, decoder\nfine-tuned",
             "lae_ft_joint_k128": "latent AE +\nfine-tuned dec."}
    for i in range(nr):
        for j in range(nc):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(imgs[i, j], interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(short.get(cols[j], cols[j]) + ("" if j == 0 or cols[j] == "vae" else "\nk=128"),
                             fontsize=6, color="#191919")
            if j == 0:
                ax.set_ylabel(PEOPLE[int(s["person"][i])], fontsize=6)
    ax = fig.add_subplot(gs[nr + 1, :])
    t = tab[(tab["split"] == "test") & (tab["display"] == 96) & (tab["person"] == "all")]
    styles = {"lpca_joint": ("#257de0", "-", "latent PCA (pretrained VAE)"),
              "lae_joint": ("#f47230", "-", "latent AE (pretrained VAE)"),
              "stage96:pca": ("#666666", (0, (4, 3)), "PCA, pixels, 96 px"),
              "stage96:conv": ("#00b894", (0, (4, 3)), "conv AE, pixels, 96 px")}
    for key, (col, ls, lab) in styles.items():
        g = t[t["model"].str.startswith(key + "_k")].copy()
        if not len(g):
            continue
        g["k"] = g["model"].str.rsplit("_k", n=1).str[1].astype(int)
        g = g.sort_values("k")
        ax.plot(g["k"], g["psnr"], ls=ls, color=col, lw=2, marker="o", ms=4, label=lab)
    v = t[t["model"] == "vae"]
    if len(v):
        ax.axhline(float(v["psnr"].iloc[0]), color="#191919", lw=1, ls=(0, (1, 2)),
                   label="pretrained VAE alone (no bottleneck)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("k (numbers per face)")
    ax.set_ylabel("held-out PSNR at 96 px (dB)")
    ax.grid(True, color="#e6e6e6", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    path = ev / "latent_figure.png"
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["manifest", "lipsync-prep", "encode", "fit", "report", "figure"])
    ap.add_argument("--root", type=Path, default=Path.home() / "p3a", help="pod: ~/p3a")
    ap.add_argument("--vae", choices=["sd", "tiny"], default="sd")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ks", default=",".join(map(str, KS)))
    ap.add_argument("--ae-epochs", type=int, default=150)
    ap.add_argument("--ft-steps", type=int, default=300)
    ap.add_argument("--pix-steps", type=int, default=2000)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    ks = tuple(int(k) for k in a.ks.split(","))
    if a.what == "manifest":
        m = manifest(a.cache or MAC_DATA / "stage96.npz", out=a.out)
        print(f"{len(m)} rows; files: {m['file'].nunique()}")
        return 0
    if a.what == "lipsync-prep":
        print(lipsync_prep(out=a.out))
        return 0
    if a.what == "figure":
        print(figure(a.out or MAC_OUT / "latent_eval"))
        return 0
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    vae = load_vae(a.vae, a.device)
    r = a.root
    if a.what == "encode":
        print(encode(a.cache or r / "data" / "stage96.npz", r / "data" / "stage96_manifest.csv",
                     r / "stage_frames", r / "latent" / "latents.npz", vae))
    elif a.what == "fit":
        fit(r, vae, ks, a.ae_epochs, a.ft_steps, a.pix_steps)
    else:
        lip = r / "data" / "lipsync_frames.npz"
        print(json.dumps(report(r, vae, ks, a.cache, lipsync=lip if lip.exists() else None), indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
