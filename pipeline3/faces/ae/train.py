"""Train the ladder of face models on the cached arrays (one run per model and latent size).

    ../.venv/bin/python -m faces.ae.train --models pca,linear,dense,conv,dae,vae --ks 8,16,32,64,128
    ../.venv/bin/python -m faces.ae.train --models swap --ks 128
    ../.venv/bin/python -m faces.ae.train --models conv --ks 64 --limit 3000 --epochs 3   # small

Each run lives in `<out>/<model>_k<k>/`: `log.jsonl` (one JSON line per epoch: train and
validation loss, for the learning curves), `best.pt` (the weights with the lowest validation
loss), `last.pt` (weights, optimiser, epoch: a rerun of the same command continues from it) and
`done.json` when finished (`last.pt` is then deleted to save disk unless --keep-last).
PCA is closed form: `<out>/pca/pca.pt` holds the top 128 components fitted on the training
classes; its log has one line per k.

Randomness is reseeded at the start of every epoch from (seed, epoch), so a resumed run follows
the same path as an uninterrupted one (exactly so on the CPU).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import models as M

HERE = Path(__file__).resolve().parent
P3 = HERE.parents[1]
DATA = P3 / "private" / "faces" / "ae_data" / "faces48.npz"
OUT = P3 / "private" / "faces" / "ae_out" / "runs"

# linear: its small-variance directions converge slowly; 200 epochs on 6,000 images (9,400
# steps) matched PCA (mean cos^2 0.98-0.996), 40 did not (0.55)
EPOCHS = {"linear": 150, "dense": 60, "conv": 60, "dae": 60, "vae": 80, "swap": 200, "sharp": 60}
LR = {"linear": 1e-3, "dense": 1e-3, "conv": 1e-3, "dae": 1e-3, "vae": 1e-3, "swap": 5e-4,
      "sharp": 1e-3}


@dataclass
class Cfg:
    model: str = "conv"
    k: int = 64
    data: str = str(DATA)
    out: str = str(OUT)
    epochs: int = 0                    # 0: the model's default (EPOCHS)
    batch: int = 128
    lr: float = 0.0                    # 0: the model's default (LR); cosine decay to 5%
    seed: int = 0
    limit: int = 0                     # > 0: this many training images (balanced by person)
    max_minutes: float = 0.0           # > 0: stop cleanly after this long; rerun to continue
    device: str = "auto"
    keep_last: bool = False
    ch: tuple = (32, 64, 128, 256)     # conv channels per stage (48 -> 3 x 3)
    hidden: tuple = (512, 256)         # dense hidden layers
    k_max: int = 128                   # PCA components stored
    noise: float = 0.1                 # denoising: Gaussian noise sd (pixel scale 0-1)
    vae_sigma: float = 0.1             # VAE likelihood sd
    beta: float = 1.0                  # VAE KL weight
    l1: float = 1.0                    # sharp: weight of the L1 term (added to the MSE)
    grad: float = 1.0                  # sharp: weight of the multi-scale gradient (edge) term
    # two-decoder model
    in_norm: bool = True               # standardise each input image (colour cue removed)
    face_weight: float = 3.0           # loss weight inside the face ellipse (1 elsewhere)
    rot: float = 8.0                   # augmentation: rotation (degrees), applied to input and
    scale: float = 0.05                # target alike; then a smooth random warp on the input
    shift: float = 0.04                # only (the face-swap recipe)
    flip: float = 0.0                  # mirror (off: no gain on the synthetic test, and it
                                       # would teach each decoder a mirrored person)
    warp: float = 0.05                 # warp amplitude (fraction of the half-side)
    adv: float = 0.0                   # > 0: person critic on z through gradient reversal
                                       # (hurt on the synthetic test; kept for ablation)
    face_box: tuple = field(default=(0.204, 0.192, 0.796, 0.962))

    @property
    def name(self) -> str:
        return "pca" if self.model == "pca" else f"{self.model}_k{self.k}"

    @property
    def run_dir(self) -> Path:
        return Path(self.out) / self.name

    def resolved(self) -> Cfg:
        c = Cfg(**asdict(self))
        c.epochs = self.epochs or EPOCHS.get(self.model, 0)
        c.lr = self.lr or LR.get(self.model, 1e-3)
        c.ch, c.hidden, c.face_box = tuple(self.ch), tuple(self.hidden), tuple(self.face_box)
        return c


ARCH_KEYS = ("model", "k", "ch", "hidden", "in_norm")


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True              # fixed shapes: let cuDNN pick
        torch.backends.cuda.matmul.allow_tf32 = False      # fp32 throughout, as on the Mac:
        torch.backends.cudnn.allow_tf32 = False            # one recipe, float noise only
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------- data


class Data:
    """The cached arrays. Training and validation images go to the device once, as uint8."""

    def __init__(self, path: str | Path, device: torch.device, limit: int = 0, seed: int = 0,
                 splits: tuple[str, ...] = ("train", "val")):
        z = np.load(path)
        self.meta = json.loads(str(z["meta"]))
        images = z["images"]
        self.size = int(images.shape[1])
        self.person = z["person"].astype(np.int64)
        self.split = z["split"].astype(np.int64)
        self.class_id = z["class_id"].astype(np.int64)
        self.speaking = z["speaking"].astype(bool)
        names = self.meta.get("splits", ["train", "val", "test"])
        idx = {s: np.flatnonzero(self.split == names.index(s)) for s in names}
        if limit:
            rng = np.random.default_rng(seed)
            idx["train"] = balanced(idx["train"], self.person, limit, rng)
            for s in ("val", "test"):
                idx[s] = balanced(idx[s], self.person, max(256, limit // 4), rng)
        self.idx = idx
        keep = np.concatenate([idx[s] for s in splits])
        self.rows = keep                                      # device row i = array row keep[i]
        self.pos: dict[str, np.ndarray | None] = dict.fromkeys(names)
        a = 0
        for s in splits:                                      # positions of each split on device
            self.pos[s] = np.arange(a, a + len(idx[s]))
            a += len(idx[s])
        self.images = images                                  # numpy, for PCA and evaluation
        self.x = torch.from_numpy(images[keep]).to(device).permute(0, 3, 1, 2).contiguous()
        self.device = device
        self.who = torch.from_numpy(self.person[keep]).to(device)
        self.face_box = tuple(self.meta.get("face_box", Cfg.face_box))

    def batch(self, pos: torch.Tensor | np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        p = torch.as_tensor(pos, device=self.device).long()
        return self.x[p].float().div_(255.0), self.who[p]

    def train_mean(self) -> torch.Tensor:
        s = torch.zeros(3 * self.size * self.size, dtype=torch.float64)
        pos = self.pos["train"]
        for a in range(0, len(pos), 2048):
            x, _ = self.batch(pos[a:a + 2048])
            s += x.reshape(len(x), -1).sum(0, dtype=torch.float32).cpu().double()
        return (s / len(pos)).float()


def balanced(ix: np.ndarray, person: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Up to n of the rows ix, half from each person where possible, sorted."""
    if n >= len(ix):
        return ix
    groups = [ix[person[ix] == p] for p in np.unique(person[ix])]
    out, left = [], n
    for i, g in enumerate(sorted(groups, key=len)):
        take = min(len(g), left // (len(groups) - i))
        out.append(rng.choice(g, take, replace=False))
        left -= take
    return np.sort(np.concatenate(out))


# --------------------------------------------------------------------------- augmentation


def corrupt(x: torch.Tensor, sd: float, gen: torch.Generator | None = None) -> torch.Tensor:
    """Additive Gaussian noise, clipped to [0, 1]. Always drawn on the CPU (from `gen`, or from
    the global generator that every epoch reseeds), so CUDA, MPS and CPU runs draw the same
    noise."""
    noise = torch.randn(x.shape, generator=gen).to(x.device)
    return (x + sd * noise).clamp_(0, 1)


def face_weights(size: int, box: tuple, weight: float, device) -> torch.Tensor:
    """1 outside, `weight` inside an ellipse inscribed in the face box (soft edge)."""
    x0, y0, x1, y1 = box
    v, u = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij")
    r2 = ((u - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2 + ((v - (y0 + y1) / 2) / ((y1 - y0) / 2)) ** 2
    m = torch.sigmoid((1 - r2) * 8)
    return (1 + (weight - 1) * m).to(device)[None, None]


def augment(x: torch.Tensor, cfg: Cfg) -> tuple[torch.Tensor, torch.Tensor]:
    """The face-swap recipe: a random similarity transform (and flip) applied to input and
    target alike, then a smooth random warp applied to the input only. The decoder learns
    to draw an unwarped face from a distorted one, so it cannot copy pixels through."""
    n, _, h, w = x.shape
    r = torch.rand(n, 6)                                     # CPU, from the epoch seed
    ang = (r[:, 0] * 2 - 1) * math.radians(cfg.rot)
    s = 1 + (r[:, 1] * 2 - 1) * cfg.scale
    tx, ty = (r[:, 2] * 2 - 1) * cfg.shift * 2, (r[:, 3] * 2 - 1) * cfg.shift * 2
    fl = torch.where(r[:, 4] < cfg.flip, -1.0, 1.0)
    cos, sin = torch.cos(ang) * s, torch.sin(ang) * s
    theta = torch.stack([torch.stack([cos * fl, -sin, tx], 1),
                         torch.stack([sin * fl, cos, ty], 1)], 1).to(x.device)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    target = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    if cfg.warp > 0:
        ctrl = (torch.randn(n, 2, 5, 5) * cfg.warp).to(x.device)
        flow = F.interpolate(ctrl, size=(h, w), mode="bicubic", align_corners=True)
        grid = grid + flow.permute(0, 2, 3, 1)
    inp = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return inp, target


# --------------------------------------------------------------------------- one run


def _lr(cfg: Cfg, epoch: int) -> float:
    """Cosine from lr to 5% of it over the run (epoch counts from 0)."""
    t = epoch / max(1, cfg.epochs - 1)
    return cfg.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t)))


def make_model(cfg: Cfg, data: Data) -> torch.nn.Module:
    torch.manual_seed(cfg.seed)
    mean = data.train_mean() if cfg.model in ("linear", "dense") else None
    return M.build(cfg.model, cfg.k, data.size, cfg.ch, mean, cfg.hidden, cfg.in_norm)


def grad_l1(xh: torch.Tensor, x: torch.Tensor, scales: int = 3) -> torch.Tensor:
    """Mean |horizontal and vertical differences of xh - those of x| at 1, 1/2, 1/4 size: an
    edge term that squared error alone does not weigh (it prefers a blur to a slightly
    misplaced edge)."""
    total = 0.0
    for s_ in range(scales):
        if s_:
            xh, x = F.avg_pool2d(xh, 2), F.avg_pool2d(x, 2)
        dx = (xh[..., :, 1:] - xh[..., :, :-1]) - (x[..., :, 1:] - x[..., :, :-1])
        dy = (xh[..., 1:, :] - xh[..., :-1, :]) - (x[..., 1:, :] - x[..., :-1, :])
        total = total + dx.abs().mean() + dy.abs().mean()
    return total / scales


def sharp_loss(xh: torch.Tensor, x: torch.Tensor, cfg: Cfg) -> torch.Tensor:
    """MSE + l1 * L1 + grad * multi-scale gradient L1 (the 'sharper objective' rung)."""
    return F.mse_loss(xh, x) + cfg.l1 * (xh - x).abs().mean() + cfg.grad * grad_l1(xh, x)


def train_loss(model, cfg: Cfg, x, who, wmap) -> tuple[torch.Tensor, dict]:
    name = cfg.model
    if name in ("linear", "dense", "conv"):
        return F.mse_loss(model(x), x), {}
    if name == "sharp":
        xh = model(x)
        return sharp_loss(xh, x, cfg), {"mse": F.mse_loss(xh, x).item()}
    if name == "dae":
        return F.mse_loss(model(corrupt(x, cfg.noise)), x), {}
    if name == "vae":
        rec, kl, xh = model.elbo_terms(x, cfg.vae_sigma)
        d = x[0].numel()
        loss = (rec + cfg.beta * kl).mean() / d
        return loss, {"mse": F.mse_loss(xh, x).item(), "kl": kl.mean().item()}
    if name == "swap":
        inp, tgt = augment(x, cfg)
        z = model.encode(inp)
        xh = model.decode(z, who)
        loss = ((xh - tgt).pow(2) * wmap).mean() / wmap.mean()
        extra = {}
        if cfg.adv > 0:
            logits = model.critic_logits(z, cfg.adv)
            ce = F.cross_entropy(logits, who)
            loss = loss + ce
            extra = {"critic_acc": (logits.argmax(1) == who).float().mean().item()}
        return loss, extra
    raise ValueError(name)


@torch.no_grad()
def validate(model, cfg: Cfg, data: Data, batch: int = 512) -> dict:
    model.eval()
    pos = data.pos["val"]
    gen = torch.Generator().manual_seed(12345)           # fixed noise for the denoiser
    sums: dict[str, float] = {}
    n = 0
    for a in range(0, len(pos), batch):
        x, who = data.batch(pos[a:a + batch])
        b = len(x)
        if cfg.model == "swap":
            xh = model(x, who)
            vals = {"val_mse": F.mse_loss(xh, x, reduction="sum").item() / x[0].numel()}
            vals["val_loss"] = vals["val_mse"]
        elif cfg.model == "dae":
            xn = corrupt(x, cfg.noise, gen)
            vals = {"val_mse": F.mse_loss(model(x), x, reduction="sum").item() / x[0].numel(),
                    "val_mse_noisy": F.mse_loss(model(xn), x, reduction="sum").item() / x[0].numel()}
            vals["val_loss"] = vals["val_mse_noisy"]
        elif cfg.model == "vae":
            eps_gen = torch.Generator().manual_seed(777 + a)
            rec, kl, _ = model.elbo_terms(x, cfg.vae_sigma, eps_gen)
            xh = model(x)
            vals = {"val_mse": F.mse_loss(xh, x, reduction="sum").item() / x[0].numel(),
                    "val_kl": kl.sum().item(),
                    "val_loss": ((rec + cfg.beta * kl).sum() / x[0].numel()).item()}
        elif cfg.model == "sharp":
            xh = model(x)
            vals = {"val_mse": F.mse_loss(xh, x, reduction="sum").item() / x[0].numel(),
                    "val_loss": sharp_loss(xh, x, cfg).item() * b}           # summed over images
        else:
            vals = {"val_mse": F.mse_loss(model(x), x, reduction="sum").item() / x[0].numel()}
            vals["val_loss"] = vals["val_mse"]
        for kk, v in vals.items():
            sums[kk] = sums.get(kk, 0.0) + v
        n += b
    model.train()
    return {kk: v / n for kk, v in sums.items()}


def _batches(cfg: Cfg, data: Data) -> list[torch.Tensor]:
    """Positions of each training batch for this epoch (uses the epoch's seed). The swap model
    draws half of every batch from each person."""
    pos = torch.as_tensor(data.pos["train"])
    if cfg.model != "swap":
        perm = pos[torch.randperm(len(pos))]
        return [perm[a:a + cfg.batch] for a in range(0, len(perm), cfg.batch)]
    who = data.person[data.rows[pos.numpy()]]
    per = [pos[torch.as_tensor(who == p)] for p in (0, 1)]
    steps = max(1, len(pos) // cfg.batch)
    half = cfg.batch // 2
    out = []
    streams = []
    for g in per:
        reps = math.ceil(steps * half / len(g))
        streams.append(torch.cat([g[torch.randperm(len(g))] for _ in range(reps)]))
    for s in range(steps):
        out.append(torch.cat([st[s * half:(s + 1) * half] for st in streams]))
    return out


def run(cfg: Cfg, data: Data | None = None, on_checkpoint=None, verbose: bool = True) -> dict:
    cfg = cfg.resolved()
    device = data.device if data is not None else pick_device(cfg.device)
    if data is None:
        data = Data(cfg.data, device, cfg.limit, cfg.seed)
    out = cfg.run_dir
    out.mkdir(parents=True, exist_ok=True)
    if cfg.model == "pca":
        return run_pca(cfg, data, on_checkpoint, verbose)
    done = out / "done.json"
    if done.exists():
        d = json.loads(done.read_text())
        if d.get("epochs", 0) >= cfg.epochs:
            if verbose:
                print(f"{cfg.name}: finished earlier ({d['epochs']} epochs); skipped", flush=True)
            return d
        raise SystemExit(f"{cfg.name} finished at {d['epochs']} epochs; delete {out} to retrain")
    model = make_model(cfg, data).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    start, best, elapsed = 0, math.inf, 0.0
    last = out / "last.pt"
    if last.exists():
        st = torch.load(last, map_location=device, weights_only=False)
        for k in ARCH_KEYS:
            if _norm(st["cfg"][k]) != _norm(getattr(cfg, k)):
                raise SystemExit(f"{out}: saved run has {k}={st['cfg'][k]}, asked {getattr(cfg, k)}")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start, best, elapsed = st["epoch"], st["best"], st.get("elapsed", 0.0)
        _trim_log(out / "log.jsonl", start)
        if verbose:
            print(f"{cfg.name}: resumed after epoch {start} of {cfg.epochs}", flush=True)
    wmap = face_weights(data.size, data.face_box, cfg.face_weight, device) \
        if cfg.model == "swap" else None
    if verbose and start == 0:
        print(f"{cfg.name}: {M.n_params(model) / 1e6:.2f}M weights, {len(data.pos['train'])} "
              f"train / {len(data.pos['val'])} val images, {cfg.epochs} epochs on {device}",
              flush=True)
    t_run = time.time()
    stopped = ""
    model.train()
    for epoch in range(start, cfg.epochs):
        torch.manual_seed(cfg.seed * 100003 + epoch)
        for g in opt.param_groups:
            g["lr"] = _lr(cfg, epoch)
        t0 = time.time()
        tot, n, extras = 0.0, 0, {}
        for bpos in _batches(cfg, data):
            x, who = data.batch(bpos)
            loss, ex = train_loss(model, cfg, x, who, wmap)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
            n += len(x)
            for kk, v in ex.items():
                extras[kk] = extras.get(kk, 0.0) + v * len(x)
        val = validate(model, cfg, data)
        sec = time.time() - t0
        elapsed += sec
        row = {"epoch": epoch + 1, "train_loss": tot / n, **{f"train_{k}": v / n for k, v in extras.items()},
               **val, "lr": opt.param_groups[0]["lr"], "sec": round(sec, 2)}
        improved = val["val_loss"] < best
        if improved:
            best = val["val_loss"]
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "epoch": epoch + 1,
                        "val": val, "size": data.size}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1,
                    "best": best, "cfg": asdict(cfg), "elapsed": elapsed}, last)
        with (out / "log.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if on_checkpoint:
            on_checkpoint()
        if verbose:
            print(f"{cfg.name} epoch {epoch + 1}/{cfg.epochs}: train {row['train_loss']:.5f} "
                  f"val {val['val_loss']:.5f}{' *' if improved else ''} ({sec:.1f} s)", flush=True)
        if cfg.max_minutes and (time.time() - t_run) / 60 > cfg.max_minutes and epoch + 1 < cfg.epochs:
            stopped = f"time limit of {cfg.max_minutes:g} min reached after epoch {epoch + 1}"
            break
    res = {"run": cfg.name, "best_val": best, "minutes": round(elapsed / 60, 2)}
    if stopped:
        res["stopped"] = stopped
        if verbose:
            print(f"{cfg.name}: {stopped}; rerun to continue", flush=True)
        return res
    res["epochs"] = cfg.epochs
    done.write_text(json.dumps(res, indent=1))
    if not cfg.keep_last:
        last.unlink(missing_ok=True)
    if on_checkpoint:
        on_checkpoint()
    return res


def _norm(v):
    return tuple(v) if isinstance(v, (list, tuple)) else v


def _trim_log(path: Path, upto: int) -> None:
    if not path.exists():
        return
    rows = [ln for ln in path.read_text().splitlines() if ln.strip()]
    keep = [ln for ln in rows if json.loads(ln).get("epoch", 0) <= upto]
    path.write_text("".join(ln + "\n" for ln in keep))


@torch.no_grad()
def run_pca(cfg: Cfg, data: Data, on_checkpoint=None, verbose: bool = True,
            ks: tuple[int, ...] = (8, 16, 32, 64, 128, 256, 512)) -> dict:
    out = cfg.run_dir
    if (out / "done.json").exists():
        if verbose:
            print("pca: fitted earlier; skipped", flush=True)
        return json.loads((out / "done.json").read_text())
    t0 = time.time()
    train_rows = data.rows[data.pos["train"]]
    pca = M.PCA.fit(data.images, cfg.k_max, rows=train_rows)
    torch.save({"model": pca.state_dict(), "cfg": asdict(cfg), "size": data.size,
                "k_max": cfg.k_max}, out / "pca.pt")
    pca = pca.to(data.device)
    lines = []
    for k in ks:
        if k > cfg.k_max:
            continue
        m = pca.with_k(k)
        tot, n = 0.0, 0
        pos = data.pos["val"]
        for a in range(0, len(pos), 1024):
            x, _ = data.batch(pos[a:a + 1024])
            tot += F.mse_loss(m(x), x, reduction="sum").item() / x[0].numel()
            n += len(x)
        lines.append({"k": k, "val_mse": tot / n, "explained": pca.explained(k)})
    (out / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    res = {"run": "pca", "k_max": cfg.k_max, "seconds": round(time.time() - t0, 1),
           "val": lines}
    (out / "done.json").write_text(json.dumps(res, indent=1))
    if on_checkpoint:
        on_checkpoint()
    if verbose:
        for r in lines:
            print(f"pca k={r['k']}: val mse {r['val_mse']:.5f}, explained {r['explained']:.3f}",
                  flush=True)
    return res


# --------------------------------------------------------------------------- CLI


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--models", default="pca,linear,dense,conv,dae,vae",
                    help="comma list of " + ",".join(M.ALL_MODELS))
    ap.add_argument("--ks", default="8,16,32,64,128", help="latent sizes")
    for f in fields(Cfg):
        if f.name in ("model", "k", "face_box"):
            continue
        flag = "--" + f.name.replace("_", "-")
        default = f.default
        if isinstance(default, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=default)
        elif isinstance(default, tuple):
            ap.add_argument(flag, default=",".join(map(str, default)))
        else:
            ap.add_argument(flag, type=type(default), default=default)


def configs(a: argparse.Namespace) -> list[Cfg]:
    out = []
    kw = {}
    for f in fields(Cfg):
        if f.name in ("model", "k", "face_box"):
            continue
        v = getattr(a, f.name)
        if isinstance(f.default, tuple):
            v = tuple(int(s) for s in str(v).split(",") if s)
        kw[f.name] = v
    ks = [int(s) for s in a.ks.split(",") if s]
    for name in [s.strip() for s in a.models.split(",") if s.strip()]:
        if name not in M.ALL_MODELS:
            raise SystemExit(f"unknown model {name}")
        if name == "pca":
            out.append(Cfg(model="pca", k=max(ks), **kw))
            continue
        out.extend(Cfg(model=name, k=k, **kw) for k in ks)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_args(ap)
    a = ap.parse_args(argv)
    cfgs = configs(a)
    device = pick_device(a.device)
    data = Data(a.data, device, a.limit, a.seed)
    print(f"data: {len(data.pos['train'])} train, {len(data.pos['val'])} val images "
          f"({data.size} px) on {device}", flush=True)
    results = []
    for c in cfgs:
        c.face_box = data.face_box
        results.append(run(c, data))
    print(json.dumps(results, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
