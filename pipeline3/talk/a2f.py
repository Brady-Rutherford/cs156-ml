"""Rung 1, the project's own talking model: a short window of audio -> the autoencoder code of
the face at that moment (the part of the code that moves the mouth).

    ../.venv/bin/python -m talk.a2f offset --ae conv_k128      # sound/picture offset, from data
    ../.venv/bin/python -m talk.a2f evaluate --ae conv_k128     # mean / ridge / conv on held-out classes
    ../.venv/bin/python -m talk.a2f fit --ae conv_k128         # final model for talk.generate

Data: the dense bursts with audio (bursts.py): every video frame (24 fps) of 1.2 s and the
audio of +-1.0 s around it, only where this person speaks alone or nobody speaks. Each frame t
of burst b has a code z_t (encoder of the trained autoencoder) and an audio window a_t: 40
log-mel bands every 10 ms, +-200 ms around the frame (41 steps).

The mouth subspace. Within a burst, identity, pose and lighting hardly change, so the
deviation d_t = z_t - mean_b(z) is motion: mouth, blinks, small head movement. Speaking adds
mouth motion. The directions in which speaking bursts vary much more than silent ones are the
generalized eigenvectors of the two within-burst covariances:
        Sigma_speak q = lambda Sigma_silent q,           Q = orth(q_1 .. q_r)   (r = 8)
lambda_j is how many times more variance speaking puts on q_j than silence does.

The models predict y_t = Q^T d_t from a_t, trained by squared error (y standardised):
    mean    y^ = 0: the burst's mean face, no audio (the baseline to beat)
    ridge   y^ = W^T phi(a_t) + c; phi pools the window to 20 bands x 21 steps (420 numbers);
            the penalty is chosen on the validation classes
    conv    a small 1-D convolution net over time (3 dilated layers, 32 channels, ~25k weights)
and a face is z^_t = mean_b(z) + Q y^_t, decoded by the autoencoder.

Evaluation on the autoencoder's own held-out test classes (models fitted on its training
classes, the ridge penalty and the net's stopping epoch chosen on its validation classes):
  latent   MSE of z^ in the mouth subspace, and R^2 = 1 - SSE / SSE(mean)
  pixels   MSE in the mouth box of the decoded frame against the real crop
  sync     within-burst correlation between the mouth cue (faces/ae/evaluate.mouth_feature) of
           the decoded prediction and of the real crop, speaking bursts only; the same with the
           audio window shifted by +-0.2, 0.3, 0.5 s (on the same frames: if shifting does not
           hurt, the model is not using the audio) and with another burst's audio (the null);
           the autoencoder's own reconstruction is the ceiling.
`offset` cross-correlates the speech envelope with the real mouth cue over lags of +-0.3 s.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import bursts as B
from . import common as C

OUT = C.OUT / "a2f"
SR = 16000
WIN, HOP, N_FFT, N_MELS = 400, 160, 512, 40            # 25 ms, 10 ms, 40 bands 60-7600 Hz
CTX = 20                                                # +-20 hops = +-200 ms, 41 steps
SHIFTS = (-0.5, -0.3, -0.2, 0.2, 0.3, 0.5)


# --------------------------------------------------------------------------- audio features


_FB: dict = {}


def logmel(x: np.ndarray, sr: int) -> np.ndarray:
    """(T, 40) log mel power; frame i is centred at (i * HOP + WIN / 2) / SR seconds."""
    from voices import audio as VA
    x = VA.resample(np.asarray(x, np.float32), sr, SR).astype(np.float64)
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)))
    if "fb" not in _FB:
        _FB["fb"] = VA.mel_filterbank(SR, N_FFT, N_MELS, fmin=60.0, fmax=7600.0)
        _FB["win"] = np.hanning(WIN)
    idx = np.arange(0, len(x) - WIN + 1, HOP)[:, None] + np.arange(WIN)[None, :]
    spec = np.abs(np.fft.rfft(x[idx] * _FB["win"], N_FFT, axis=1)) ** 2
    return np.log(spec @ _FB["fb"].T + 1e-6).astype(np.float32)


def window(mel: np.ndarray, tau: np.ndarray, ctx: int = CTX) -> tuple[np.ndarray, np.ndarray]:
    """Windows (n, 40, 2 ctx + 1) of `mel` centred at times tau (s from the audio's start), and
    which of them lie fully inside the audio."""
    c = np.round(tau * SR / HOP - WIN / 2 / HOP).astype(int)
    ok = (c - ctx >= 0) & (c + ctx < len(mel))
    cc = np.clip(c, ctx, max(ctx, len(mel) - ctx - 1))
    idx = cc[:, None] + np.arange(-ctx, ctx + 1)[None, :]
    idx = np.clip(idx, 0, len(mel) - 1)
    return np.transpose(mel[idx], (0, 2, 1)), ok


def pool(w: np.ndarray) -> np.ndarray:
    """Ridge features: 40 bands x 41 steps -> 20 x 21 (means of pairs), flattened."""
    n, F, T = w.shape
    w = w.reshape(n, F // 2, 2, T).mean(2)
    w = np.concatenate([w, w[:, :, -1:]], 2) if T % 2 else w
    return w.reshape(n, F // 2, -1, 2).mean(3).reshape(n, -1)


# --------------------------------------------------------------------------- data


class Bursts:
    """The audio bursts of the cache: codes, frame times, mel per burst, labels."""

    def __init__(self, spec: str, allow_partial: bool = False, need_images: bool = False):
        from voices import audio as VA
        self.bt, arr = B.load_meta()
        self.face = C.Face(spec, allow_partial=allow_partial)
        self.z_all = B.codes(spec, face=self.face)
        self.frame_burst, self.t = arr["burst"], arr["t"]
        bt = self.bt
        self.audio_b = np.flatnonzero(bt["has_audio"].to_numpy() & (bt["n_crops"].to_numpy() >= 20)
                                      & bt["speaking"].notna().to_numpy())
        self.mel = {}
        for b in self.audio_b:
            x, sr = VA.read_wav(bt.at[b, "wav"])
            self.mel[int(b)] = logmel(x, sr)
        self.rows = {int(b): np.flatnonzero(self.frame_burst == b) for b in self.audio_b}
        self.images = None
        if need_images:                     # only the audio bursts' crops are kept (memory)
            keep = np.concatenate(list(self.rows.values()))
            self.pos = np.full(len(self.frame_burst), -1, np.int64)
            self.pos[keep] = np.arange(len(keep))
            full = np.load(B.CACHE / "bursts48.npz")["images"]
            self.images = full[keep]
            del full

    def img(self, rows: np.ndarray) -> np.ndarray:
        return self.images[self.pos[rows]]

    def decode(self, z: np.ndarray, person: np.ndarray) -> np.ndarray:
        """Each row decoded with its person's decoder (the ladder models have one decoder)."""
        out = np.zeros((len(z), 48, 48, 3), np.uint8)
        for p in C.PEOPLE:
            sel = person == p
            if sel.any():
                out[sel] = self.face.decode(z[sel], p)
        return out

    def tau(self, b: int, offset: float = 0.0) -> np.ndarray:
        return self.t[self.rows[b]] - float(self.bt.at[b, "t0"]) + offset

    def split_of(self, b: int) -> str:
        return str(self.bt.at[b, "split"])

    def person_of(self, b: int) -> str:
        return str(self.bt.at[b, "person"])

    def speaking(self, b: int) -> bool:
        return bool(self.bt.at[b, "speaking"])


def burst_means(z: np.ndarray, burst: np.ndarray) -> np.ndarray:
    out = np.zeros_like(z)
    for b in np.unique(burst):
        m = burst == b
        out[m] = z[m].mean(0)
    return out


def mouth_subspace(z: np.ndarray, burst: np.ndarray, speaking: np.ndarray, r: int = 8,
                   eps: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Q (k x r, orthonormal) spanning the top generalized eigenvectors of the within-burst
    covariances (speaking vs silent), and the eigenvalues (variance ratios)."""
    from scipy.linalg import eigh
    d = z - burst_means(z, burst)
    s, q = d[speaking], d[~speaking]
    Ss = s.T @ s / max(1, len(s))
    Sq = q.T @ q / max(1, len(q))
    k = z.shape[1]
    Sq = Sq + eps * np.trace(Sq) / k * np.eye(k)
    w, V = eigh(Ss, Sq)
    order = np.argsort(w)[::-1][:r]
    Q, _ = np.linalg.qr(V[:, order])
    Q *= np.sign(np.sum(Q * V[:, order], 0) + 1e-12)   # keep the eigenvectors' orientation
    return Q.astype(np.float32), w[order].astype(np.float32)


# --------------------------------------------------------------------------- models


def build_net(r: int, ch: int = 32, ctx: int = CTX, p: float = 0.2):
    import torch.nn as nn
    T = 2 * ctx + 1
    return nn.Sequential(
        nn.Conv1d(N_MELS, ch, 5, padding=2), nn.GELU(), nn.Dropout(p),
        nn.Conv1d(ch, ch, 5, padding=4, dilation=2), nn.GELU(), nn.Dropout(p),
        nn.Conv1d(ch, ch, 5, padding=8, dilation=4), nn.GELU(),
        nn.Conv1d(ch, 8, 1), nn.GELU(), nn.Flatten(), nn.Dropout(p), nn.Linear(8 * T, r))


class Model:
    """Everything a prediction needs: the mouth subspace, feature and target scales, the
    ridge weights and the net."""

    def __init__(self, spec: str, Q, mu_f, sd_f, sd_y, ridge=None, net=None, ctx: int = CTX,
                 offset: float = 0.0, lam=None, info=None, act=None, texture=None):
        self.spec, self.Q, self.mu_f, self.sd_f, self.sd_y = spec, Q, mu_f, sd_f, sd_y
        self.ridge, self.net, self.ctx, self.offset = ridge, net, ctx, offset
        self.lam, self.info = lam, info or {}
        self.act = act                      # (W, c): pooled window -> log local mouth energy
        self.texture = texture or []        # unit-RMS mouth trajectories of real speaking bursts

    def activity(self, w_raw: np.ndarray) -> np.ndarray:
        """Predicted log local mouth-motion energy (standardised units) per window."""
        W, c = self.act
        return (pool(self.norm(w_raw)) @ W + c).ravel()

    def norm(self, w: np.ndarray) -> np.ndarray:
        return ((w - self.mu_f[None, :, None]) / self.sd_f[None, :, None]).astype(np.float32)

    def predict(self, w_raw: np.ndarray, kind: str) -> np.ndarray:
        """Standardised mouth coordinates (n, r) from raw windows (n, 40, T)."""
        n = len(w_raw)
        if kind == "mean":
            return np.zeros((n, self.Q.shape[1]), np.float32)
        w = self.norm(w_raw)
        if kind == "ridge":
            W, c = self.ridge
            return pool(w) @ W + c
        import torch
        self.net.eval()
        with torch.no_grad():
            out = [self.net(torch.from_numpy(w[a:a + 1024])).numpy() for a in range(0, n, 1024)]
        return np.concatenate(out) if out else np.zeros((0, self.Q.shape[1]), np.float32)

    def to_latent(self, y_std: np.ndarray) -> np.ndarray:
        return (y_std * self.sd_y) @ self.Q.T

    def save(self, path: Path) -> Path:
        import torch
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"spec": self.spec, "Q": self.Q, "mu_f": self.mu_f, "sd_f": self.sd_f, "sd_y": self.sd_y,
                    "ridge": self.ridge, "net": self.net.state_dict() if self.net is not None else None,
                    "ctx": self.ctx, "offset": self.offset, "lam": self.lam, "info": self.info,
                    "r": int(self.Q.shape[1]), "act": self.act, "texture": self.texture}, path)
        return path

    @staticmethod
    def load(path: Path) -> Model:
        import torch
        st = torch.load(path, map_location="cpu", weights_only=False)
        net = None
        if st["net"] is not None:
            net = build_net(st["r"], ctx=st["ctx"])
            net.load_state_dict(st["net"])
            net.eval()
        return Model(st["spec"], st["Q"], st["mu_f"], st["sd_f"], st["sd_y"], st["ridge"], net, st["ctx"],
                     st["offset"], st["lam"], st["info"], st.get("act"), st.get("texture"))


def gather(D: Bursts, bursts: list[int], Q: np.ndarray, offset: float = 0.0, shift: float = 0.0,
           ctx: int = CTX, audio_from: dict | None = None):
    """Raw windows, targets y = Q^T (z - mean_b z), frame rows and validity for bursts."""
    W, Y, R, OK, BB = [], [], [], [], []
    for b in bursts:
        rows = D.rows[b]
        z = D.z_all[rows]
        d = z - z.mean(0)
        src = audio_from.get(b, b) if audio_from else b
        mel = D.mel[src]
        w, ok = window(mel, D.tau(b, offset + shift), ctx)
        W.append(w)
        Y.append(d @ Q)
        R.append(rows)
        OK.append(ok)
        BB.append(np.full(len(rows), b))
    return (np.concatenate(W), np.concatenate(Y).astype(np.float32), np.concatenate(R),
            np.concatenate(OK), np.concatenate(BB))


def local_energy(y_std: np.ndarray, burst: np.ndarray, half: int = 6) -> np.ndarray:
    """log of the mean squared mouth coordinates over +-half frames (0.25 s), within each burst."""
    e = (y_std ** 2).sum(1)
    out = np.zeros(len(e))
    for b in np.unique(burst):
        m = np.flatnonzero(burst == b)
        v = e[m]
        c = np.concatenate([[0.0], np.cumsum(v)])
        lo = np.clip(np.arange(len(v)) - half, 0, len(v))
        hi = np.clip(np.arange(len(v)) + half + 1, 0, len(v))
        out[m] = (c[hi] - c[lo]) / (hi - lo)
    return np.log(out + 1e-3)


def fit_ridge(F: np.ndarray, Y: np.ndarray, Fv: np.ndarray, Yv: np.ndarray,
              lams=(1, 10, 100, 1e3, 1e4, 1e5)) -> tuple[tuple, float, dict]:
    """Ridge in closed form, the penalty chosen by validation MSE."""
    mf, my = F.mean(0), Y.mean(0)
    Fc, Yc = F - mf, Y - my
    G, H = Fc.T @ Fc, Fc.T @ Yc
    best, scores = None, {}
    for lam in lams:
        Wt = np.linalg.solve(G + lam * np.eye(len(G)), H)
        c = my - mf @ Wt
        mse = float(((Fv @ Wt + c - Yv) ** 2).mean())
        scores[lam] = mse
        if best is None or mse < best[2]:
            best = (Wt.astype(np.float32), c.astype(np.float32), mse, lam)
    return (best[0], best[1]), best[3], scores


def fit_net(Wtr: np.ndarray, Ytr: np.ndarray, Wva: np.ndarray, Yva: np.ndarray, r: int, epochs: int = 20,
            batch: int = 256, lr: float = 2e-3, seed: int = 0, gain_db: float = 6.0, sd_f=None,
            verbose: bool = True):
    """Adam on squared error; random level shifts (+-gain_db, the same for all bands) as
    augmentation; the weights of the best validation epoch are kept."""
    import torch
    torch.manual_seed(seed)
    net = build_net(r)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    Xt, Yt = torch.from_numpy(Wtr), torch.from_numpy(Ytr)
    Xv, Yv = torch.from_numpy(Wva), torch.from_numpy(Yva)
    best, best_state, hist = math.inf, None, []
    g = torch.Generator().manual_seed(seed)
    # a level change of +-gain_db adds the same constant to every log band; in standardised units
    # it is that constant over each band's spread
    unit = torch.from_numpy((gain_db / 10 * math.log(10) / (np.asarray(sd_f) if sd_f is not None
                                                              else np.ones(Wtr.shape[1]))).astype(np.float32))[None, :, None]
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for a in range(0, len(perm), batch):
            i = perm[a:a + batch]
            x = Xt[i] + (torch.rand(len(i), 1, 1, generator=g) * 2 - 1) * unit
            loss = ((net(x) - Yt[i]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(i)
        net.eval()
        with torch.no_grad():
            v = float(((net(Xv) - Yv) ** 2).mean())
        hist.append({"epoch": ep + 1, "train": round(tot / len(Xt), 4), "val": round(v, 4)})
        if v < best:
            best, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
        if verbose:
            print(f"  conv epoch {ep + 1}: train {tot / len(Xt):.4f} val {v:.4f}", flush=True)
    net.load_state_dict(best_state)
    net.eval()
    return net, hist


# --------------------------------------------------------------------------- fit and evaluate


def fit_models(D: Bursts, train: list[int], val: list[int], r: int = 8, offset: float = 0.0, epochs: int = 20,
               verbose: bool = True) -> Model:
    # the subspace from every training-class burst with a label (audio or not)
    lab = D.bt["speaking"].notna().to_numpy() & D.bt["split"].isin(
        sorted({D.split_of(b) for b in train})).to_numpy() & (D.bt["n_crops"].to_numpy() >= 20)
    fr = np.isin(D.frame_burst, np.flatnonzero(lab))
    spk = D.bt["speaking"].fillna(False).astype(bool).to_numpy()[D.frame_burst[fr]]
    Q, ratios = mouth_subspace(D.z_all[fr], D.frame_burst[fr], spk, r)
    Wtr, Ytr, _, oktr, Btr = gather(D, train, Q, offset)
    Wva, Yva, _, okva, Bva = gather(D, val, Q, offset)
    Wtr, Ytr, Wva, Yva, Btr, Bva = Wtr[oktr], Ytr[oktr], Wva[okva], Yva[okva], Btr[oktr], Bva[okva]
    mu_f = Wtr.mean((0, 2))
    sd_f = Wtr.std((0, 2)) + 1e-3
    sd_y = Ytr.std(0) + 1e-6
    m = Model(D.face.spec, Q, mu_f, sd_f, sd_y, offset=offset,
              info={"ratios": ratios.round(2).tolist(), "n_train": int(len(Wtr)), "n_val": int(len(Wva))})
    ntr, nva = m.norm(Wtr), m.norm(Wva)
    del Wtr, Wva
    ys_tr, ys_va = Ytr / sd_y, Yva / sd_y
    m.ridge, m.lam, scores = fit_ridge(pool(ntr), ys_tr, pool(nva), ys_va)
    m.info["ridge_val"] = {str(k): round(v, 4) for k, v in scores.items()}
    if verbose:
        print(f"mouth subspace ratios {m.info['ratios']}; ridge lambda {m.lam:g}; "
              f"{len(ntr)} train / {len(nva)} val frames", flush=True)
    m.net, hist = fit_net(ntr, ys_tr.astype(np.float32), nva, ys_va.astype(np.float32), Q.shape[1], epochs,
                          sd_f=sd_f, verbose=verbose)
    m.info["conv_hist"] = hist
    # the activity model: audio window -> log local mouth-motion energy (ridge, penalty on val)
    a_tr, a_va = local_energy(ys_tr, Btr), local_energy(ys_va, Bva)
    m.act, lam_a, sc = fit_ridge(pool(ntr), a_tr[:, None], pool(nva), a_va[:, None])
    m.info["act_lambda"], m.info["act_val"] = lam_a, {str(k): round(v, 4) for k, v in sc.items()}
    m.info["act_mean_speaking"] = float(np.mean([a_tr[Btr == b].mean() for b in np.unique(Btr) if D.speaking(int(b))]))
    m.info["act_mean_silent"] = float(np.mean([a_tr[Btr == b].mean() for b in np.unique(Btr) if not D.speaking(int(b))]))
    # texture: every training speaking burst's mouth trajectory, scaled to unit RMS
    for b in np.unique(Btr):
        if D.speaking(int(b)):
            y = ys_tr[Btr == b]
            m.texture.append((y / (np.sqrt((y ** 2).sum(1).mean()) + 1e-6)).astype(np.float32))
    if verbose:
        print(f"activity model lambda {lam_a:g}; {len(m.texture)} texture bursts", flush=True)
    return m


def mouth_box_mse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from faces.ae.dataset import RULE
    x0, y0, x1, y1 = RULE.face_box()
    s = a.shape[1]
    my0, my1 = int(round((y0 + 0.70 * (y1 - y0)) * s)), int(round((y0 + 0.92 * (y1 - y0)) * s))
    mx0, mx1 = int(round((x0 + 0.30 * (x1 - x0)) * s)), int(round((x0 + 0.70 * (x1 - x0)) * s))
    d = (a[:, my0:my1, mx0:mx1].astype(np.float32) - b[:, my0:my1, mx0:mx1].astype(np.float32)) / 255
    return (d ** 2).mean((1, 2, 3))


def evaluate(D: Bursts, m: Model, test: list[int], kinds=("mean", "ridge", "conv")) -> dict:
    from .replay import corr, mouth_cue, within
    W, Y, R, OK, BB = gather(D, test, m.Q, m.offset)
    W, Y, R, BB = W[OK], Y[OK], R[OK], BB[OK]
    zbar = burst_means(D.z_all[R], BB)
    real = D.img(R)
    spk = np.array([D.speaking(int(b)) for b in BB])
    person = np.array([D.person_of(int(b)) for b in BB])
    m_real = mouth_cue(real)
    res = {"frames": int(len(R)), "bursts": int(len(np.unique(BB))),
           "speaking_bursts": int(len(np.unique(BB[spk])))}
    rec = D.decode(D.z_all[R], person)                 # ceiling: the autoencoder's own reconstruction
    ceil_m = mouth_cue(rec)
    res["ceiling"] = {"sync_r": round(corr(within(ceil_m[spk], BB[spk]), within(m_real[spk], BB[spk])), 3),
                      "pix_mouth_mse": round(float(mouth_box_mse(rec, real).mean()), 5)}
    per = {}
    for kind in kinds:
        ys = m.predict(W, kind)
        zhat = zbar + m.to_latent(ys)
        dec = D.decode(zhat, person)
        m_dec = mouth_cue(dec)
        y_true = Y / m.sd_y
        sse = ((ys - y_true) ** 2).sum(1)
        row = {"latent_mouth_mse": round(float((((ys - y_true) * m.sd_y) ** 2).mean()), 5),
               "pix_mouth_mse": round(float(mouth_box_mse(dec, real).mean()), 5),
               "pix_mouth_mse_speaking": round(float(mouth_box_mse(dec[spk], real[spk]).mean()), 5),
               "sync_r": round(corr(within(m_dec[spk], BB[spk]), within(m_real[spk], BB[spk])), 3),
               "_sse": sse}
        for p in C.PEOPLE:
            sel = spk & (person == p)
            if sel.sum() > 10:
                row[f"sync_r_{p}"] = round(corr(within(m_dec[sel], BB[sel]), within(m_real[sel], BB[sel])), 3)
        per[kind] = row
    base = per["mean"]["_sse"].sum()
    for kind, row in per.items():
        row["latent_R2"] = round(1 - float(row.pop("_sse").sum() / max(base, 1e-9)), 3)
    res["models"] = per
    # the activity model: does the audio tell how much the mouth moves?
    if m.act is not None:
        from sklearn.metrics import roc_auc_score
        a_true = local_energy(Y / m.sd_y, BB)
        a_hat = m.activity(W)
        ub = np.unique(BB)
        b_hat = np.array([a_hat[BB == b].mean() for b in ub])
        b_spk = np.array([D.speaking(int(b)) for b in ub])
        res["activity"] = {"r_frames": round(corr(a_hat, a_true), 3),
                           "r_within_bursts": round(corr(within(a_hat, BB), within(a_true, BB)), 3),
                           "R2": round(1 - float(((a_hat - a_true) ** 2).sum() / ((a_true - a_true.mean()) ** 2).sum()), 3),
                           "auc_speaking_vs_silent_bursts": round(float(roc_auc_score(b_spk, b_hat)), 3)
                           if 0 < b_spk.sum() < len(b_spk) else None}
    # shifted audio and mismatched audio, on speaking bursts only, for the models with audio
    spk_b = [b for b in test if D.speaking(b)]
    res["shift"] = {}
    for kind in [k for k in kinds if k != "mean"]:
        out = {}
        for sh in SHIFTS:
            W0, _, R0, ok0, B0 = gather(D, spk_b, m.Q, m.offset)
            W1, _, _, ok1, _ = gather(D, spk_b, m.Q, m.offset, shift=sh)
            ok = ok0 & ok1
            r0 = _sync(D, m, kind, W0[ok], R0[ok], B0[ok])
            r1 = _sync(D, m, kind, W1[ok], R0[ok], B0[ok])
            out[f"{sh:+g}s"] = {"r_aligned": r0, "r_shifted": r1, "frames": int(ok.sum())}
        rot = {b: spk_b[(k + 1) % len(spk_b)] for k, b in enumerate(spk_b)}
        Wn, _, Rn, okn, Bn = gather(D, spk_b, m.Q, m.offset, audio_from=rot)
        out["other_burst_audio"] = {"r": _sync(D, m, kind, Wn[okn], Rn[okn], Bn[okn]), "frames": int(okn.sum())}
        res["shift"][kind] = out
    return res


def _sync(D: Bursts, m: Model, kind: str, W: np.ndarray, R: np.ndarray, BB: np.ndarray) -> float:
    from .replay import corr, mouth_cue, within
    if len(R) < 10:
        return float("nan")
    zhat = burst_means(D.z_all[R], BB) + m.to_latent(m.predict(W, kind))
    person = np.array([D.person_of(int(b)) for b in BB])
    dec = D.decode(zhat, person)
    return round(corr(within(mouth_cue(dec), BB), within(mouth_cue(D.img(R)), BB)), 3)


def offset_scan(D: Bursts, max_lag: float = 0.3, step: float = 0.02) -> dict:
    """Pooled within-burst correlation between the speech envelope (log energy of the mel
    window's centre +-20 ms) and the real mouth cue, against the audio's lag."""
    from .replay import corr, mouth_cue, within
    spk_b = [b for b in D.audio_b if D.speaking(int(b)) and D.split_of(int(b)) in ("train", "val")]
    rows = np.concatenate([D.rows[int(b)] for b in spk_b])
    bb = np.concatenate([np.full(len(D.rows[int(b)]), b) for b in spk_b])
    mouth = within(mouth_cue(D.img(rows)), bb)
    out = {}
    for lag in np.arange(-max_lag, max_lag + 1e-9, step):
        env, ok = [], []
        for b in spk_b:
            w, o = window(D.mel[int(b)], D.tau(int(b), lag), 2)
            env.append(np.log(np.exp(w).sum(1)).mean(1))
            ok.append(o)
        env, ok = np.concatenate(env), np.concatenate(ok)
        out[round(float(lag), 3)] = round(corr(within(env, bb)[ok], mouth[ok]), 4)
    best = max(out, key=lambda k: -1 if np.isnan(out[k]) else out[k])
    return {"bursts": len(spk_b), "frames": int(len(rows)), "r_by_lag": out, "best_lag_s": best,
            "best_r": out[best], "note": "positive lag: the audio window is taken later than the frame"}


def split_bursts(D: Bursts) -> dict[str, list[int]]:
    out = {"train": [], "val": [], "test": []}
    for b in D.audio_b:
        s = D.split_of(int(b))
        if s in out:
            out[s].append(int(b))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["offset", "evaluate", "fit"])
    ap.add_argument("--ae", default="conv_k128")
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--offset", type=float, default=None, help="audio lag (s); default: from `offset`")
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args(argv)
    C.threads(2)
    t0 = time.time()
    out = OUT / a.ae
    out.mkdir(parents=True, exist_ok=True)
    D = Bursts(a.ae, a.allow_partial, need_images=a.cmd in ("offset", "evaluate"))
    sp = split_bursts(D)
    print(f"{a.ae}: {len(D.audio_b)} audio bursts (train {len(sp['train'])}, val {len(sp['val'])}, "
          f"test {len(sp['test'])})", flush=True)
    off_p = out / "offset.json"
    if a.cmd == "offset":
        res = offset_scan(D)
        off_p.write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k != "r_by_lag"}), flush=True)
        return 0
    offset = a.offset if a.offset is not None else (json.loads(off_p.read_text())["best_lag_s"] if off_p.exists() else 0.0)
    if a.cmd == "evaluate":
        m = fit_models(D, sp["train"], sp["val"], a.r, offset, a.epochs)
        res = {"ae": a.ae, "offset_s": offset, "r": a.r, "mouth_ratios": m.info["ratios"], "lambda": m.lam,
               "n_train": m.info["n_train"], "n_val": m.info["n_val"],
               "test": evaluate(D, m, sp["test"]), "minutes": round((time.time() - t0) / 60, 2)}
        (out / "evaluate.json").write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps(res["test"]["models"], indent=1), flush=True)
        print(json.dumps(res["test"]["shift"], indent=1), flush=True)
        print(json.dumps(res["test"]["ceiling"]), flush=True)
        print("activity", json.dumps(res["test"].get("activity")), flush=True)
        return 0
    # fit: every class but the test classes trains; validation classes stop the net
    m = fit_models(D, sp["train"], sp["val"], a.r, offset, a.epochs, verbose=False)
    m.info["fitted_on"] = "train classes (val for selection)"
    p = m.save(out / "model.pt")
    print(f"saved {p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
