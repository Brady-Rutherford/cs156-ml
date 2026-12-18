"""Rung 1 at stage resolution: our 96 px autoencoder + our own audio-to-mouth model on the
main-stage runs, with no pretrained model and no restorer.

    ../.venv/bin/python -m talk.stage_a2f build                      # codes of the stage runs (2-4 min)
    ../.venv/bin/python -m talk.stage_a2f evaluate --ae pca_k512 --person brady
    ../.venv/bin/python -m talk.stage_a2f fit --ae pca_k512 --person brady
    ../.venv/bin/python -m talk.stage_a2f line --ae pca_k512 --person brady --wav W.wav --loop loop_brady_s1

Data (private/faces_stage_dense, built by talk.stagedense): every main-stage frame (24 fps) of
the runs in which the person speaks with his own audio (other voices muted), and every 4th frame
of his other runs (silent footage for the contrast below). Each frame is cut to the 96 px stage
cache's square (faces/ae/stage_data.py: 130 px at (15, 5) of the 160 px crop) and encoded by the
stage autoencoder (private/faces/ae_out/runs_stage). Frames the camera-off record covers are
dropped; frames with a hand over the mouth, a coloured overlay, or another voice are kept for
the windows but are never targets.

The method is rung 1's (talk/a2f.py) on this data:
  mouth subspace   Sigma_speak q = lambda Sigma_silent q on within-run deviations z - mean_run(z),
                   r = 8 (the silent covariance is pooled over both people when a person has
                   fewer than 1,500 silent frames: Watson is almost always speaking on stage)
  targets          y = Q^T (z - mean_run z), standardised
  models           mean (0), ridge on the pooled log-mel window (+-200 ms), the 1-D conv net,
                   and the activity model (ridge to log local mouth energy, "how much")
Evaluation: Brady leave-one-class-out over his 7 classes with speech; Watson (one class) 5
folds of contiguous runs. The ridge penalty and the net's epoch are chosen on the next fold.
Measures on held-out frames:
  latent R^2       of y against the run mean
  sync             within-run correlation of the decoded prediction's mouth cue with the real
                   frame's (faces/ae/evaluate.mouth_feature at 96 px), on target frames
  controls         the same with the audio shifted by +-0.3 / +-0.5 s, and with another run's
                   audio; the ceiling is the autoencoder's own reconstruction; `envelope_r` is
                   how well loudness alone tracks the real mouth cue
  activity         r with the local mouth energy, AUC speaking vs silent frames
A line is the person's real listening footage (a seamless loop of stage frames: head motion and
blinks), encoded, with its mouth part held at the loop's mean, plus Q y^ from the audio:
        z_t = z_loop,t - Q Q^T (z_loop,t - mean z_loop) + gain * Q (sd_y * y^_t)
decoded by the stage autoencoder at 96 x 96. gain 1 is what the data supports.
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

from . import a2f as A
from . import common as C

OUT = C.OUT / "stage_a2f"
DENSE = C.PRIV / "faces_stage_dense"
RUNS = C.FACES / "ae_out" / "runs_stage"
SPECS = ("pca_k512", "conv_k256")
SIZE = 96
MIN_SILENT = 1500


def faces(specs=SPECS) -> dict:
    return {s: C.Face(s, runs=RUNS) for s in specs}


def crop96(img_bgr: np.ndarray) -> np.ndarray:
    from faces.ae.stage_data import StageRule, crop_box, crop_stage
    x0, y0, side = crop_box(img_bgr.shape[0], 0.0, StageRule(size=SIZE))
    return crop_stage(img_bgr, x0, y0, side, SIZE)


def cue(imgs: np.ndarray) -> np.ndarray:
    from .replay import mouth_cue
    return mouth_cue(imgs)


# --------------------------------------------------------------------------- build


def build(specs=SPECS, every: int = 4, out: Path = OUT) -> Path:
    """Codes, mouth cues and labels of the stage frames (see the module docstring)."""
    import cv2

    from faces.ae.stage_data import guard, load_index
    C.threads(2)
    t0 = time.time()
    fs = faces(specs)
    idx = load_index(DENSE)
    covered = guard(idx)
    idx = idx[~covered].reset_index(drop=True)
    clips = pd.concat([pd.read_parquet(f) for f in sorted((DENSE / "clips").glob("*.parquet"))], ignore_index=True)
    clips["has_audio"] = clips["audio_file"].notna() & (clips["audio_file"].astype(str) != "")
    clips["key"] = clips["class_id"].astype(str) + "/" + (clips["clip_start_s"] * 1000).round().astype(int).astype(str)
    audio_of = dict(zip(clips["key"], clips["audio_file"].where(clips["has_audio"], "")))
    idx["audio_run"] = idx["clip"].map(lambda k: bool(audio_of.get(k, "")))
    keep = idx["audio_run"] | (idx["k"] % every == 0)
    idx = idx[keep].reset_index(drop=True)
    runs = idx.groupby(["person", "clip"], sort=False).size().reset_index(name="n")
    cols = {k: [] for k in ("person", "class_id", "run", "t", "t0", "k", "speaking", "others", "hand",
                            "overlay", "audio", "cue_real")}
    codes = {s: [] for s in specs}
    cue_rec = {s: [] for s in specs}
    run_rows = []
    for ri, r in enumerate(runs.itertuples()):
        sub = idx[(idx["person"] == r.person) & (idx["clip"] == r.clip)]
        imgs = np.stack([crop96(cv2.imread(str(DENSE / f), cv2.IMREAD_COLOR)) for f in sub["file"]])
        for s, f in fs.items():
            z = f.encode(imgs)
            codes[s].append(z.astype(np.float16))
            cue_rec[s].append(cue(f.decode(z, r.person)).astype(np.float32))
        cols["cue_real"].append(cue(imgs).astype(np.float32))
        cols["person"].append(np.full(len(sub), C.PEOPLE.index(r.person), np.int8))
        cols["class_id"].append(sub["class_id"].to_numpy(np.int32))
        cols["run"].append(np.full(len(sub), ri, np.int32))
        cols["t"].append(sub["frame_t_s"].to_numpy(np.float64))
        cols["t0"].append(np.full(len(sub), float(sub["frame_t_s"].min())))
        cols["k"].append(sub["k"].to_numpy(np.int32))
        cols["speaking"].append(sub["speaking"].fillna(False).to_numpy(bool))
        cols["others"].append(sub["others_speaking"].fillna(False).to_numpy(bool))
        cols["hand"].append(sub["hand_over_mouth"].fillna(False).to_numpy(bool))
        cols["overlay"].append(sub["overlay"].fillna(False).to_numpy(bool) if "overlay" in sub else np.zeros(len(sub), bool))
        cols["audio"].append(sub["audio_run"].to_numpy(bool))
        run_rows.append({"run": ri, "person": r.person, "clip": r.clip, "class_id": int(sub["class_id"].iloc[0]),
                         "frames": len(sub), "audio_file": audio_of.get(r.clip, "")})
        if ri % 40 == 0:
            print(f"  run {ri + 1}/{len(runs)}  {time.time() - t0:.0f} s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.concatenate(v) for k, v in cols.items()}
    for s in specs:
        arrays[f"z_{s}"] = np.concatenate(codes[s])
        arrays[f"cue_rec_{s}"] = np.concatenate(cue_rec[s])
    p = out / "frames.npz"
    np.savez(p, **arrays, meta=np.array(json.dumps({"specs": list(specs), "runs_dir": str(RUNS), "every": every,
                                                     "size": SIZE, "built": time.strftime("%Y-%m-%d %H:%M")})))
    pd.DataFrame(run_rows).to_parquet(out / "runs.parquet", index=False)
    n_audio = arrays["audio"]
    print(json.dumps({"frames": int(len(arrays["run"])), "audio_frames": int(n_audio.sum()),
                      "runs": len(runs), "minutes": round((time.time() - t0) / 60, 2)}), flush=True)
    return p


# --------------------------------------------------------------------------- data


class Stage:
    """The built frames of one person under one autoencoder, with the run audio."""

    def __init__(self, spec: str, person: str, out: Path = OUT):
        from voices import audio as VA
        z = np.load(out / "frames.npz")
        self.runs = pd.read_parquet(out / "runs.parquet").set_index("run")
        me = z["person"] == C.PEOPLE.index(person)
        self.person, self.spec = person, spec
        self.z = z[f"z_{spec}"][me].astype(np.float32)
        for k in ("class_id", "run", "t", "t0", "k", "speaking", "others", "hand", "overlay", "audio", "cue_real"):
            setattr(self, k, z[k][me])
        self.cue_rec = z[f"cue_rec_{spec}"][me]
        other = ~me
        self.silent_other = (z[f"z_{spec}"][other].astype(np.float32), z["run"][other],
                             ~z["speaking"][other] & ~z["others"][other])
        self.target = self.audio & ~self.others & ~self.hand & ~self.overlay
        self.mel, self.wav = {}, {}
        for r in np.unique(self.run[self.audio]):
            x, sr = VA.read_wav(DENSE / self.runs.at[int(r), "audio_file"])
            self.wav[int(r)] = (x, sr)
            self.mel[int(r)] = A.logmel(x, sr)
        self.audio_runs = np.array(sorted(self.mel))

    def folds(self) -> list[np.ndarray]:
        """Lists of runs: by class when the person has 3 or more classes with speech, else 5
        contiguous blocks of runs in time order."""
        cls = self.runs.loc[self.audio_runs, "class_id"].to_numpy()
        if len(np.unique(cls)) >= 3:
            return [self.audio_runs[cls == c] for c in np.unique(cls)]
        order = self.audio_runs[np.argsort([self.t0[self.run == r][0] for r in self.audio_runs])]
        return [b for b in np.array_split(order, 5) if len(b)]

    def rows(self, runs) -> np.ndarray:
        return np.flatnonzero(np.isin(self.run, runs) & self.audio)

    def windows(self, rows: np.ndarray, shift: float = 0.0, offset: float = 0.0, audio_from: dict | None = None):
        W, OK = [], []
        for r in np.unique(self.run[rows]):
            m = rows[self.run[rows] == r]
            src = audio_from.get(int(r), int(r)) if audio_from else int(r)
            tau = self.t[m] - self.t0[m] + offset + shift
            w, ok = A.window(self.mel[src], tau)
            W.append(w)
            OK.append(ok)
        order = np.concatenate([rows[self.run[rows] == r] for r in np.unique(self.run[rows])])
        return order, np.concatenate(W), np.concatenate(OK)

    def run_means(self) -> np.ndarray:
        out = np.zeros_like(self.z)
        for r in np.unique(self.run):
            m = self.run == r
            out[m] = self.z[m].mean(0)
        return out


def mouth_projector(face: C.Face, lam_out: float = 20.0, eps: float = 1e-4) -> np.ndarray:
    """P (k x k): the code change whose decoded picture matches a code change's picture in the
    mouth and jaw region and changes as little as possible elsewhere,
        P = (D^T W D + eps I)^-1 D^T W_in D,   W = W_in + lam_out W_out (pixel weights),
    D the PCA decoder's columns (linear decoders only). W_in is a feathered box over the lower
    middle of the face box (x 22-78%, y 62-100% of it)."""
    from . import versus as V
    if not hasattr(face.model, "components"):
        raise SystemExit(f"{face.spec}: the mouth projector needs a linear (PCA) decoder")
    D = face.model.components[:, :face.k].double().numpy()            # (3 H W, k), channel-first
    s = face.size
    x0, y0, x1, y1 = V.geometry(s)["face_box"]
    w, h = x1 - x0, y1 - y0
    v, u = (np.mgrid[0:s, 0:s] + 0.5) / s
    f = 0.03

    def ramp(a, lo, hi):
        return np.clip((a - lo) / f + 0.5, 0, 1) * np.clip((hi - a) / f + 0.5, 0, 1)
    m_in = ramp(u, x0 + 0.22 * w, x0 + 0.78 * w) * ramp(v, y0 + 0.62 * h, min(1.0, y1 + 0.02))
    w_in = np.tile(m_in.ravel(), 3)
    w_all = w_in + lam_out * (1 - w_in)
    G = D.T @ (D * w_all[:, None]) + eps * np.eye(D.shape[1])
    return np.linalg.solve(G, D.T @ (D * w_in[:, None])).astype(np.float32)


_P: dict = {}


def subspace(S: Stage, train_runs: np.ndarray, r: int = 8, mode: str = "mouth") -> tuple[np.ndarray, np.ndarray, int]:
    """Q from the person's frames of the training runs' classes (audio runs and sampled other
    runs), speaking vs silent; the silent side pooled over both people if the person has too few.
    mode "mouth" (linear decoders): on the mouth part of each code change (mouth_projector), so
    Q moves the mouth and jaw only; "contrast": on the whole code (rung 1 at 48 px)."""
    held = np.setdiff1d(S.audio_runs, train_runs)
    held_cls = set(S.runs.loc[held, "class_id"]) - set(S.runs.loc[train_runs, "class_id"])
    own = ~np.isin(S.class_id, sorted(held_cls)) & ~np.isin(S.run, held) & ~S.hand & ~S.overlay
    spk = own & S.speaking & ~S.others                # never a held-out run or a held-out class
    sil = own & ~S.speaking & ~S.others
    use = spk | sil
    z, run, lab = S.z[use], S.run[use], spk[use]
    n_sil = int(sil.sum())
    if n_sil < MIN_SILENT:
        zo, ro, so = S.silent_other
        z = np.concatenate([z, zo[so]])
        run = np.concatenate([run, ro[so] + 10_000_000])
        lab = np.concatenate([lab, np.zeros(int(so.sum()), bool)])
    if mode == "mouth":
        if S.spec not in _P:
            _P[S.spec] = mouth_projector(C.Face(S.spec, runs=RUNS))
        z = z @ _P[S.spec].T
    Q, ratios = A.mouth_subspace(z, run, lab, r)
    return Q, ratios, n_sil


# --------------------------------------------------------------------------- fit and evaluate


def fit(S: Stage, train_runs, val_runs, r: int = 8, epochs: int = 15, offset: float = 0.0,
        lam=None, n_epochs: int | None = None, verbose: bool = False, mode: str = "mouth") -> A.Model:
    """A rung 1 Model (talk/a2f.py) on the training runs; penalty and epochs chosen on val_runs
    (or given)."""
    Q, ratios, n_sil = subspace(S, train_runs, r, mode)
    zbar = S.run_means()
    tr, va = S.rows(train_runs), S.rows(val_runs if len(val_runs) else train_runs)
    tr_o, Wtr, oktr = S.windows(tr, offset=offset)
    va_o, Wva, okva = S.windows(va, offset=offset)
    mtr, mva = oktr & S.target[tr_o], okva & S.target[va_o]
    Ytr = (S.z[tr_o] - zbar[tr_o]) @ Q
    Yva = (S.z[va_o] - zbar[va_o]) @ Q
    mu_f, sd_f = Wtr[mtr].mean((0, 2)), Wtr[mtr].std((0, 2)) + 1e-3
    sd_y = Ytr[mtr].std(0) + 1e-6
    m = A.Model(S.spec, Q, mu_f, sd_f, sd_y, offset=offset,
                info={"ratios": ratios.round(2).tolist(), "silent_frames_own": n_sil, "subspace": mode,
                      "n_train": int(mtr.sum()),
                      "n_val": int(mva.sum())})
    ntr, nva = m.norm(Wtr[mtr]), m.norm(Wva[mva])
    ys_tr, ys_va = (Ytr[mtr] / sd_y).astype(np.float32), (Yva[mva] / sd_y).astype(np.float32)
    if lam is None:
        m.ridge, m.lam, sc = A.fit_ridge(A.pool(ntr), ys_tr, A.pool(nva), ys_va, lams=(10, 100, 1e3, 1e4, 1e5, 1e6))
        m.info["ridge_val"] = {str(k): round(v, 4) for k, v in sc.items()}
    else:
        m.ridge, m.lam, _ = A.fit_ridge(A.pool(ntr), ys_tr, A.pool(ntr[:2]), ys_tr[:2], lams=(lam,))
    m.net, hist = A.fit_net(ntr, ys_tr, nva, ys_va, Q.shape[1], n_epochs or epochs, sd_f=sd_f, verbose=verbose)
    m.info["conv_hist"] = hist
    m.info["conv_best_epoch"] = int(np.argmin([h["val"] for h in hist]) + 1)
    rb = S.run[tr_o][mtr]
    a_tr = A.local_energy(ys_tr, rb)
    a_va = A.local_energy(ys_va, S.run[va_o][mva])
    if lam is None:
        m.act, lam_a, _ = A.fit_ridge(A.pool(ntr), a_tr[:, None], A.pool(nva), a_va[:, None], lams=(10, 100, 1e3, 1e4, 1e5, 1e6))
    else:
        m.act, lam_a, _ = A.fit_ridge(A.pool(ntr), a_tr[:, None], A.pool(ntr[:2]), a_tr[:2, None], lams=(lam,))
    m.info["act_lambda"] = lam_a
    spk = S.speaking[tr_o][mtr]
    m.info["act_mean_speaking"] = float(a_tr[spk].mean()) if spk.any() else float(a_tr.mean())
    m.info["act_mean_silent"] = float(a_tr[~spk].mean()) if (~spk).any() else float(a_tr.min())
    for rr in np.unique(rb):                         # texture: real speaking mouth motion, unit RMS
        sel = (rb == rr) & spk
        if sel.sum() >= 24:
            y = ys_tr[sel]
            m.texture.append((y / (np.sqrt((y ** 2).sum(1).mean()) + 1e-6)).astype(np.float32))
    return m


def direct_cue(S: Stage, m: A.Model, train, val, test, offset: float, shifts, afrom: dict):
    """The plainest test of "is the mouth's timing learnable": ridge from the audio window to the
    real frame's mouth cue (within-run), penalty on val; predictions on the test runs with the
    audio aligned, shifted, and from another run."""
    from .replay import within

    def feats(runs, **kw):
        o, W, ok = S.windows(S.rows(runs), offset=offset, **kw)
        mk = ok & S.target[o]
        return o[mk], A.pool(m.norm(W[mk]))
    otr, Ftr = feats(train)
    ova, Fva = feats(val)
    ytr, yva = within(S.cue_real[otr], S.run[otr]), within(S.cue_real[ova], S.run[ova])
    sd = ytr.std() + 1e-9
    (W, c), lam, _ = A.fit_ridge(Ftr, (ytr / sd)[:, None], Fva, (yva / sd)[:, None],
                                 lams=(10, 100, 1e3, 1e4, 1e5, 1e6))
    out = {}
    for key, kw in [("aligned", {})] + [(f"{s:+g}", {"shift": s}) for s in shifts] + [("null", {"audio_from": afrom})]:
        o, F = feats(test, **kw)
        out[key] = ((F @ W + c).ravel(), S.cue_real[o], S.run[o])
    return out, lam


def predicted_cue(S: Stage, face: C.Face, m: A.Model, rows, y_std, zbar) -> np.ndarray:
    z = zbar[rows] + m.to_latent(y_std)
    out = []
    for a in range(0, len(z), 512):
        out.append(cue(face.decode(z[a:a + 512].astype(np.float32), S.person)))
    return np.concatenate(out)


def evaluate(spec: str, person: str, r: int = 8, epochs: int = 15, offset: float | None = None,
             shifts=(-0.5, -0.3, 0.3, 0.5), mode: str = "mouth") -> dict:
    from .lipsync import sync_scores  # noqa: F401  (same family of measures)
    from .replay import corr, within
    C.threads(2)
    t_start = time.time()
    S = Stage(spec, person)
    face = C.Face(spec, runs=RUNS)
    zbar = S.run_means()
    folds = S.folds()
    if offset is None:
        offset = offset_scan(S)["best_lag_s"]
    res = {"spec": spec, "person": person, "offset_s": offset, "folds": [], "r": r, "subspace": mode}
    pooled = {k: [] for k in ("real", "rec", "sub", "mean", "ridge", "conv", "act", "act_target", "spk", "run", "env")}
    direct: dict = {}
    shifted = {f"{k}{s:+g}": [] for k in ("ridge", "conv") for s in shifts}
    shifted.update({"ridge_null": [], "conv_null": []})
    shifted_real = {k: [] for k in shifted}
    shifted_run = {k: [] for k in shifted}
    for i, test in enumerate(folds):
        val = folds[(i + 1) % len(folds)]
        train = np.concatenate([f for j, f in enumerate(folds) if j != i and j != (i + 1) % len(folds)])
        m = fit(S, train, val, r, epochs, offset, mode=mode)
        te_o, Wte, okte = S.windows(S.rows(test), offset=offset)
        mt = okte & S.target[te_o]
        rows = te_o[mt]
        nte = m.norm(Wte[mt])
        y_true = ((S.z[rows] - zbar[rows]) @ m.Q) / m.sd_y
        preds = {"ridge": m.predict(Wte[mt], "ridge"), "conv": m.predict(Wte[mt], "conv")}
        sse0 = float((y_true ** 2).sum())
        fold = {"test_runs": len(test), "frames": int(len(rows)), "train_frames": m.info["n_train"],
                "classes": sorted({int(c) for c in S.runs.loc[test, "class_id"]}),
                "ratios": m.info["ratios"][:3], "lambda": m.lam, "conv_epoch": m.info["conv_best_epoch"]}
        for k, p in preds.items():
            fold[f"R2_{k}"] = round(1 - float(((p - y_true) ** 2).sum()) / sse0, 4)
            pooled[k].append(predicted_cue(S, face, m, rows, p, zbar))
        pooled["mean"].append(predicted_cue(S, face, m, rows, np.zeros_like(y_true), zbar))
        pooled["real"].append(S.cue_real[rows])
        pooled["rec"].append(S.cue_rec[rows])
        pooled["act"].append(m.activity(Wte[mt]))
        pooled["act_target"].append(A.local_energy(y_true, S.run[rows]))
        pooled["spk"].append(S.speaking[rows])
        pooled["run"].append(S.run[rows])
        pooled["env"].append(envelope_at(S, rows, offset))
        fold["sync_ridge"] = round(corr(within(pooled["ridge"][-1], S.run[rows]), within(S.cue_real[rows], S.run[rows])), 3)
        fold["sync_conv"] = round(corr(within(pooled["conv"][-1], S.run[rows]), within(S.cue_real[rows], S.run[rows])), 3)
        # how much of the real mouth cue lives in the subspace at all (the real code, projected)
        zs = zbar[rows] + ((S.z[rows] - zbar[rows]) @ m.Q) @ m.Q.T
        pooled["sub"].append(np.concatenate([cue(face.decode(zs[a:a + 512].astype(np.float32), person))
                                             for a in range(0, len(zs), 512)]))
        rr = np.unique(S.run[rows])
        donors = np.setdiff1d(S.audio_runs, rr)
        afrom = {int(x): int(np.random.default_rng(i).choice(donors)) for x in rr}
        dc, fold["direct_lambda"] = direct_cue(S, m, train, val, test, offset, shifts, afrom)
        for key, v in dc.items():
            direct.setdefault(key, []).append(v)
        # controls: the same frames, the audio shifted, or another run's audio
        for s in shifts:
            so, Ws, oks = S.windows(S.rows(test), shift=s, offset=offset)
            ms = oks & S.target[so]
            for k in ("ridge", "conv"):
                p = m.predict(Ws[ms], k)
                shifted[f"{k}{s:+g}"].append(predicted_cue(S, face, m, so[ms], p, zbar))
                shifted_real[f"{k}{s:+g}"].append(S.cue_real[so[ms]])
                shifted_run[f"{k}{s:+g}"].append(S.run[so[ms]])
        so, Ws, oks = S.windows(S.rows(test), audio_from=afrom, offset=offset)
        ms = oks & S.target[so]
        for k in ("ridge", "conv"):
            p = m.predict(Ws[ms], k)
            shifted[f"{k}_null"].append(predicted_cue(S, face, m, so[ms], p, zbar))
            shifted_real[f"{k}_null"].append(S.cue_real[so[ms]])
            shifted_run[f"{k}_null"].append(S.run[so[ms]])
        res["folds"].append(fold)
        print(json.dumps(fold), f"{time.time() - t_start:.0f} s", flush=True)
    P = {k: np.concatenate(v) for k, v in pooled.items()}
    run = P["run"]
    wr = within(P["real"], run)

    def sync(x, mask=None):
        mk = np.ones(len(x), bool) if mask is None else mask
        return round(corr(within(x, run)[mk], wr[mk]), 3)
    out = {"frames": int(len(run)), "speaking_frames": int(P["spk"].sum()),
           "ceiling_reconstruction": sync(P["rec"]), "subspace_share_of_cue_r": sync(P["sub"]), "mean": sync(P["mean"]),
           "ridge": sync(P["ridge"]), "conv": sync(P["conv"]),
           "ridge_speaking": sync(P["ridge"], P["spk"]), "conv_speaking": sync(P["conv"], P["spk"]),
           "envelope_r": round(corr(within(P["env"], run), wr), 3),
           "envelope_r_speaking": round(corr(within(P["env"], run)[P["spk"]], wr[P["spk"]]), 3),
           "R2_ridge": round(float(np.average([f["R2_ridge"] for f in res["folds"]],
                                              weights=[f["frames"] for f in res["folds"]])), 4),
           "R2_conv": round(float(np.average([f["R2_conv"] for f in res["folds"]],
                                             weights=[f["frames"] for f in res["folds"]])), 4)}
    for k in shifted:
        x, rl, rn = (np.concatenate(shifted[k]), np.concatenate(shifted_real[k]), np.concatenate(shifted_run[k]))
        out[f"sync_{k}"] = round(corr(within(x, rn), within(rl, rn)), 3)
    for key, parts in direct.items():                # audio -> the real mouth cue itself
        x, rl, rn = (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                     np.concatenate([p[2] for p in parts]))
        out[f"direct_cue_{key}"] = round(corr(within(x, rn), within(rl, rn)), 3)
    a, at, spk = P["act"], P["act_target"], P["spk"]
    out["activity_r"] = round(corr(a, at), 3)
    out["activity_R2"] = round(1 - float(((a - at) ** 2).sum() / ((at - at.mean()) ** 2).sum()), 3)
    out["activity_auc_speaking"] = round(auc(a[spk], a[~spk]), 3) if (~spk).any() and spk.any() else None
    res["test"] = out
    res["minutes"] = round((time.time() - t_start) / 60, 2)
    p = OUT / spec / f"evaluate_{person}_{mode}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))
    return res


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    from scipy.stats import rankdata
    x = np.concatenate([pos, neg])
    rk = rankdata(x)
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def envelope_at(S: Stage, rows: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """Log energy of the run audio in 40 ms around each frame's time."""
    out = np.zeros(len(rows))
    for i, rw in enumerate(rows):
        x, sr = S.wav[int(S.run[rw])]
        c = int((S.t[rw] - S.t0[rw] + offset) * sr)
        seg = x[max(0, c - int(0.02 * sr)):c + int(0.02 * sr)]
        out[i] = np.log(np.mean(seg ** 2) + 1e-8) if len(seg) else np.log(1e-8)
    return out


def offset_scan(S: Stage, max_lag: float = 0.3, step: float = 1 / 24) -> dict:
    """Within-run correlation of the real mouth cue with the speech envelope, audio lagged."""
    from .replay import corr, within
    rows = np.flatnonzero(S.target)
    wr = within(S.cue_real[rows], S.run[rows])
    rs = {}
    n = int(round(max_lag / step))
    for lag in np.arange(-n, n + 1) * step:
        rs[round(float(lag), 3)] = corr(within(envelope_at(S, rows, lag), S.run[rows]), wr)
    best = max(rs, key=lambda k: rs[k])
    return {"best_lag_s": best if abs(best) <= 0.1 else 0.0, "best_r": round(rs[best], 3),
            "r_at_0": round(rs.get(0.0, float("nan")), 3), "scan": {str(k): round(v, 3) for k, v in rs.items()}}


def fit_final(spec: str, person: str, epochs: int | None = None, mode: str = "mouth") -> Path:
    """The model for generation: every run with speech; the penalty and epochs from evaluate."""
    C.threads(2)
    ev = json.loads((OUT / spec / f"evaluate_{person}_{mode}.json").read_text())
    lam = float(np.median([f["lambda"] for f in ev["folds"]]))
    ep = epochs or int(np.median([f["conv_epoch"] for f in ev["folds"]]))
    S = Stage(spec, person)
    m = fit(S, S.audio_runs, np.array([], int), ev["r"], ep, ev["offset_s"], lam=lam, n_epochs=ep, mode=mode)
    m.info.update({"person": person, "lambda_from_cv": lam, "epochs_from_cv": ep, "runs_dir": str(RUNS)})
    return m.save(OUT / spec / f"model_{person}_{mode}.pt")


# --------------------------------------------------------------------------- generation


def loop_codes(face: C.Face, loop: str, person: str, n: int) -> np.ndarray:
    """The listening loop (lipsync/in/<person>/<loop>/clip.mp4, stage frames at 25 fps) at 24
    fps, cut like the stage cache and encoded; repeated (it is seamless) to n frames."""
    from .lipsync import IN, read_video, resample_frames
    frames, fps = read_video(IN / person / loop / "clip.mp4", max_side=10_000)
    frames = resample_frames(frames, fps, C.FPS)
    imgs = np.stack([crop96(np.ascontiguousarray(f[..., ::-1])) for f in frames])
    z = face.encode(imgs)
    reps = int(math.ceil(n / len(z)))
    return np.concatenate([z] * reps)[:n]


def line_frames(spec: str, person: str, wav: Path, loop: str, kind: str = "gate", gain: float = 1.0,
                seed: int = 0, mode: str = "mouth") -> tuple[np.ndarray, dict]:
    from voices import audio as VA
    m = A.Model.load(OUT / spec / f"model_{person}_{mode}.pt")
    face = C.Face(spec, runs=RUNS)
    x, sr = VA.read_wav(wav)
    n = int(math.ceil(len(x) / sr * C.FPS - 1e-9))
    pad = 0.3
    xp = np.concatenate([np.zeros(int(pad * sr), np.float32), x, np.zeros(int(pad * sr), np.float32)])
    mel = A.logmel(xp, sr)
    w, _ = A.window(mel, np.arange(n) / C.FPS + pad + m.offset, m.ctx)
    if kind == "texture":
        return texture_line(m, face, person, x, sr, w, n, loop, gain, seed)
    if kind == "gate":
        act = m.activity(w)
        amp = np.sqrt(np.maximum(0.0, np.exp(act) - np.exp(m.info["act_mean_silent"])))
        rng = np.random.default_rng(seed)
        tex = np.zeros((0, m.Q.shape[1]), np.float32)
        while len(tex) < n:
            tex = np.concatenate([tex, m.texture[int(rng.integers(len(m.texture)))]])
        y = tex[:n] * amp[:, None]
    else:
        y = m.predict(w, kind)
    from scipy.ndimage import gaussian_filter1d
    y = gaussian_filter1d(y, 1.0, axis=0, mode="nearest")
    zl = loop_codes(face, loop, person, n)
    z_idle = zl - ((zl - zl.mean(0)) @ m.Q) @ m.Q.T
    z = z_idle + gain * m.to_latent(y)
    frames = face.decode(z.astype(np.float32), person)
    idle = face.decode(z_idle.astype(np.float32), person)
    return frames, {"n": n, "dur_s": round(len(x) / sr, 3), "kind": kind, "gain": gain, "idle": idle}


def speech_gate(m: A.Model, w: np.ndarray, x: np.ndarray, sr: int, n: int) -> tuple[np.ndarray, dict]:
    """How much the mouth moves, 0-1 per frame: our activity model's output placed between its
    silent (0) and speaking (1) training means, times a fixed silence detector (the line's
    level more than 35 dB under its loudest 40 ms: the pauses of a synthetic voice are clean)."""
    from scipy.ndimage import gaussian_filter1d

    from .lipsync import envelope
    act = m.activity(w)
    lo, hi = m.info["act_mean_silent"], m.info["act_mean_speaking"]
    g_act = np.clip((act - lo) / max(hi - lo, 1e-6), 0, 1)
    env = envelope(x, sr, C.FPS, n) / np.log(10) * 10                  # dB
    voiced = (env > env.max() - 35).astype(float)
    g = gaussian_filter1d(g_act * voiced, 1.5, mode="nearest")
    return g, {"activity_gain_mean": round(float(g_act.mean()), 3), "voiced_share": round(float(voiced.mean()), 3)}


def texture_bank(spec: str, person: str, P: np.ndarray) -> list[np.ndarray]:
    """The mouth part (P) of his real stage speaking motion: every contiguous clean speaking
    stretch of 1 s or more, as within-run code changes."""
    S = Stage(spec, person)
    zbar = S.run_means()
    sel = S.target & S.speaking
    bank = []
    for r in np.unique(S.run[sel]):
        idx = np.flatnonzero((S.run == r) & sel)
        for seg in np.split(idx, np.flatnonzero(np.diff(S.k[idx]) != 1) + 1):
            if len(seg) >= 24:
                bank.append(((S.z[seg] - zbar[seg]) @ P.T).astype(np.float32))
    return bank


def chain(bank: list[np.ndarray], n: int, seed: int = 0, fade: int = 6) -> np.ndarray:
    """n frames of the bank's stretches in a seeded order, joined with short crossfades."""
    rng = np.random.default_rng(seed)
    tex = np.zeros((0, bank[0].shape[1]), np.float32)
    while len(tex) < n:
        t = bank[int(rng.integers(len(bank)))]
        if not len(tex):
            tex = t.copy()
            continue
        f = min(fade, len(t) // 2, len(tex))
        a = np.linspace(0, 1, f + 2)[1:-1, None]
        tex[-f:] = tex[-f:] * (1 - a) + t[:f] * a
        tex = np.concatenate([tex, t[f:]])
    return tex[:n]


def texture_line(m: A.Model, face: C.Face, person: str, x, sr, w, n: int, loop: str, gain: float, seed: int):
    """The mouth part (mouth_projector) of his real stage speaking motion, chained from his
    speaking runs, at its real size, switched on and off by speech_gate; the loop's own mouth
    part removed. Timing is not lip-synced: frame-exact mouth shapes were not learnable."""
    P = mouth_projector(face)
    bank = texture_bank(m.spec, person, P)
    tex = chain(bank, n, seed)
    g, ginfo = speech_gate(m, w, x, sr, n)
    zl = loop_codes(face, loop, person, n)
    z_idle = zl - (zl - zl.mean(0)) @ P.T
    z = z_idle + gain * g[:, None] * tex[:n]
    frames = face.decode(z.astype(np.float32), person)
    idle = face.decode(z_idle.astype(np.float32), person)
    return frames, {"n": n, "dur_s": round(len(x) / sr, 3), "kind": "texture", "gain": gain, "idle": idle,
                    "bank_stretches": len(bank), **ginfo}


# --------------------------------------------------------------------------- a whole debate (the strip tiles)


def loop_codes_25(face: C.Face, person: str, loop: str) -> tuple[np.ndarray, int]:
    """Codes of every frame of a loop source at its own 25 fps (index = loop frame), and the
    period."""
    from .lipsync import IN, read_video
    frames, _fps = read_video(IN / person / loop / "clip.mp4", max_side=10_000)
    meta = json.loads((IN / person / loop / "meta.json").read_text())
    period = int(meta.get("period", len(frames)))
    imgs = np.stack([crop96(np.ascontiguousarray(f[..., ::-1])) for f in frames[:period]])
    del frames
    return face.encode(imgs), period


def strip_track(plan_path: Path, wav_dir: Path, person: str, spec: str = "pca_k512", lines=None,
                out: Path | None = None, gain: float = 1.0, seed: int = 0, tail_s: float = 2.0) -> Path:
    """Our 96 px face of one person for a whole debate, as codes per frame (24 fps) on the
    assembler's timeline (talk.assemble --plan-out). At time T the head and blinks are the
    main tile's own loop moment: the topic segment's loop source at loop frame floor(25 T) mod
    period, exactly as the pretrained main tile and its idle footage; the loop's mouth part is
    held, and during his lines the mouth part of his real speaking motion is added, switched by
    speech_gate on that line's audio. Long lines need nothing special: the clock runs round the
    loop."""
    from scipy.ndimage import gaussian_filter1d  # noqa: F401  (speech_gate smooths)
    from voices import audio as VA
    C.threads(2)
    t0 = time.time()
    plan = json.loads(Path(plan_path).read_text())
    m = A.Model.load(OUT / spec / f"model_{person}_mouth.pt")
    face = C.Face(spec, runs=RUNS)
    P = mouth_projector(face)
    items = [it for it in plan["items"] if not it.get("idle")]
    if lines is not None:
        items = [it for it in items if it["line"] in set(lines)]
    end = (max(it["start_s"] + it["dur_s"] for it in items) + tail_s) if lines is not None else float(plan["total_s"])
    n = int(math.ceil(end * C.FPS))
    T = np.arange(n) / C.FPS
    starts = np.array([float(ts) for ts, _ in plan["topics"]] or [0.0])
    seg = np.clip(np.searchsorted(starts, T + 1e-9, side="right") - 1, 0, None)
    srcs = plan["sources"][person]
    z_idle = np.zeros((n, face.k), np.float32)
    used = {}
    for v in dict.fromkeys(srcs):
        sel = np.flatnonzero(np.array([srcs[min(s, len(srcs) - 1)] == v for s in seg]))
        if not len(sel):
            continue
        z, period = loop_codes_25(face, person, v)
        zh = z - (z - z.mean(0)) @ P.T                       # the loop with its mouth part held
        lf = np.floor(T[sel] * 25 + 1e-6).astype(int) % period
        z_idle[sel] = zh[np.minimum(lf, len(zh) - 1)]
        used[v] = period
    g = np.zeros(n, np.float32)
    mine = [it for it in items if it["person"] == person]
    for it in mine:
        x, sr = VA.read_wav(Path(wav_dir) / it["wav"])
        nn_ = int(math.ceil(len(x) / sr * C.FPS - 1e-9))
        pad = 0.3
        xp = np.concatenate([np.zeros(int(pad * sr), np.float32), x, np.zeros(int(pad * sr), np.float32)])
        w, _ = A.window(A.logmel(xp, sr), np.arange(nn_) / C.FPS + pad + m.offset, m.ctx)
        gl, _ = speech_gate(m, w, x, sr, nn_)
        i0 = int(round(float(it["start_s"]) * C.FPS))
        k = max(0, min(nn_, n - i0))
        g[i0:i0 + k] = np.maximum(g[i0:i0 + k], gl[:k])
    tex = chain(texture_bank(spec, person, P), n, seed + (0 if person == C.PEOPLE[0] else 1))
    z = z_idle + gain * g[:, None] * tex
    out = Path(out or OUT / spec / "debate" / Path(plan_path).stem)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"strip_{person}.npz"
    meta = {"kind": "stage rung 1 strip track", "ae": spec, "runs_dir": str(RUNS), "person": person, "fps": C.FPS,
            "frames": n, "seconds": round(end, 3), "plan": str(plan_path), "sources": used, "lines": len(mine),
            "gain": gain, "speaking_share": round(float((g > 0.05).mean()), 3), "ai_generated": True,
            "label": "our 96 px autoencoder + our audio model; no pretrained model",
            "minutes": round((time.time() - t0) / 60, 2)}
    np.savez(p, codes=z.astype(np.float16), meta=np.array(json.dumps(meta)))
    print(json.dumps(meta), flush=True)
    return p


def write_line(spec: str, person: str, wav: Path, loop: str, name: str, kind: str = "texture", gain: float = 1.0,
               out: Path | None = None, mode: str = "mouth") -> Path:
    frames, info = line_frames(spec, person, wav, loop, kind, gain, mode=mode)
    out = Path(out or OUT / spec / "own")
    p = C.save_frames(out / f"{name}.npz", frames, kind="stage rung 1", ae=spec, person=person, loop=loop,
                      model=kind, gain=gain, label="our 96 px autoencoder + our audio-to-mouth model; no pretrained model")
    C.save_frames(out / f"{name}_idle.npz", info["idle"], kind="stage rung 1 idle (mouth part held)", ae=spec,
                  person=person, loop=loop)
    print(json.dumps({k: v for k, v in info.items() if k != "idle"}), flush=True)
    return p


# --------------------------------------------------------------------------- the comparison clip


def clip_scores(frames: np.ndarray, person: str, x, sr, probe) -> dict:
    """Sync (mouth cue at the frames' own size vs the speech envelope, best lag within +-0.2 s,
    and with the audio shifted by +-0.3 / 0.5 s), mouth movement in speech vs pauses, identity
    (48 px probe) and mouth sharpness at 96 px."""
    from . import versus as V
    from .lipsync import envelope, sync_scores
    m = cue(frames)
    env = envelope(x, sr, C.FPS, len(m))
    d = np.r_[0.0, np.abs(np.diff(m))]
    lo, hi = env <= np.quantile(env, 0.3), env >= np.quantile(env, 0.7)
    out = {**sync_scores(m, env), "speech_gating": round(float(d[hi].mean() / max(d[lo].mean(), 1e-9)), 2),
           **probe(V.area(frames, 48), person)}
    out["mouth_sharpness_96"] = V.mouth_sharpness(V.area(frames, SIZE), V.geometry(SIZE)["face_box"])
    out["mouth_motion_96"] = round(float(np.mean(V.mouth_motion(V.area(frames, SIZE), V.geometry(SIZE)["face_box"]))), 2)
    out["cue_sd"] = round(float(m.std()), 4)
    return out


def real_sharpness(person: str, n: int = 600) -> dict:
    """Mouth sharpness and frame-to-frame mouth motion of real held-out stage frames at 96 px."""
    from . import versus as V
    p = V.cache_for(SIZE)
    z = np.load(p)
    meta = json.loads(str(z["meta"]))
    sel = np.flatnonzero((z["person"] == meta["people"].index(person)) & (z["split"] == meta["splits"].index("test")))
    sel = np.sort(np.random.default_rng(0).choice(sel, min(n, len(sel)), replace=False))
    imgs = V.npz_rows(p, "images", sel)
    fb = V.geometry(SIZE)["face_box"]
    out = {"mouth_sharpness_96": V.mouth_sharpness(imgs, fb), "frames": int(len(sel))}
    out.update(real_speaking(person))
    return out


def real_speaking(person: str, n_runs: int = 4, max_frames: int = 240) -> dict:
    """Mouth motion (frame-to-frame, 96 px) and mouth-cue spread of real stage frames of him
    speaking: the runs with the most clean speaking frames, read from the extraction."""
    import cv2

    from . import versus as V
    from faces.ae.stage_data import load_index
    idx = load_index(DENSE)
    me = idx[(idx["person"] == person) & idx["speaking"].fillna(False) & ~idx["others_speaking"].fillna(False)
             & ~idx["hand_over_mouth"].fillna(False)]
    top = me.groupby("clip").size().sort_values(ascending=False).index[:n_runs]
    fb = V.geometry(SIZE)["face_box"]
    motion, spread = [], []
    for c in top:
        rows = me[me["clip"] == c].sort_values("k").head(max_frames)
        imgs = np.stack([crop96(cv2.imread(str(DENSE / f), cv2.IMREAD_COLOR)) for f in rows["file"]])
        motion.append(float(np.mean(V.mouth_motion(imgs, fb))))
        spread.append(float(cue(imgs).std()))
    return {"speaking_runs": len(top), "speaking_mouth_motion_96": round(float(np.mean(motion)), 2),
            "speaking_cue_sd": round(float(np.mean(spread)), 4)}


def compare(person: str, line: str, wav: Path, pretrained: Path, own48: Path, own96: list[tuple[Path, str, str]],
            ae96: str = "pca_k512", size: int = 320, out: Path | None = None) -> tuple[Path, dict]:
    """One labelled side-by-side clip: our 96 px version(s), our 48 px version, the pretrained
    clip and the pretrained clip with our 96 px autoencoder's coarse face (detail kept)."""
    from faces.ae.project import face_mask
    from voices import audio as VA

    from . import versus as V
    from .assemble import check_private
    from .lipsync import IdentityProbe, Yunet
    C.threads(2)
    x, sr = VA.read_wav(wav)
    probe = IdentityProbe()
    face96 = C.Face(ae96, runs=RUNS)
    geo = V.geometry(SIZE)
    crops, info = V.pretrained_crops(Path(pretrained), Yunet(), geo)
    mask = face_mask(crops.shape[1], box=geo["face_box"])
    kept, _plain = V.keep_detail(crops, face96, person, mask)
    del _plain
    o48, _ = C.load_frames(own48)
    cols = [(C.load_frames(p)[0], t, s) for p, t, s in own96]
    cols += [(o48, "ours only, 48 px", "48 px autoencoder + our audio-to-mouth"),
             (crops, "pretrained lip-sync", "LatentSync 1.6 on real class video"),
             (kept, "pretrained + our 96 px AE", f"{ae96} coarse face, detail kept")]
    rep = {"person": person, "line": line, "wav": str(wav), "pretrained": str(pretrained), "crop": {
        k: v for k, v in info.items() if k != "geometry"}, "real_stage_frames": real_sharpness(person), "panels": []}
    for (fr, t, s) in cols:
        rep["panels"].append({"title": t, "sub": s, "size_px": int(fr.shape[1]), **clip_scores(fr, person, x, sr, probe)})
    n = int(np.ceil(len(x) / sr * C.FPS))
    out = Path(out or C.OUT / "video" / f"AIGEN_stage_ours_{person}_line_{line}.mp4")
    check_private(out)
    frames = (C.label_strip(np.concatenate([V.panel(c[min(i, len(c) - 1)], t, s, size) for c, t, s in cols], 1),
                            "AI-GENERATED  synthetic voice; faces: our autoencoders and audio-to-mouth model, or an "
                            "external pretrained lip-sync model (LatentSync 1.6) where labelled", h=26) for i in range(n))
    C.write_video(out, frames, C.FPS, audio=wav, title=f"ours at 96 px vs 48 px vs pretrained, {person}, line {line}")
    V.NUM.mkdir(parents=True, exist_ok=True)
    (V.NUM / f"{out.stem}.json").write_text(json.dumps(rep, indent=1))
    return out, rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--ae", default=",".join(SPECS))
    b.add_argument("--every", type=int, default=4)
    for name in ("evaluate", "fit", "offset"):
        q = sub.add_parser(name)
        q.add_argument("--ae", default="pca_k512")
        q.add_argument("--person", required=True, choices=C.PEOPLE)
        q.add_argument("--epochs", type=int, default=15)
        q.add_argument("--subspace", default="mouth", choices=["mouth", "contrast"])
    ln = sub.add_parser("line")
    ln.add_argument("--ae", default="pca_k512")
    ln.add_argument("--person", required=True, choices=C.PEOPLE)
    ln.add_argument("--wav", type=Path, required=True)
    ln.add_argument("--loop", required=True)
    ln.add_argument("--name", required=True)
    ln.add_argument("--kind", default="texture", choices=["texture", "conv", "ridge", "gate", "mean"])
    ln.add_argument("--subspace", default="mouth", choices=["mouth", "contrast"])
    ln.add_argument("--gain", type=float, default=1.0)
    st = sub.add_parser("strip", help="our 96 px face for the strip tile over a whole debate (codes per frame)")
    st.add_argument("--plan", type=Path, required=True, help="talk.assemble --plan-out")
    st.add_argument("--wav-dir", type=Path, required=True)
    st.add_argument("--ae", default="pca_k512")
    st.add_argument("--people", default=",".join(C.PEOPLE))
    st.add_argument("--lines", default="", help="e.g. 0-5: only these lines (a test)")
    st.add_argument("--out", type=Path)
    st.add_argument("--gain", type=float, default=1.0)
    cp = sub.add_parser("compare", help="one labelled side-by-side clip with the numbers")
    cp.add_argument("--person", required=True, choices=C.PEOPLE)
    cp.add_argument("--line", required=True)
    cp.add_argument("--wav", type=Path, required=True)
    cp.add_argument("--pretrained", type=Path, required=True)
    cp.add_argument("--own48", type=Path, required=True)
    cp.add_argument("--own96", action="append", required=True, help="NPZ|TITLE|SUBTITLE (repeatable)")
    cp.add_argument("--ae96", default="pca_k512")
    cp.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    C.threads(2)
    if a.cmd == "build":
        build(tuple(s for s in a.ae.split(",") if s), a.every)
    elif a.cmd == "offset":
        r = offset_scan(Stage(a.ae, a.person))
        print(json.dumps({k: v for k, v in r.items() if k != "scan"}), json.dumps(r["scan"]))
    elif a.cmd == "evaluate":
        r = evaluate(a.ae, a.person, epochs=a.epochs, mode=a.subspace)
        print(json.dumps(r["test"], indent=1), f"\n{r['minutes']} min")
    elif a.cmd == "fit":
        print(fit_final(a.ae, a.person, mode=a.subspace))
    elif a.cmd == "strip":
        lines = None
        if a.lines:
            lo, _, hi = a.lines.partition("-")
            lines = list(range(int(lo), int(hi or lo) + 1))
        for p in a.people.split(","):
            print(strip_track(a.plan, a.wav_dir, p, a.ae, lines, a.out, a.gain))
    elif a.cmd == "compare":
        own = [tuple(x.split("|")) for x in a.own96]
        out, rep = compare(a.person, a.line, a.wav, a.pretrained, a.own48, [(Path(o[0]), o[1], o[2]) for o in own],
                           a.ae96, out=a.out)
        print(out)
        print(json.dumps(rep["real_stage_frames"]), json.dumps(rep["crop"]))
        for pnl in rep["panels"]:
            print(json.dumps(pnl))
    elif a.cmd == "line":
        print(write_line(a.ae, a.person, a.wav, a.loop, a.name, a.kind, a.gain, mode=a.subspace))
    return 0


if __name__ == "__main__":
    sys.exit(main())
