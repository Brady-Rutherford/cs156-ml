"""Rung 1, generation: any speech WAV -> a talking face clip from the project's own model.

    ../.venv/bin/python -m talk.generate line --wav W.wav --person brady --out DIR
    ../.venv/bin/python -m talk.generate script --script S.jsonl --wav-dir DIR --out private/talk/own/NAME
    ../.venv/bin/python -m talk.generate score private/talk/own/NAME      # sync and identity, as rung 2

For frame i (24 fps, time i / 24 s), the audio window of +-200 ms around it gives the mouth
coordinates y^_i (talk/a2f.py), smoothed over time (Gaussian, sd 1 frame). By default (`gate`)
y^_i = a_i u_i: u is real mouth motion (the mouth coordinates of the training classes' speaking
bursts, each scaled to unit RMS, chained with crossfades in a seeded order) and a_i is the
amplitude the activity model predicts from the audio, above the silent level:
a_i = sqrt(max(0, exp(act^_i) - exp(act_silent))). The mouth moves while there is speech and
rests in pauses; frame-exact shapes are not predictable from these recordings (a2f evaluate).
`--kind conv|ridge` uses the frame-level regressions instead. Then the code
        z_i = s + Q y^_i * g_mouth + (I - Q Q^T) e_i * g_idle
is decoded by that person's decoder. s is the person's reference face: by default the mean code
of their most typical silent burst (the medoid of silent burst means in the training classes),
or the code of a stacked still (`--ref still`). e_i is idle motion: the within-burst deviations
of the person's real silent bursts (blinks, small head movements), chained with 6-frame
crossfades in a seeded order, with the mouth part removed so it cannot fight the audio.
Frames: n = ceil(duration * 24), so the clip covers the whole WAV (by less than one frame more).

Outputs (private): AIGEN_own_line_<iii>_<person>.npz (the model's own 48 x 48 frames: a tile
source for the assembler), AIGEN_own_idle_<person>.npz (4 s of silence: the listening face), and
labelled previews: `_px.mp4` (the model's pixels, each shown as a 5 x 5 block), optionally
`_lanczos.mp4` (plain Lanczos to 240 px, display only) and `_still.mp4` (display composite: a
sharper stacked still with the model's predicted change of the mouth region added; not the
model's output).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import a2f as A
from . import bursts as B
from . import common as C

OWN = C.OUT / "own"


class Generator:
    def __init__(self, model_path: Path, kind: str = "gate", allow_partial: bool = False, seed: int = 0):
        self.m = A.Model.load(model_path)
        self.kind = kind
        self.face = C.Face(self.m.spec, allow_partial=allow_partial)
        bt, arr = B.load_meta()
        self.bt, self.fb = bt, arr["burst"]
        self.z = B.codes(self.m.spec, face=self.face)
        self.seed = seed
        self._idle: dict = {}

    # ---------------------------------------------------------------- reference and idle

    def silent_bursts(self, person: str, splits=("train", "val")) -> list[int]:
        bt = self.bt
        ok = ((bt["person"] == person) & (bt["speaking"] == False) & bt["split"].isin(splits)  # noqa: E712
              & (bt["n_crops"] >= 24))
        return [int(b) for b in np.flatnonzero(ok.to_numpy())]

    def reference(self, person: str, ref: str = "auto") -> tuple[np.ndarray, np.ndarray | None]:
        """(code s, the still it came from or None)."""
        if ref.startswith("still:"):
            import cv2
            still = cv2.imread(ref.split(":", 1)[1])[..., ::-1].copy()
            x48 = cv2.resize(still, (48, 48), interpolation=cv2.INTER_AREA)
            return self.face.encode(x48[None])[0], still
        if ref.startswith("burst:"):
            b = int(np.flatnonzero(self.bt["key"].to_numpy() == ref.split(":", 1)[1])[0])
            return self.z[self.fb == b].mean(0), None
        means = np.stack([self.z[self.fb == b].mean(0) for b in self.silent_bursts(person)])
        med = np.median(means, 0)
        return means[np.argmin(((means - med) ** 2).sum(1))], None

    def idle(self, person: str, n: int, fade: int = 6) -> np.ndarray:
        """(n, k) idle motion with the mouth subspace removed, from real silent bursts."""
        if person not in self._idle:
            Q = self.m.Q
            segs = []
            for b in self.silent_bursts(person):
                d = self.z[self.fb == b]
                d = d - d.mean(0)
                segs.append(d - (d @ Q) @ Q.T)
            self._idle[person] = segs
        segs = self._idle[person]
        if not segs:
            return np.zeros((n, self.z.shape[1]), np.float32)
        rng = np.random.default_rng(self.seed + (0 if person == C.PEOPLE[0] else 1))
        out = np.zeros((0, self.z.shape[1]), np.float32)
        while len(out) < n:
            s = segs[int(rng.integers(len(segs)))]
            if not len(out):
                out = s.copy()
                continue
            f = min(fade, len(s) // 2, len(out))
            w = np.linspace(0, 1, f + 2)[1:-1, None]
            out[-f:] = out[-f:] * (1 - w) + s[:f] * w
            out = np.concatenate([out, s[f:]])
        return out[:n].astype(np.float32)

    # ---------------------------------------------------------------- frames

    def texture(self, n: int, fade: int = 6) -> np.ndarray:
        """(n, r) real mouth motion, unit RMS, chained from training speaking bursts."""
        bank = self.m.texture
        rng = np.random.default_rng(self.seed + 7)
        out = np.zeros((0, self.m.Q.shape[1]), np.float32)
        while len(out) < n:
            t = bank[int(rng.integers(len(bank)))]
            if not len(out):
                out = t.copy()
                continue
            f = min(fade, len(t) // 2, len(out))
            w = np.linspace(0, 1, f + 2)[1:-1, None]
            out[-f:] = out[-f:] * (1 - w) + t[:f] * w
            out = np.concatenate([out, t[f:]])
        return out[:n]

    def mouth(self, x: np.ndarray, sr: int, n: int, pad: float = 0.3) -> np.ndarray:
        """(n, r) standardised mouth coordinates for frames i / 24 of the audio x."""
        xp = np.concatenate([np.zeros(int(pad * sr), np.float32), x, np.zeros(int(pad * sr), np.float32)])
        mel = A.logmel(xp, sr)
        tau = np.arange(n) / C.FPS + pad + self.m.offset
        w, _ok = A.window(mel, tau, self.m.ctx)
        if self.kind != "gate":
            return self.m.predict(w, self.kind)
        act = self.m.activity(w)
        silent = float(self.m.info.get("act_mean_silent", act.min()))
        amp = np.sqrt(np.maximum(0.0, np.exp(act) - np.exp(silent)))
        return self.texture(n) * amp[:, None].astype(np.float32)

    def frames(self, x: np.ndarray, sr: int, person: str, ref: str = "auto", mouth_gain: float = 1.0,
               idle_gain: float = 1.0, smooth: float = 1.0) -> tuple[np.ndarray, dict]:
        n = int(math.ceil(len(x) / sr * C.FPS - 1e-9))
        ys = self.mouth(x, sr, n)
        if smooth > 0 and n > 2:
            from scipy.ndimage import gaussian_filter1d
            ys = gaussian_filter1d(ys, smooth, axis=0, mode="nearest")
        s, still = self.reference(person, ref)
        z = s[None] + mouth_gain * self.m.to_latent(ys) + idle_gain * self.idle(person, n)
        out = self.face.decode(z.astype(np.float32), person)
        base = self.face.decode(s[None].astype(np.float32), person)[0]
        return out, {"n": n, "dur_s": round(len(x) / sr, 4), "still": still, "base": base}


# --------------------------------------------------------------------------- display versions


def preview_px(frames48: np.ndarray, label: str, scale: int = 5) -> list[np.ndarray]:
    return [C.label_strip(C.upscale(f, 48 * scale, "nearest"), label) for f in frames48]


def preview_lanczos(frames48: np.ndarray, size: int = 240) -> list[np.ndarray]:
    return [C.label_strip(C.upscale(f, size, "lanczos"), "AI-GENERATED  Lanczos display upscale")
            for f in frames48]


def still_composite(still: np.ndarray, frames48: np.ndarray, base48: np.ndarray, size: int = 240) -> list[np.ndarray]:
    """The still, sharper than the model, plus the model's predicted change of the mouth region:
    out_t = up(still) + mask * up(frame_t - base), mask a feathered ellipse around the mouth."""
    import cv2

    from faces.ae.dataset import RULE
    x0, y0, x1, y1 = RULE.face_box()
    yy, xx = np.mgrid[0:size, 0:size] / size
    cx, cy = (x0 + x1) / 2, y0 + 0.81 * (y1 - y0)
    r2 = ((xx - cx) / (0.30 * (x1 - x0))) ** 2 + ((yy - cy) / (0.16 * (y1 - y0))) ** 2
    mask = np.clip((1.2 - r2) / 0.6, 0, 1)[..., None].astype(np.float32)
    up = cv2.resize(still, (size, size), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    b = cv2.resize(base48, (size, size), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    out = []
    for f in frames48:
        d = cv2.resize(f, (size, size), interpolation=cv2.INTER_CUBIC).astype(np.float32) - b
        img = np.clip(up + mask * d, 0, 255).astype(np.uint8)
        out.append(C.label_strip(img, "AI-GENERATED  still + predicted mouth"))
    return out


# --------------------------------------------------------------------------- runs


def write_clip(g: Generator, wav: Path, person: str, out_dir: Path, name: str, ref: str = "auto",
               display: tuple[str, ...] = (), **kw) -> dict:
    from voices import audio as VA
    x, sr = VA.read_wav(wav)
    frames, info = g.frames(x, sr, person, ref, **kw)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"kind": "own model", "model": g.kind, "ae": g.m.spec, "person": person, "wav": Path(wav).name,
            "dur_s": info["dur_s"], "ref": ref, **{k: v for k, v in kw.items()}}
    C.save_frames(out_dir / f"{name}.npz", frames, **meta)
    lab = f"AI-GENERATED  own model, {g.m.spec}"
    C.write_video(out_dir / f"{name}_px.mp4", preview_px(frames, lab), audio=wav, title=f"{name}, own model")
    if "lanczos" in display:
        C.write_video(out_dir / f"{name}_lanczos.mp4", preview_lanczos(frames), audio=wav, title=f"{name}, Lanczos")
    if "still" in display and info["still"] is not None:
        C.write_video(out_dir / f"{name}_still.mp4", still_composite(info["still"], frames, info["base"]),
                      audio=wav, title=f"{name}, still composite")
    return {"name": name, "frames": info["n"], "dur_s": info["dur_s"], "frames_per_s": round(info["n"] / max(info["dur_s"], 1e-9), 3)}


def silence(path: Path, seconds: float = 4.0, sr: int = 24000) -> Path:
    from voices import audio as VA
    rng = np.random.default_rng(0)
    return VA.write_wav(path, rng.normal(0, 1e-3, int(seconds * sr)).astype(np.float32), sr,
                        VA.ai_info("silence for an idle clip"))


def run_script(g: Generator, script: Path, wav_dir: Path | None, wav_person: dict, out: Path,
               ref: dict, display: tuple[str, ...], **kw) -> list[dict]:
    from .assemble import find_line_wavs, read_script
    lines = read_script(script)
    wavs = find_line_wavs(lines, wav_dir, {}, wav_person)
    rows = []
    for ln, w in zip(lines, wavs, strict=True):
        p = ln["speaker"]
        rows.append(write_clip(g, w, p, out, f"AIGEN_own_line_{ln['i']:03d}_{p}", ref.get(p, "auto"), display, **kw))
        print(json.dumps(rows[-1]), flush=True)
    for p in sorted({ln["speaker"] for ln in lines}):
        sil = silence(out / f"silence_{p}.tmp.wav")
        rows.append(write_clip(g, sil, p, out, f"AIGEN_own_idle_{p}", ref.get(p, "auto"), (), **kw))
        sil.unlink(missing_ok=True)
    (out / "manifest.json").write_text(json.dumps({"script": Path(script).name, "model": g.kind, "ae": g.m.spec,
                                                   "ai_generated": True, "label": C.AI_LABEL, "clips": rows}, indent=1))
    return rows


def score_dir(d: Path, wav_dir: Path | None = None) -> list[dict]:
    """Sync (mouth cue vs the speech envelope, and its drop when shifted) and identity for every
    own-model clip in d, the same numbers as rung 2."""
    from voices import audio as VA

    from .lipsync import IdentityProbe, score_frames
    probe = IdentityProbe()
    rows = []
    for f in sorted(Path(d).glob("AIGEN_own_line_*.npz")):
        fr, meta = C.load_frames(f)
        wav = next((p for p in ([Path(wav_dir) / meta["wav"]] if wav_dir else []) if p.exists()), None)
        if wav is None:
            continue
        x, sr = VA.read_wav(wav)
        rows.append({"clip": f.stem, "person": meta["person"], **score_frames(fr, meta["person"], x, sr, probe)})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("line", "script"):
        q = sub.add_parser(name)
        q.add_argument("--model", type=Path, default=A.OUT / "conv_k128" / "model.pt")
        q.add_argument("--kind", default="gate", choices=["gate", "conv", "ridge", "mean"])
        q.add_argument("--out", type=Path, required=True)
        q.add_argument("--ref", action="append", default=[], help="PERSON=auto|still:PATH|burst:KEY")
        q.add_argument("--display", default="", help="comma list: lanczos, still")
        q.add_argument("--mouth-gain", type=float, default=1.0)
        q.add_argument("--idle-gain", type=float, default=1.0)
        q.add_argument("--smooth", type=float, default=1.0)
        q.add_argument("--allow-partial", action="store_true")
        q.add_argument("--seed", type=int, default=0)
        if name == "line":
            q.add_argument("--wav", type=Path, required=True)
            q.add_argument("--person", required=True, choices=C.PEOPLE)
            q.add_argument("--name", default=None)
        else:
            q.add_argument("--script", type=Path, required=True)
            q.add_argument("--wav-dir", type=Path)
            q.add_argument("--wav-person", action="append", default=[])
    s = sub.add_parser("score")
    s.add_argument("dir", type=Path)
    s.add_argument("--wav-dir", type=Path)
    a = ap.parse_args(argv)
    C.threads(2)
    if a.cmd == "score":
        score_dir(a.dir, a.wav_dir)
        return 0
    from .assemble import check_private, _kv
    check_private(a.out / "x")
    g = Generator(a.model, a.kind, a.allow_partial, a.seed)
    ref = {k: str(v) for k, v in ((r.partition("=")[0], r.partition("=")[2]) for r in a.ref)}
    disp = tuple(x for x in a.display.split(",") if x)
    kw = {"mouth_gain": a.mouth_gain, "idle_gain": a.idle_gain, "smooth": a.smooth}
    if a.cmd == "line":
        print(json.dumps(write_clip(g, a.wav, a.person, a.out, a.name or f"AIGEN_own_{Path(a.wav).stem}_{a.person}",
                                    ref.get(a.person, "auto"), disp, **kw)))
    else:
        run_script(g, a.script, a.wav_dir, _kv(a.wav_person), a.out, ref, disp, **kw)
    return 0


if __name__ == "__main__":
    sys.exit(main())
