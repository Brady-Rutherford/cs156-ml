"""Synthetic audio and synthetic event tables only: no recordings, no transcripts, no people."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import signal

ROOT = Path(__file__).resolve().parents[2]            # pipeline3/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voices import audio  # noqa: E402


def synth_voice(f0: float, formants: tuple[float, ...], dur: float, sr: int = 24000, seed: int = 0,
                syllable_hz: float = 4.0, level: float = 0.2) -> np.ndarray:
    """A crude 'voice': a pulse train at f0 (with jitter) through resonators at the formants,
    amplitude-modulated into syllables, over a quiet noise floor."""
    rng = np.random.default_rng(seed)
    n = int(dur * sr)
    t = np.arange(n) / sr
    phase = 2 * np.pi * np.cumsum(f0 * (1 + 0.02 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6)))) / sr
    src = signal.sawtooth(phase)
    y = np.zeros(n)
    for f in formants:
        b, a = signal.iirpeak(f, Q=5.0, fs=sr)
        y += signal.lfilter(b, a, src)
    env = np.clip(np.sin(2 * np.pi * syllable_hz * t + rng.uniform(0, 6)), 0, None) ** 0.5
    y = y * env
    y = level * y / (np.abs(y).max() + 1e-9)
    return (y + 3e-4 * rng.standard_normal(n)).astype(np.float32)


VOICES = {"brady": (130.0, (600.0, 1500.0, 2600.0)), "watson": (95.0, (450.0, 1100.0, 2300.0))}


def person_audio(person: str, dur: float, sr: int = 24000, seed: int = 0) -> np.ndarray:
    f0, fm = VOICES[person]
    return synth_voice(f0, fm, dur, sr, seed)


# --------------------------------------------------------------------------- synthetic classes


def speech_words(rng, a: float, b: float) -> list[tuple[float, float]]:
    """Word times filling [a, b]: 0.22-0.3 s words, 0.05-0.1 s gaps, a 0.3-0.9 s pause every
    5-12 words."""
    out, t, k, nxt = [], a, 0, int(rng.integers(5, 13))
    while True:
        w = rng.uniform(0.22, 0.3)
        if t + w > b:
            break
        out.append((t, t + w))
        t += w
        k += 1
        if k == nxt:
            t += rng.uniform(0.3, 0.9)
            k, nxt = 0, int(rng.integers(5, 13))
        else:
            t += rng.uniform(0.05, 0.1)
    return out


def synthetic_class(seed: int, class_id: int = 1, T: float = 1200.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(voice, words) tables shaped like Pipeline 1's: the professor's turns are inferred from
    words (no mic event behind them), Brady's and students' events are logged with imprecise
    edges, turns overlap sometimes, and short student events without words sit inside other
    people's speech."""
    rng = np.random.default_rng(seed)
    V, W = [], []
    t = 3.0
    while t < T:
        who = rng.choice(["prof", "me", "student"], p=[0.45, 0.3, 0.25])
        dur = float(rng.uniform(2.0, 45.0))
        ws = speech_words(rng, t, t + dur)
        if not ws:
            t += dur
            continue
        if who == "prof":
            V.append(("prof", ws[0][0], ws[-1][1], True, True, True))
            ev = np.nan
        else:
            ea, eb = ws[0][0] - rng.uniform(0, 0.8), ws[-1][1] + rng.uniform(0, 0.8)
            V.append(("me" if who == "me" else "student", ea, eb, True, False, True))
            ev = ea
        for a, b in ws:
            W.append((who if who != "me" else "me", a, b, ev))
        if rng.random() < 0.4 and dur > 8:                       # a short wordless student event inside
            c = rng.uniform(t + 2, t + dur - 2)
            V.append(("student", c, c + rng.uniform(0.3, 2.0), True, False, False))
        if rng.random() < 0.1:                                    # someone in a breakout room
            c = rng.uniform(t, t + dur)
            V.append(("student", c, c + 3.0, False, False, True))
        t = ws[-1][1] + rng.uniform(-1.5, 3.0)                    # negative: overlapping speech
    voice = pd.DataFrame(V, columns=["role", "start_s", "end_s", "room_main", "inferred", "word_bearing"])
    voice.insert(0, "class_id", class_id)
    words = pd.DataFrame(W, columns=["role", "start_s", "end_s", "role_event_start_s"])
    words = words.sort_values("start_s", kind="stable").reset_index(drop=True)
    words.insert(0, "class_id", class_id)
    words.insert(1, "w_idx", np.arange(len(words)))
    words["text_masked"] = [f"w{i}" for i in range(len(words))]
    words["conf"] = np.clip(rng.normal(0.97, 0.03, len(words)), 0, 1)
    words["filler"] = False
    return voice, words


# --------------------------------------------------------------------------- a pod root


def make_pod_root(tmp: Path, n_ref: int = 4, n_held: int = 6, sr: int = 24000) -> Path:
    """ROOT/data/clips with synthetic clips and an index like `extract_clips export` writes."""
    rows = []
    for person in ("brady", "watson"):
        for split, n in (("ref", n_ref), ("heldout", n_held)):
            for k in range(n):
                cls = (100 if split == "ref" else 200) + (k % 3)
                cid = f"{person}_{cls}_{1000 * (k + 1):08d}"
                dur = 8.0 + k % 3
                x = person_audio(person, dur, sr, seed=(0 if person == "brady" else 50) + (0 if split == "ref" else 20) + k)
                f = f"{person}/{split}/{cid}.wav"
                audio.write_wav(tmp / "data" / "clips" / f, x, sr)
                rows.append({"clip_id": cid, "person": person, "split": split, "file": f, "dur_s": dur,
                             "n_words": 25, "mean_conf": 0.95, "snr_open_db": 30.0 + k,
                             "text": f"synthetic sentence number {k} for {split} use."})
    (tmp / "data" / "clips" / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp


@pytest.fixture()
def pod_root(tmp_path) -> Path:
    return make_pod_root(tmp_path)
