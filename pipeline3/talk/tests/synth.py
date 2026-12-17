"""Invented signals for the tests: noise bursts with a known envelope, tones, random frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 16000


def envelope_audio(seconds: float, rng: np.random.Generator, sr: int = SR, rate_hz: float = 3.0):
    """Noise whose loudness follows a slow random envelope (syllable-like, ~3 per second).
    Returns the audio and the envelope as a function of time (callable)."""
    n = int(seconds * sr)
    knots_t = np.arange(0, seconds + 1.0 / rate_hz, 1.0 / rate_hz)
    knots = rng.uniform(0.0, 1.0, len(knots_t)) ** 2
    t = np.arange(n) / sr
    env = np.interp(t, knots_t, knots)
    x = (rng.normal(0, 1, n) * (0.02 + 0.5 * env)).astype(np.float32)

    def env_at(tt):
        return np.interp(tt, knots_t, knots)
    return x, env_at


def tone(seconds: float, freq: float = 220.0, sr: int = 24000, level: float = 0.2) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (level * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def write_wav(path: Path, x: np.ndarray, sr: int) -> Path:
    from voices import audio as VA
    return VA.write_wav(path, x, sr, VA.ai_info("synthetic test tone"))


def frames_npz(path: Path, n: int = 30, size: int = 48, colour=(200, 120, 90), seed: int = 0) -> Path:
    from talk import common as C
    rng = np.random.default_rng(seed)
    f = np.zeros((n, size, size, 3), np.uint8)
    f[:] = colour
    f += rng.integers(0, 20, f.shape, dtype=np.uint8)
    return C.save_frames(path, f, kind="synthetic")
