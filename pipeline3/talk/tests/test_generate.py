"""The generator on an untrained autoencoder and an invented model: frame count and timing
match the audio, silence keeps the mouth still, clips are written with their label."""

import math

import numpy as np
import pandas as pd
import pytest

from synth import tone, write_wav
from talk import a2f as A
from talk import common as C
from talk import generate as G


def make_generator(act_level: float = 0.5, silent_level: float = 0.0) -> G.Generator:
    import torch

    from faces.ae.models import ConvAE
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    k, r = 8, 3
    face = C.Face("conv_k8", model=ConvAE(k, 48))
    Q = np.linalg.qr(rng.normal(size=(k, r)))[0].astype(np.float32)
    n_pool = 20 * (A.CTX + 1)
    m = A.Model("conv_k8", Q, np.zeros(40, np.float32), np.ones(40, np.float32), np.ones(r, np.float32),
                act=(np.zeros((n_pool, 1), np.float32), np.array([act_level], np.float32)),
                texture=[rng.normal(size=(29, r)).astype(np.float32) for _ in range(4)],
                info={"act_mean_silent": silent_level})
    g = G.Generator.__new__(G.Generator)
    g.m, g.kind, g.face, g.seed, g._idle = m, "gate", face, 0, {}
    people = ["brady", "brady", "watson", "watson"]
    g.bt = pd.DataFrame({"person": people, "speaking": [False] * 4, "split": ["train"] * 4,
                         "n_crops": [29] * 4, "key": [f"1_{p}_{i:09d}" for i, p in enumerate(people)]})
    g.fb = np.repeat(np.arange(4), 29)
    g.z = rng.normal(size=(4 * 29, k)).astype(np.float32)
    return g


@pytest.mark.parametrize("dur", [1.0, 2.37, 3.0])
def test_frame_count_matches_audio(dur):
    g = make_generator()
    x = tone(dur, sr=24000)
    frames, info = g.frames(x, 24000, "brady")
    assert frames.shape == (math.ceil(dur * C.FPS - 1e-9), 48, 48, 3)
    assert 0 <= len(frames) / C.FPS - dur < 1 / C.FPS


def test_silence_level_keeps_the_mouth_still():
    g = make_generator(act_level=0.0, silent_level=0.0)          # predicted = silent: no motion
    ys = g.mouth(tone(1.5, sr=24000), 24000, 36)
    assert np.abs(ys).max() == 0.0
    g2 = make_generator(act_level=1.0, silent_level=0.0)
    assert np.abs(g2.mouth(tone(1.5, sr=24000), 24000, 36)).max() > 0.0


def test_idle_motion_has_no_mouth_part():
    g = make_generator()
    e = g.idle("watson", 70)
    assert e.shape == (70, 8)
    assert np.abs(e @ g.m.Q).max() < 1e-4


def test_clip_written_with_matching_duration_and_label(tmp_path):
    g = make_generator()
    wav = write_wav(tmp_path / "AIGEN_line_000_brady.wav", tone(2.0, sr=24000), 24000)
    row = G.write_clip(g, wav, "brady", tmp_path, "AIGEN_own_line_000_brady", display=("lanczos",))
    frames, meta = C.load_frames(tmp_path / "AIGEN_own_line_000_brady.npz")
    assert len(frames) == row["frames"] == 48
    assert meta["ai_generated"] is True and meta["person"] == "brady"
    mp4 = tmp_path / "AIGEN_own_line_000_brady_px.mp4"
    assert abs(C.ffprobe_duration(mp4) - 2.0) < 0.1
    assert "ai-generated" in C.ffprobe_tags(mp4).get("comment", "").lower()
    assert (tmp_path / "AIGEN_own_line_000_brady_lanczos.mp4").exists()
