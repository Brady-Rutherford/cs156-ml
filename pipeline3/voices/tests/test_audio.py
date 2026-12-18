"""audio.py on sine tones and noise."""

from __future__ import annotations

import numpy as np
import pytest

from voices import audio


def sine(f, dur, sr, amp=1.0):
    return (amp * np.sin(2 * np.pi * f * np.arange(int(dur * sr)) / sr)).astype(np.float32)


def test_wav_roundtrip_with_ai_label(tmp_path):
    x = sine(440, 1.0, 24000, 0.5)
    p = audio.write_wav(tmp_path / "a.wav", x, 24000, audio.ai_info("unit test"))
    y, sr = audio.read_wav(p)
    assert sr == 24000 and len(y) == len(x)
    assert np.abs(y - x).max() <= 1.5 / 32768
    info = audio.read_info(p)
    assert "AI-generated" in info["ICMT"] and info["INAM"].startswith("[AI-GENERATED]")
    assert audio.read_info(audio.write_wav(tmp_path / "b.wav", x, 24000)) == {}


def test_loudness_matches_bs1770_reference():
    # BS.1770: a full-scale 997 Hz sine in one channel reads -3.01 LKFS
    assert audio.loudness_lufs(sine(997, 5.0, 48000), 48000) == pytest.approx(-3.01, abs=0.05)
    assert audio.loudness_lufs(sine(997, 5.0, 24000), 24000) == pytest.approx(-3.01, abs=0.2)
    assert audio.loudness_lufs(np.zeros(48000, np.float32), 48000) == float("-inf")


def test_normalise_loudness_hits_target_and_respects_peak():
    x = sine(300, 3.0, 24000, 0.05)
    y, gain = audio.normalise_loudness(x, 24000, -20.0)
    assert audio.loudness_lufs(y, 24000) == pytest.approx(-20.0, abs=0.1) and gain > 0
    y2, _ = audio.normalise_loudness(x, 24000, 0.0, peak_dbfs=-1.0)
    assert 20 * np.log10(np.abs(y2).max()) <= -1.0 + 1e-3


def test_tone_marker_is_two_beeps():
    sr = 24000
    m = audio.tone_marker(sr)
    f, p = np.fft.rfftfreq(len(m), 1 / sr), np.abs(np.fft.rfft(m))
    top = sorted(f[np.argsort(p)[-6:]])
    assert any(abs(t - 880) < 15 for t in top) and any(abs(t - 1320) < 15 for t in top)


def test_combine_keeps_order_and_gaps():
    sr = 16000
    lines = [sine(f, d, sr, 0.3) for f, d in ((200, 1.0), (400, 0.5), (800, 2.0))]
    track, spans = audio.combine(lines, sr, gap_s=0.6, marker=audio.tone_marker(sr))
    assert [s["line"] for s in spans] == [0, 1, 2]
    for a, b in zip(spans, spans[1:]):
        assert b["start_s"] - a["end_s"] == pytest.approx(0.6, abs=2 / sr)
    for s, f in zip(spans, (200, 400, 800)):
        seg = track[int(s["start_s"] * sr) + 400:int(s["end_s"] * sr) - 400]
        k = np.argmax(np.abs(np.fft.rfft(seg)))
        assert np.fft.rfftfreq(len(seg), 1 / sr)[k] == pytest.approx(f, abs=5)
    assert spans[0]["start_s"] >= len(audio.tone_marker(sr)) / sr          # the marker comes first
    head = track[:int(spans[0]["start_s"] * sr)]
    assert np.abs(head).max() > 0.05                                        # and is audible


def test_quality_on_tone_bursts_over_noise():
    sr = 48000
    rng = np.random.default_rng(0)
    x = 1e-3 * rng.standard_normal(10 * sr)                                 # -60 dBFS noise
    for k in range(10):
        a = k * sr + sr // 10
        x[a:a + int(0.7 * sr)] += sine(220, 0.7, sr, 0.14)                    # about -20 dBFS bursts
    q = audio.quality(x.astype(np.float32), sr, words=[(k + 0.1, k + 0.8) for k in range(10)])
    assert 35 <= q["snr_db"] <= 45 and 35 <= q["snr_open_db"] <= 45
    assert q["clip_share"] == 0 and q["sec_active"] == 1.0
    assert q["align_r0"] > 0.8 and abs(q["align_lag_s"]) <= 0.02
    x[1000:1100] = 1.0
    assert audio.quality(x.astype(np.float32), sr)["clip_share"] > 0


def test_resample_keeps_frequency_and_length():
    x = sine(1000, 1.0, 48000, 0.5)
    y = audio.resample(x, 48000, 24000)
    assert len(y) == 24000
    k = np.argmax(np.abs(np.fft.rfft(y)))
    assert np.fft.rfftfreq(len(y), 1 / 24000)[k] == pytest.approx(1000, abs=2)


def test_mfcc_shapes():
    x = sine(150, 2.0, 24000, 0.3) + 0.01 * np.random.default_rng(0).standard_normal(48000).astype(np.float32)
    assert audio.mfcc(x, 24000).shape[1] == 20
    assert audio.mfcc_stats(x, 24000).shape == (38,) and np.isfinite(audio.mfcc_stats(x, 24000)).all()
    assert audio.window_stats(x, 24000, win_s=0.5).shape == (4, 38)


def test_wer():
    assert audio.wer("The cat sat.", "the cat sat")["wer"] == 0
    w = audio.wer("a b c d", "a x c d e")
    assert (w["sub"], w["del"], w["ins"]) == (1, 0, 1) and w["wer"] == 0.5
    assert audio.wer("one two", "")["del"] == 2
    assert audio.normalise_text("Don't  STOP, it's well-known!") == "don't stop it's well known"
    assert audio.corpus_wer([("a b", "a b"), ("c d e f", "c d")]) == pytest.approx(2 / 6, abs=1e-4)
