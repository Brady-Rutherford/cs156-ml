"""Burst bookkeeping and the rung 2 scoring on invented data."""

import numpy as np
import pandas as pd

from synth import tone, write_wav
from talk import bursts as B
from talk import lipsync as LS


def test_smooth_boxes_fill_gaps_and_steady_jitter():
    rng = np.random.default_rng(0)
    n = 29
    f = pd.DataFrame({"k": np.arange(n), "face_x": 40 + rng.normal(0, 1.5, n), "face_y": 30 + rng.normal(0, 1.5, n),
                      "face_w": np.full(n, 18.0), "face_h": np.full(n, 23.0)})
    f.loc[5:7, ["face_x", "face_y", "face_w", "face_h"]] = np.nan
    s = B.smooth_boxes(f)
    assert s[["face_x", "face_y", "face_h"]].notna().all().all()
    assert s["face_x"].diff().abs().max() < f["face_x"].diff().abs().max()


def test_find_audio_reads_the_burst_log_and_falls_back_to_paths(tmp_path):
    d = tmp_path / "dense"
    w1 = write_wav(d / "brady" / "104600" / "000398000" / "audio.wav", tone(2.0, sr=24000), 24000)
    (d / "bursts").mkdir(parents=True)
    pd.DataFrame({"class_id": [104600], "person": ["brady"], "t_s": [398.0], "status": ["written"],
                  "audio": [True], "audio_file": ["brady/104600/000398000/audio.wav"],
                  "audio_start_s": [397.0], "speaking": [True], "speech_share": [0.8],
                  "av_lag_s": [0.15]}).to_parquet(d / "bursts" / "104600.parquet")
    write_wav(d / "watson" / "104601" / "000500000" / "audio.wav", tone(2.0, sr=24000), 24000)
    au = B.find_audio(d).set_index("key")
    r = au.loc["104600_brady_000398000"]
    assert r["wav"] == str(w1) and r["t0"] == 397.0 and bool(r["who"]) is True
    r2 = au.loc["104601_watson_000500000"]
    assert np.isnan(r2["t0"])                                   # unknown start: taken as centred


def test_sync_scores_find_a_planted_lag_and_drop_when_shifted():
    rng = np.random.default_rng(0)
    env = np.convolve(rng.normal(size=400), np.ones(5) / 5, "same")
    mouth = np.roll(env, 3) + rng.normal(0, 0.1, 400)           # the mouth follows 3 frames later
    s = LS.sync_scores(mouth, env)
    assert s["sync_r"] > 0.8 and abs(s["sync_lag_s"] - 3 / 24) < 1e-6
    assert s["sync_r_shift0.5"] < 0.3


def test_crop48_follows_the_face_box():
    frame = np.zeros((200, 200, 3), np.uint8)
    frame[60:140, 70:130] = 200                                 # a bright "face"
    c = LS.crop48(frame, (70, 60, 60, 80))
    assert c.shape == (48, 48, 3)
    assert c[24, 24].mean() > 150 and c[2, 2].mean() < 50


def test_gentle_motion_is_small_slow_and_head_only():
    from talk.lipsync import motion_track
    from talk.pod.lipsync_run import motion_frames
    tr = motion_track("gentle", 0.8, seed=3)
    assert np.abs(tr[:, 0]).max() <= 0.01 * 0.8 + 1e-9 and np.abs(tr[:, 3]).max() <= 0.5 + 1e-9
    spec = np.abs(np.fft.rfft(tr[:, 0] - tr[:, 0].mean()))
    freqs = np.fft.rfftfreq(len(tr), 1 / 24)
    assert freqs[np.argmax(spec)] <= 0.5                          # nothing faster than 0.5 Hz dominates
    img = (np.random.default_rng(0).random((200, 200, 3)) * 255).astype(np.uint8)
    fr = motion_frames(img, (60, 50, 70, 90), tr, 1.0, head_mask=True)
    assert all((f[:6, :6] == img[:6, :6]).all() for f in fr)     # the background does not move
    assert (motion_track("static", 0.8)[:, [0, 1, 3]] == 0).all()


def test_previews_are_never_tile_sources(tmp_path):
    from talk.assemble import _pick
    for n in ("AIGEN_latentsync_line_001_brady_preview.mp4", "AIGEN_latentsync_line_001_brady_raw.mp4"):
        (tmp_path / n).write_bytes(b"x")
    assert _pick(tmp_path, "*line_001*").name.endswith("_raw.mp4")


def test_stage_runs_helpers():
    from talk import stagedense as SD
    assert abs(SD.iou((0, 0, 10, 10), (5, 0, 10, 10)) - 50 / 150) < 1e-9
    eyes = [[0.4, 0.4]] * 60
    for k in (20, 21, 45):                                       # two short blinks
        eyes[k] = [0.05, 0.05]
    assert SD.count_blinks(eyes) == 2
    d = pd.DataFrame({"person": "brady", "class_id": 1, "t_s": [100.0, 110.4, 120.8, 300.0]})
    w = SD.windows("brady", 1, d)
    assert len(w) == 2 and w[0][2] == 3 and abs(w[0][0] - 94.0) < 1e-9 and abs(w[1][1] - 306.0) < 1e-9
    # paced cap: whole runs, about `cap` frames, spread over the class (not the first ones only)
    runs = [{"clip_start_s": float(i), "n_frames": 100} for i in range(40)]
    kept = SD.keep_paced(runs, 1000)
    assert 900 <= sum(c["n_frames"] for c in kept) <= 1100
    assert kept[0]["clip_start_s"] < 10 and kept[-1]["clip_start_s"] > 30
    assert SD.keep_paced(runs[:5], 1000) == runs[:5]
    # overlay dot: a small saturated disc is found; a skin-toned face-like blob and a thin line are not
    import cv2
    hsv = np.zeros((160, 160, 3), np.uint8)
    hsv[..., 1], hsv[..., 2] = 90, 150                           # low-saturation "skin"
    assert not SD.overlay_dot(hsv)
    line = hsv.copy()
    line[80:82, 10:150] = (15, 220, 230)                         # thin bright line: not round
    assert not SD.overlay_dot(line)
    dot = hsv.copy()
    cv2.circle(dot, (130, 30), 8, (15, 220, 230), -1)            # orange dot, ~200 px
    assert SD.overlay_dot(dot)
