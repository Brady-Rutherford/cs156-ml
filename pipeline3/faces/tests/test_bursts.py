"""Dense bursts (every frame of t +- 0.6 s) on synthetic frames: no recording, no network."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

import extract_crops as ec
from test_extract_crops import (TILE_H, TILE_W, TILE_X0, TILES, FakeModels, make_frame,
                                run_class, tiles_table)

FPS = 24.0


class FakeReader:
    """Frames at 24 fps; `order_at(t)` says whose tile sits in each strip slot."""

    def __init__(self, order_at=lambda t: "WBC"):
        self.order_at, self.calls = order_at, 0

    def __call__(self, t0, t1, rows, fresh=False):
        self.calls += 1
        for n in range(int(np.ceil(t0 * FPS)), int(np.floor(t1 * FPS)) + 1):
            t = n / FPS
            yield t, make_frame(self.order_at(t))[rows[0]:rows[1]]


def setup(tmp_path, ring_tiles=None, me_tile_at=None):
    run_class(tmp_path / "strip")                         # strip crops: label templates
    labels = ec.LabelTemplates.from_crops(1, tmp_path / "strip", ec.Config(label_min_crops=4))
    t = tiles_table(np.arange(0, 20, 0.5), lambda t: 0)
    if me_tile_at is not None:                            # the stored Brady tile moves
        k = t["pts_s"].map(me_tile_at)
        t["ncc_me"] = (t["tile_idx"] == k).astype(float)
    return labels, ec.TileIndex(t)


def moments(*rows):
    return pd.DataFrame([{"class_id": 1, "person": p, "t_s": t, "list": "pairs"} for p, t in rows])


def run(tmp_path, labels, tiles, reader, rows):
    return ec.run_bursts_class(1, moments(*rows), reader=reader, tiles=tiles, labels=labels,
                               models=FakeModels(), out_dir=tmp_path / "dense")


def test_burst_is_every_frame_of_the_right_tile(tmp_path):
    labels, tiles = setup(tmp_path)
    s = run(tmp_path, labels, tiles, FakeReader(), [("brady", 10.0), ("watson", 6.0)])
    assert s["written"] == 2 and not s["dropped"]
    ix = pd.read_parquet(tmp_path / "dense" / "index" / "1.parquet")
    b = ix[ix["person"] == "brady"].sort_values("k")
    assert len(b) == 29 and b["k"].tolist() == list(range(29))
    assert np.allclose(np.diff(b["frame_t_s"]), 1 / FPS, atol=1e-3)
    assert abs(b["frame_t_s"].iloc[14] - 10.0) < 1e-3
    for f in b["file"]:
        img = cv2.imread(str(tmp_path / "dense" / f)).astype(float)
        assert img.shape[:2] == (TILE_H, TILE_W)
        assert np.abs(img - TILES["B"]).mean() < 3 < np.abs(img - TILES["C"]).mean()
    assert (b["label_score"] >= 0.8).all() and (b["w"] == TILE_W).all()
    w = ix[ix["person"] == "watson"]
    assert len(w) == 29 and (w["x"] == TILE_X0[0]).all()


def test_reorder_inside_the_window_drops_the_burst(tmp_path):
    labels, tiles = setup(tmp_path)
    # the classmate's tile slides into Brady's slot half-way through the burst
    reader = FakeReader(lambda t: "WCB" if t >= 10.0 else "WBC")
    s = run(tmp_path, labels, tiles, reader, [("brady", 10.0)])
    assert s["written"] == 0 and s["dropped"] == {"label": 1}
    assert not list((tmp_path / "dense").rglob("*.jpg"))   # no classmate tile is written
    log = pd.read_parquet(tmp_path / "dense" / "bursts" / "1.parquet")
    assert log["status"].tolist() == ["label"] and log["n_label_fail"].iloc[0] >= 14


def test_a_frame_or_two_failing_is_tolerated_but_never_written(tmp_path):
    labels, tiles = setup(tmp_path)
    bad = {round(10.0 * FPS) / FPS, round(10.25 * FPS) / FPS}
    reader = FakeReader(lambda t: "WCB" if round(t, 4) in {round(x, 4) for x in bad} else "WBC")
    s = run(tmp_path, labels, tiles, reader, [("brady", 10.0)])
    assert s["written"] == 1
    ix = pd.read_parquet(tmp_path / "dense" / "index" / "1.parquet")
    assert len(ix) == 27 and 14 not in set(ix["k"])
    for f in ix["file"]:
        img = cv2.imread(str(tmp_path / "dense" / f)).astype(float)
        assert np.abs(img - TILES["B"]).mean() < 3


def test_stored_boxes_that_disagree_drop_the_burst_without_decoding(tmp_path):
    labels, tiles = setup(tmp_path, me_tile_at=lambda t: 2 if t >= 11.0 else 1)
    reader = FakeReader()
    s = run(tmp_path, labels, tiles, reader, [("brady", 10.0)])
    assert s["dropped"] == {"reorder": 1} and reader.calls == 0


def test_resume_skips_finished_bursts(tmp_path):
    labels, tiles = setup(tmp_path)
    first = FakeReader()
    run(tmp_path, labels, tiles, first, [("brady", 4.0), ("brady", 14.0)])
    again = FakeReader()
    s = run(tmp_path, labels, tiles, again, [("brady", 4.0), ("brady", 14.0), ("brady", 18.0)])
    assert s["skipped_done"] == 2 and s["written"] == 1 and again.calls == 1
    log = pd.read_parquet(tmp_path / "dense" / "bursts" / "1.parquet")
    assert sorted(log["t_s"]) == [4.0, 14.0, 18.0]


def test_close_bursts_share_one_decode():
    assert ec.burst_groups([10.0, 20.4, 30.8, 80.0]) == [[0, 1, 2], [3]]


def test_equal_quotas_give_away_unused_share():
    q = ec._equal_quotas(pd.Series({1: 2, 2: 50, 3: 50}), 30)
    assert q[1] == 2 and q.sum() == 30 and abs(q[2] - q[3]) <= 1


def test_burst_lists(tmp_path):
    run_class(tmp_path / "faces")
    stage = tmp_path / "stage" / "index"
    stage.mkdir(parents=True)
    pd.DataFrame({"class_id": [1], "person": ["brady"], "t_s": [6.0]}).to_parquet(stage / "1.parquet")
    lists = ec.make_burst_lists(tmp_path / "faces", tmp_path / "stage", per_person=4)
    assert lists["pairs"][["person", "t_s"]].values.tolist() == [["brady", 6.0]]
    st = lists["stills"]
    assert set(st["list"]) == {"stills"} and (st.groupby("person").size() <= 4).all()
    near = st[(st["person"] == "brady") & ((st["t_s"] - 6.0).abs() < 1.3)]
    assert near.empty                                     # nothing next to a pair's burst


def test_crop_rows_are_even():
    assert ec.even_rows(51, 120) == (50, 120) and ec.even_rows(51, 119) == (50, 120)
    assert ec.even_rows(50, 118) == (50, 118)
    cmd = ec.dense_ffmpeg_cmd("in.mp4", 10.0, 1.3, (50, 120))
    assert "crop=iw:70:0:50,showinfo" in cmd and "-fps_mode" in cmd and "fps=" not in " ".join(cmd)


# --------------------------------------------------------------------------- audio of a burst

import shutil
import subprocess
import wave

import pytest

HAS_FFMPEG = shutil.which("ffmpeg") is not None


def synthetic_clip(path, flash_t=2.0, dur=4.0):
    """24 fps clip with one white frame at flash_t and a 2 ms click at flash_t."""
    v = (f"color=c=black:s=320x96:r=24:d={dur},"
         f"drawbox=x=0:y=0:w=320:h=96:color=white:t=fill:enable='eq(n,{int(round(flash_t * 24))})'")
    a = f"aevalsrc='if(between(t,{flash_t},{flash_t}+0.002),0.9,0)':s=48000:d={dur}"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", v, "-f", "lavfi", "-i", a,
                    "-c:v", "libx264", "-g", "250", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-b:a", "128k", "-shortest", str(path)], check=True)
    return path


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_audio_and_frame_times_line_up(tmp_path):
    hands, _c, _e = ec._oncue()
    clip = synthetic_clip(tmp_path / "clip.mp4")
    media = hands.probe(str(clip))
    reader = ec.make_dense_reader(lambda fresh: str(clip), media)
    frames = list(reader(1.4, 2.6, (0, 96)))
    assert len(frames) == 29                               # every frame of t +- 0.6 s
    assert np.allclose(np.diff([t for t, _ in frames]), 1 / 24, atol=1e-3)
    t_flash = max(frames, key=lambda f: float(f[1].mean()))[0]
    start, x = ec.read_audio(str(clip), 1.0, 3.0, media)
    assert len(x) == 2 * ec.AUDIO_SR and abs(start - 1.0) < 1 / ec.AUDIO_SR + 1e-9
    t_click = start + int(np.argmax(np.abs(x))) / ec.AUDIO_SR
    assert abs(t_flash - 2.0) < 1e-3
    assert abs(t_click - t_flash) < 0.005                  # within 5 ms


def written_log(out, person="brady", t=2.0):
    (out / "bursts").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([[1, person, "stills", t, "written", 29, 0, 29, 0.5]],
                 columns=ec.BURST_LOG_COLS).to_parquet(out / "bursts" / "1.parquet")


def voice_rows(*rows):
    return pd.DataFrame([{"class_id": 1, "role": r, "start_s": a, "end_s": b, "room_main": True,
                          "inferred": r == "prof", "word_bearing": True} for r, a, b in rows])


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_audio_is_never_written_when_someone_else_speaks(tmp_path):
    hands, _c, _e = ec._oncue()
    clip = synthetic_clip(tmp_path / "clip.mp4")
    src = (lambda fresh: str(clip), hands.probe(str(clip)))
    row = {"a_start_s": 0.0, "v_start_s": 0.0, "av_lag_s": 0.1}
    cases = {"student": voice_rows(("me", 1.5, 2.5), ("student", 3.2, 4.0)),   # 0.2 s past the margin edge
             "prof_for_brady": voice_rows(("me", 1.5, 2.5), ("prof", 0.2, 0.6)),
             "alone": voice_rows(("me", 1.5, 2.5), ("student", 3.6, 4.0))}
    for name, voice in cases.items():
        out = tmp_path / name
        written_log(out)
        s = ec.run_burst_audio_class(1, out_dir=out, source=src, voice=voice, words=None, class_row=row)
        lg = pd.read_parquet(out / "bursts" / "1.parquet")
        wavs = list(out.rglob("*.wav"))
        if name == "alone":
            assert s["with_audio"] == 1 and len(wavs) == 1 and bool(lg["audio"].iloc[0])
            assert lg["speaking"].iloc[0] and abs(lg["speech_share"].iloc[0] - 0.833) < 0.01
            with wave.open(str(wavs[0])) as w:
                assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 24000)
                assert w.getnframes() == 48000
        else:
            assert s["with_audio"] == 0 and not wavs and not bool(lg["audio"].iloc[0])
            assert lg["audio_reason"].iloc[0] == "other_speaker"


def test_watson_turns_are_his_but_brady_counts_as_someone_else():
    v = voice_rows(("prof", 0.0, 10.0), ("me", 9.0, 9.5))
    st = ec.speech_table(v, None, "watson", np.array([3.0, 8.0]))
    assert st["audio_ok"].tolist() == [True, False] and st["speaking"].all()
    one = ec.speech_at(v, None, "watson", 3.0)
    assert one["audio_ok"] and one["speech_share"] == 1.0


def test_box_jitter_is_not_a_reorder_but_a_tile_move_is():
    t = tiles_table(np.arange(0, 20, 0.5), lambda t: 0)
    jitter = (t["tile_idx"] == 1) & t["pts_s"].isin([10.0, 11.0])
    t.loc[jitter, "x1"] += 5                              # the ring makes an edge move 5 px
    box, why = ec.burst_box(ec.TileIndex(t), 10.0, "brady")
    assert why == "ok" and box[0] == TILE_X0[1]
    t.loc[(t["tile_idx"] == 1) & (t["pts_s"] == 10.5), "ncc_me"] = 0     # unidentified inside
    t.loc[(t["tile_idx"] == 1) & (t["pts_s"] == 11.0), "ncc_me"] = 0     # ... and at the edge
    assert ec.burst_box(ec.TileIndex(t), 10.0, "brady")[1] == "ok"       # found 0.5 s further out
    t.loc[(t["tile_idx"] == 1) & (t["pts_s"].between(11.0, 12.0)), "ncc_me"] = 0
    assert ec.burst_box(ec.TileIndex(t), 10.0, "brady")[1] == "no_box"
