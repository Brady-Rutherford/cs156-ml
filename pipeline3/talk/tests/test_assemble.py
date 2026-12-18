"""The assembler on invented faces and tones: durations, layout, the AI label in every sampled
frame and in the metadata, both styles, avatars, and the refusal to write into public code."""

import json

import numpy as np
import pytest

from synth import frames_npz, tone, write_wav
from talk import assemble as AS
from talk import common as C
from talk.classroom import ClassLayout


def _inputs(tmp_path):
    wavs = {0: write_wav(tmp_path / "AIGEN_line_000_watson.wav", tone(1.0, 220, 24000), 24000),
            1: write_wav(tmp_path / "AIGEN_line_001_brady.wav", tone(1.3, 330, 48000), 48000)}
    script = tmp_path / "script.jsonl"
    script.write_text(json.dumps({"speaker": "watson", "text": "Hey man, is this a test?"}) + "\n"
                      + json.dumps({"speaker": "brady", "text": "It is a test of the layout.", "hand": True,
                                    "react": ["heart"]}) + "\n")
    faces = {"brady": frames_npz(tmp_path / "b.npz", colour=(200, 150, 120)),
             "watson": frames_npz(tmp_path / "w.npz", colour=(120, 150, 200), seed=1)}
    return script, wavs, faces


@pytest.mark.parametrize("style", ["classroom", "call"])
def test_assemble_durations_label_metadata(tmp_path, style):
    script, wavs, faces = _inputs(tmp_path)
    cfg = AS.Config()
    cfg.style = style
    out = tmp_path / f"out_{style}.mp4"
    rep = AS.assemble(script, out, cfg, wav_dir=tmp_path, faces=faces)
    assert rep["label_visible"] and rep["metadata_ok"] and rep["duration_ok"], rep
    side = json.loads(out.with_suffix(".json").read_text())
    spans = [(ln["start_s"], ln["end_s"]) for ln in side["lines"]]
    assert abs((spans[0][1] - spans[0][0]) - 1.0) < 0.02 and abs((spans[1][1] - spans[1][0]) - 1.3) < 0.02
    assert abs(spans[1][0] - spans[0][1] - cfg.gap_s) < 0.02
    assert side["ai_generated"] is True and side["hands"], side["hands"]
    W, H = cfg.lay().size
    assert C.ffprobe_tags(out).get("ai_generated") == "true"
    import subprocess
    r = subprocess.run([C.ffmpeg_bin("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height", "-of", "csv=p=0", str(out)], capture_output=True, text=True)
    assert r.stdout.strip() == f"{W},{H}"


def test_classroom_layout_geometry():
    L = ClassLayout()
    bx, by, bw, bh = L.px(L.banner)
    wx, wy, ww, wh = L.px(L.white)
    gx = L.px(L.gutter)[0]
    boxes = [L.px(b, even=True) for b in L.debaters.values()]
    for (x, y, w, h) in boxes:
        assert w == h                                         # squares
        assert y >= by + bh                                   # under the banner
        assert x + w <= gx and y + h <= L.H                   # inside the page, left of the gutter
    (x0, y0, w0, h0), (x1, y1, w1, h1) = boxes
    assert y1 >= y0 + h0                                      # stacked, no overlap
    assert L.poll[0] * L.W < x0                               # poll text starts left of the tiles
    assert len(L.strip_tiles()) == L.strip_n


def test_refuses_public_output_path():
    with pytest.raises(SystemExit):
        AS.check_private(C.HERE / "video.mp4")
    AS.check_private(C.OUT / "video" / "ok.mp4")


def test_avatar_disc_keeps_marks_visible():
    dark_on_clear = np.zeros((40, 80, 4), np.uint8)
    dark_on_clear[10:30, 10:70] = (10, 10, 10, 255)           # black line art, transparent background
    out = AS.image_disc(dark_on_clear, 60)
    assert out[30, 30, :3].mean() < 60                       # the mark is still dark
    assert out[8, 30, :3].mean() > 200                       # on a light disc
    light_on_clear = np.zeros((40, 40, 4), np.uint8)
    light_on_clear[10:30, 10:30] = (250, 250, 250, 255)
    assert AS.image_disc(light_on_clear, 60)[6, 30, :3].mean() < 100      # light mark: dark disc
    on_white = np.full((50, 50, 3), 255, np.uint8)
    on_white[20:30, 20:30] = (200, 30, 30)                    # a blue mark (BGR input)
    d = AS.image_disc(on_white, 60)                           # RGBA output
    assert d[30, 30, 2] > 150 and d[30, 30, 0] < 100          # still blue, contained whole
    assert d[6, 30, :3].min() > 240                           # white disc around it
    assert d[0, 0, 3] == 0 and d[30, 30, 3] == 255            # round


def test_segments_and_parts_join(tmp_path):
    script, wavs, faces = _inputs(tmp_path)
    rows = [json.loads(x) for x in script.read_text().splitlines()]
    rows[1]["segment_title"] = "Second segment question?"
    script.write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg = AS.Config()
    lines = AS.read_script(script)
    _track, spans, total = AS.build_audio(AS.find_line_wavs(lines, tmp_path, {}, {}), cfg)
    topics = AS.topic_times(cfg, lines, spans)
    assert [t for _, t in topics] == [cfg.topic_title, "Second segment question?"]
    assert spans[0][1] <= topics[1][0] <= spans[1][0]
    out = tmp_path / "parts.mp4"
    for k in range(2):
        r = AS.assemble(script, out, cfg, wav_dir=tmp_path, faces=faces, part=(k, 2))
        assert r["frames"] > 0
    rep = AS.assemble(script, out, cfg, wav_dir=tmp_path, faces=faces, join=2)
    assert rep["label_visible"] and rep["metadata_ok"] and rep["duration_ok"], rep
    assert not list(tmp_path.glob("parts.part*of2.mp4"))          # parts removed after a good join


def test_strip_tiles_show_our_faces_and_students_move_right(tmp_path):
    """With strip tracks for both debaters the first two strip tiles show those frames (the
    professor first) with their tags, and the students start at tile 2."""
    import cv2
    script, wavs, faces = _inputs(tmp_path)
    n = 80
    strips = {}
    for p, col in (("watson", (20, 200, 20)), ("brady", (200, 20, 200))):
        fr = np.zeros((n, 96, 96, 3), np.uint8)
        fr[:] = col
        strips[p] = str(C.save_frames(tmp_path / f"strip_{p}.npz", fr, person=p))
    cfg = AS.Config()
    cfg.strip_ours = strips
    L = cfg.lay()
    assert L.ours_tiles == 2 and L.student_boxes(3)[0] == L.strip_tiles()[2]
    out = tmp_path / "strip.mp4"
    rep = AS.assemble(script, out, cfg, wav_dir=tmp_path, faces=faces)
    assert rep["label_visible"] and rep["duration_ok"], rep
    img = AS.grab(out, 0.8, L.W, L.H)
    tiles = L.strip_tiles()
    for k, col in ((0, (20, 200, 20)), (1, (200, 20, 200))):
        x, y, w, h = tiles[k]
        mid = img[y + h // 4:y + h // 2, x + w // 3:x + 2 * w // 3].reshape(-1, 3).mean(0)
        assert np.abs(mid - np.array(col)).max() < 40, (k, mid)


def test_idle_cycle_uses_the_loop_period(tmp_path):
    """An idle clip one frame short of its loop still follows the loop's clock."""
    clip = frames_npz(tmp_path / "idle.npz", n=9)
    tr = AS.TileTrack("brady", [], [], {}, clip, cycle=True, periods=[10])
    fps = C.Clip(clip).fps
    key9, _ = tr.source(9 / fps + 1e-4)                     # frame 9 of a 10-frame loop: clamped to 8
    key10, _ = tr.source(10 / fps + 1e-4)                   # one period later: frame 0 again
    assert key9.endswith(":8") and key10.endswith(":0")
