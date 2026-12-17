"""Synthetic tests for the face-crop extractor. No recording, network, model file or real
person is used: tiles are smooth random textures, the face detector and the embedding model are
replaced by fakes that report known boxes."""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import census
import extract_crops as ec

# --------------------------------------------------------------------------- synthetic world

TILE_W, TILE_H = 90, 68
STRIP_Y0 = 20
TILE_X0 = (4, 98, 192)            # leftmost = Watson, middle = Brady, right = a classmate
TILE_FACE = (35, 20, 20, 20)      # face box inside a tile (x, y, w, h)
SCALE = 3                         # stage cells are tiles scaled up 3x
CELL_B = (300, 120)               # Brady's stage cell (x, y)
CELL_C = (20, 120)                # the classmate's stage cell
FRAME_H, FRAME_W = 360, 600


LABELS = {"W": [(8, 30)], "B": [(8, 20), (26, 60)], "C": [(10, 18), (24, 30), (36, 45)]}


def texture(seed: int, key: str) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 255, (TILE_H, TILE_W, 3), dtype=np.uint8)
    t = cv2.GaussianBlur(t, (0, 0), 3)
    t = cv2.normalize(t, None, 20, 200, cv2.NORM_MINMAX)
    for a, b in LABELS[key]:                             # the name label: white "text" blocks
        t[56:63, a:b] = 255
    return t


TILES = {"W": texture(1, "W"), "B": texture(2, "B"), "C": texture(3, "C")}


def make_frame(order: str = "WBC") -> np.ndarray:
    """`order`: whose tile sits at each strip position (the strip can reorder)."""
    f = np.full((FRAME_H, FRAME_W, 3), 30, np.uint8)
    for x0, key in zip(TILE_X0, order, strict=True):
        f[STRIP_Y0:STRIP_Y0 + TILE_H, x0:x0 + TILE_W] = TILES[key]
    for (cx, cy), key in ((CELL_B, "B"), (CELL_C, "C")):
        big = cv2.resize(TILES[key], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
        f[cy:cy + big.shape[0], cx:cx + big.shape[1]] = big[:FRAME_H - cy]
    return f


def face_row(x, y, w, h, score) -> np.ndarray:
    """A YuNet-style row with level eyes and a centred nose (roll 0, yaw 0)."""
    row = np.zeros(15, np.float32)
    row[:4] = (x, y, w, h)
    row[4:10] = (x + 0.3 * w, y + 0.35 * h, x + 0.7 * w, y + 0.35 * h, x + 0.5 * w, y + 0.6 * h)
    row[14] = score
    return row


def stage_face(cell) -> np.ndarray:
    x, y, w, h = TILE_FACE
    return face_row(cell[0] + x * SCALE, cell[1] + y * SCALE, w * SCALE, h * SCALE, 0.95)


class FakeModels:
    """Stands in for YuNet and SFace: the stage has two known faces, every tile one."""

    sface = True

    def detect(self, img, scale=1.0, score=0.5):
        if img.shape[0] > 150:                           # the stage region below the strip
            y_from = FRAME_H - img.shape[0]
            faces = np.stack([stage_face(CELL_B), stage_face(CELL_C)])
            faces[:, 1] -= y_from
            faces[:, 5:14:2] -= y_from
            return faces
        return face_row(*TILE_FACE, 0.9)[None]

    def embed(self, frame, face_row):
        e = np.zeros(128, np.float32)
        e[0 if face_row[0] > 250 else 1] = 1.0           # Brady's cell vs the classmate's
        return e


def tiles_table(times, ring_tile_at) -> pd.DataFrame:
    rows = []
    for t in times:
        for k, x0 in enumerate(TILE_X0):
            rows.append({"pts_s": float(t), "tile_idx": k, "x0": x0, "x1": x0 + TILE_W,
                         "y0": STRIP_Y0, "y1": STRIP_Y0 + TILE_H,
                         "border": 0.6 if ring_tile_at(t) == k else 0.0,
                         "ncc_me": 1.0 if k == 1 else 0.0, "frac_hand_s1": 0.0,
                         "overlay": False})
    return pd.DataFrame(rows)


def voice_table(events) -> pd.DataFrame:
    return pd.DataFrame([{"role": r, "start_s": a, "end_s": b, "room_main": True}
                         for r, a, b in events],
                        columns=["role", "start_s", "end_s", "room_main"])


SMALL = ec.Config(w_min_quiet=3, w_window_min=2, w_window_s=10.0, w_pad_s=5.0, min_refs=3)


# --------------------------------------------------------------------------- helpers


def test_spans_helpers():
    assert ec.inside([0.5, 2.0, 5.0], [(0, 1), (1.5, 2.5)]).tolist() == [True, True, False]
    assert ec.merge_spans([(0, 1), (1.5, 2), (5, 6)], gap=0.6) == [(0, 2), (5, 6)]
    assert ec.subtract_spans([(0, 10)], [(2, 3), (8, 12)]) == [(0, 2), (3, 8)]


def test_short_error_removes_urls():
    msg = ec.short_error(RuntimeError("failed https://cdn.example/x.mp4?Signature=abc&Key=1 now"))
    assert "Signature" not in msg and "abc" not in msg


def test_label_band_found_above_white_text():
    y0, src = ec.label_band_top(TILES["B"])
    assert src == "measured" and 53 <= y0 <= 56


def test_label_band_default_when_no_text():
    tile = np.full((68, 90, 3), 60, np.uint8)
    y0, src = ec.label_band_top(tile)
    assert src == "default" and y0 == 68 - round(0.22 * 68)


def test_brady_allowed():
    assert ec.brady_allowed("located", 0.98)[0]
    assert ec.brady_allowed("located", float("nan"))[0]
    assert not ec.brady_allowed("tracking_failed", 0.98)[0]
    assert not ec.brady_allowed("located", 0.6)[0]
    assert not ec.brady_allowed(None, 1.0)[0]


def test_tile_index_lookup():
    ti = ec.TileIndex(tiles_table([0.0, 0.5, 2.0], lambda t: 0))
    assert ti.at(2.0) is not None and ti.at(1.0) is not None and ti.at(10.0) is None
    assert len(ti.at(0.0)["x0"]) == 3


# --------------------------------------------------------------------------- Watson's tile


def test_watson_spans_from_quiet_rings():
    times = np.arange(0, 60, 0.5)
    # the professor (leftmost) speaks except during a student's logged turn at 20-30 s
    tiles = tiles_table(times, lambda t: 2 if 20 <= t < 30 else 0)
    voice = voice_table([("student", 20, 30)])
    spans, info = ec.watson_spans(tiles, voice, SMALL)
    assert info["share_left"] == 1.0 and info["reason"] == "ok"
    assert spans and spans[0][0] <= 0 and spans[-1][1] >= 59


def test_watson_rejected_when_quiet_rings_are_elsewhere():
    times = np.arange(0, 60, 0.5)
    tiles = tiles_table(times, lambda t: 2)
    spans, info = ec.watson_spans(tiles, voice_table([]), SMALL)
    assert spans == [] and "leftmost" in info["reason"]


def test_watson_window_dropped_after_a_reorder():
    times = np.arange(0, 300, 0.5)
    # in 30-40 s the unlogged speaker's ring sits on another tile: the window is dropped
    tiles = tiles_table(times, lambda t: 2 if 30 <= t < 40 else 0)
    spans, info = ec.watson_spans(tiles, voice_table([]), SMALL)
    assert info["n_windows_bad"] == 1
    assert not ec.inside([35.0], spans)[0] and ec.inside([10.0, 50.0], spans).all()


def test_watson_needs_evidence():
    tiles = tiles_table(np.arange(0, 5, 0.5), lambda t: 0)
    spans, info = ec.watson_spans(tiles, voice_table([]), ec.Config())
    assert spans == [] and "too few" in info["reason"]


# --------------------------------------------------------------------------- stage matching


def test_strip_match_finds_the_scaled_tile():
    f = make_frame()
    band = cv2.GaussianBlur(f[STRIP_Y0:STRIP_Y0 + TILE_H], (0, 0), 0.7)
    x, y, w, h = stage_face(CELL_B)[:4]
    cx, cy = x + w / 2, y + h / 2 + 0.15 * h
    tm = f[int(cy - 1.2 * h):int(cy + 1.2 * h), int(cx - 1.1 * w):int(cx + 1.1 * w)]
    spans = np.array([[x0, x0 + TILE_W] for x0 in TILE_X0])
    s = ec.strip_match(cv2.GaussianBlur(tm, (0, 0), 0.7), w, band, spans, (8, 30))
    assert int(np.argmax(s)) == 1
    assert s[1] - max(s[0], s[2]) > 0.2


def test_crop_box_clipped_and_overlap():
    box = ec.crop_box(np.array([10, 10, 40, 40]), 0.3, (0, 5, 100, 100))
    assert box == (0, 5, 62, 62)
    assert ec.boxes_overlap(box, np.array([50, 50, 20, 20]))
    assert not ec.boxes_overlap(box, np.array([70, 70, 10, 10]))


# --------------------------------------------------------------------------- one class


def class_data(status="located", people=ec.PEOPLE) -> ec.ClassData:
    times = np.arange(0, 20, 0.5)
    return ec.ClassData(1, tiles_table(times, lambda t: 0), voice_table([("me", 4, 6)]),
                        breakouts=[(16, 30)], T_end=20.0, tile_status=status,
                        track_valid_share=1.0, people=people)


def run_class(out, cfg=SMALL, people=ec.PEOPLE, status="located", order="WBC", labels_dir=None):
    labels = ec.LabelTemplates.from_crops(1, labels_dir, cfg) if labels_dir else None
    ex = ec.ClassExtractor(class_data(status, people), FakeModels(), cfg, labels)
    frame = make_frame(order)
    for t in np.arange(0, 20, 2.0):
        ex.process(float(t), frame.copy())
    res = ex.finish()
    ec.write_result(res, out)
    return res


STAGE = ec.Config(w_min_quiet=3, w_window_min=2, w_window_s=10.0, w_pad_s=5.0, min_refs=3,
                  stage=True, label_min_crops=4)


def test_strip_run_writes_only_the_two_tiles(tmp_path):
    run_class(tmp_path)
    df = pd.read_parquet(ec.index_path(1, tmp_path))
    assert set(df["person"]) == {"brady", "watson"} and set(df["source"]) == {"strip"}
    # 0..14 s; 16 and 18 s are in a breakout
    assert len(df.query("person == 'brady'")) == 8 and len(df.query("person == 'watson'")) == 8
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.jpg"))
    assert files == sorted(df["file"])
    assert df.query("person == 'brady'")["speaking"].sum() == 2      # voice event at 4-6 s
    meta = json.loads((tmp_path / "index" / "1.meta.json").read_text())
    assert meta["counts"]["breakout"] == 2


def test_stage_run_keeps_only_brady_and_never_the_classmate(tmp_path):
    run_class(tmp_path / "strip")
    res = run_class(tmp_path / "stage", STAGE, labels_dir=tmp_path / "strip")
    df = pd.read_parquet(ec.index_path(1, tmp_path / "stage"))
    assert set(df["source"]) == {"stage"} and set(df["person"]) == {"brady"} and len(df) == 8
    files = sorted(p.relative_to(tmp_path / "stage").as_posix()
                   for p in (tmp_path / "stage").rglob("*.jpg"))
    assert files == sorted(df["file"]) and all(f.startswith("brady/") for f in files)
    assert (df["x"] >= 250).all() and (df["match_margin"] > 0.2).all()
    assert df["sface_sim"].min() > 0.99 and (df["label_score"] >= 0.8).all()
    assert (df["pose_droll"] < 1).all() and (df["pose_dyaw"] < 0.05).all()
    assert res.meta["stage"]["stage_candidates"] == 8


def test_stage_run_follows_the_label_after_a_reorder(tmp_path):
    """Brady's tile moved to the right-hand slot and the classmate's took his stored slot: the
    label check finds Brady's tile where it is now, and the classmate's stage face, which
    matches Brady's old slot, is not attributed to him."""
    run_class(tmp_path / "strip")
    res = run_class(tmp_path / "stage", STAGE, order="WCB", labels_dir=tmp_path / "strip")
    assert {r["person"] for r in res.rows} == {"brady"}
    assert all(r["x"] >= 250 and r["tile_idx"] == 2 for r in res.rows)


def test_stage_run_without_labels_writes_nothing(tmp_path):
    res = run_class(tmp_path / "stage", STAGE, labels_dir=tmp_path / "nothing")
    assert res.rows == []


def test_stage_pose_disagreement_rejects(tmp_path, monkeypatch):
    run_class(tmp_path / "strip")
    real = FakeModels.detect

    def tilted(self, img, scale=1.0, score=0.5):
        f = real(self, img, scale, score)
        if img.shape[0] <= 150:                          # tiles: tilt the face by ~20 degrees
            f[:, 7] += 0.36 * f[:, 2]
        return f

    monkeypatch.setattr(FakeModels, "detect", tilted)
    res = run_class(tmp_path / "stage", STAGE, labels_dir=tmp_path / "strip")
    assert res.rows == []


def test_crops_are_native_size_jpeg(tmp_path):
    run_class(tmp_path)
    df = pd.read_parquet(ec.index_path(1, tmp_path))
    r = df[df["person"] == "watson"].iloc[0]
    img = cv2.imread(str(tmp_path / r["file"]))
    assert img.shape[:2] == (TILE_H, TILE_W) == (r["h"], r["w"])
    assert 53 <= r["label_y0"] <= 56 and r["face_w"] == TILE_FACE[2]


def test_stage_needs_references(tmp_path):
    run_class(tmp_path / "strip")
    cfg = ec.Config(w_min_quiet=3, w_window_min=2, w_window_s=10.0, w_pad_s=5.0, min_refs=50,
                    stage=True, label_min_crops=4)
    res = run_class(tmp_path / "stage", cfg, labels_dir=tmp_path / "strip")
    assert res.rows == []


def test_brady_only_class_and_failed_tracking(tmp_path):
    res = run_class(tmp_path / "a", people=("brady",))
    assert {r["person"] for r in res.rows} == {"brady"}
    res = run_class(tmp_path / "b", status="tracking_failed")
    assert {r["person"] for r in res.rows} == {"watson"}


def test_rerun_replaces_partial_output(tmp_path):
    stale = tmp_path / "brady" / "1" / "strip_000000999.jpg"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"partial")
    run_class(tmp_path)
    assert not stale.exists()


def test_label_templates_tell_the_tiles_apart(tmp_path):
    run_class(tmp_path)
    lt = ec.LabelTemplates.from_crops(1, tmp_path, SMALL.__class__(label_min_crops=4))
    assert lt.people() == {"brady", "watson"}
    assert lt.score(TILES["B"], "brady")[0] and not lt.score(TILES["C"], "brady")[0]
    assert lt.score(TILES["W"], "watson")[0] and not lt.score(TILES["B"], "watson")[0]


def test_census_reports_numbers(tmp_path):
    run_class(tmp_path)
    df, metas = census.load(tmp_path)
    text = census.report(df, metas, tmp_path)
    assert "brady   strip  n=     8" in text and "watson  strip  n=     8" in text


# --------------------------------------------------------------------------- class selection


def classes_table():
    rows, cid = [], 1000
    for sem, term in enumerate(["F1", "S1", "F2"], start=1):
        for course in ["AA", "BB", "CC"]:
            for _ in range(4):
                rows.append({"class_id": cid, "term": term, "semester_idx": sem,
                             "course_code": course, "tile_status": "located"})
                cid += 1
    df = pd.DataFrame(rows)
    df.loc[df.index[:2], "tile_status"] = "tracking_failed"
    return df


def test_brady_extra_spread_and_reproducible():
    c = classes_table()
    a = ec.brady_extra_ids(c, 9, seed=1)
    assert a == ec.brady_extra_ids(c, 9, seed=1)
    assert a != ec.brady_extra_ids(c, 9, seed=2)
    picked = c.set_index("class_id").loc[a]
    assert picked.groupby("term").size().tolist() == [3, 3, 3]
    assert (picked.groupby("term")["course_code"].nunique() == 3).all()
    assert not set(a) & {1000, 1001}                     # failed tracking never picked


def test_brady_extra_excludes_and_respects_scanned():
    c = classes_table()
    out = ec.brady_extra_ids(c, 100, exclude={1010}, scanned=set(range(1000, 1020)))
    assert 1010 not in out and set(out) <= set(range(1002, 1020)) and len(out) == 17


def test_watson_class_ids_from_teacher():
    c = pd.DataFrame({"class_id": [1, 2, 3, 4, 5],
                      "course_code": ["CS156", "CS156", "IL1", "XX", "IL1"]})
    teacher = {1: "t1", 2: "t1", 3: "t1", 4: "t2", 5: None}
    assert ec.watson_class_ids(c, teacher.get, "CS156") == [1, 2, 3]
    assert ec.watson_class_ids(c, teacher.get, "CS156", scanned={1, 3}) == [1, 3]


def test_no_ids_or_addresses_in_public_files():
    here = Path(ec.__file__).resolve().parent
    for p in [*here.glob("*.py"), *here.glob("*.md"), *here.glob("tests/*.py")]:
        text = p.read_text()
        assert not re.search(r"\b1\d{5}\b", text), f"a class id in {p.name}"
        assert not re.search(r"[\w.]+@[\w-]+\.\w+", text), f"an address in {p.name}"
