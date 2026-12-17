"""The data rules on invented tiles: crop, filters, name check, split, sampling, cache."""

import json

import cv2
import numpy as np
import pandas as pd

from faces.ae import dataset as D

GREEN = (148, 184, 0)                      # BGR of a speaking ring


def make_tile(w=84, h=68, label="Abcde", ring=False, seed=0, face_y=14, bg=(120, 140, 160)):
    """An invented tile: flat background, a skin-coloured ellipse as the 'face', a white
    name label in the bottom 20 rows, optionally the 5 px green ring."""
    rng = np.random.default_rng(seed)
    t = np.zeros((h, w, 3), np.uint8)
    t[:] = bg
    t = np.clip(t + rng.normal(0, 3, t.shape), 0, 255).astype(np.uint8)
    cv2.ellipse(t, (w // 2, face_y + 12), (9, 12), 0, 0, 360, (90, 140, 200), -1)
    if label:
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)[0]
        cv2.putText(t, label, ((w - size[0]) // 2, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (255, 255, 255), 1, cv2.LINE_AA)
    if ring:
        cv2.rectangle(t, (0, 0), (w - 1, h - 1), GREEN, 5)
    return t


def index_row(cid, person, i, w=84, h=68, **kw):
    r = dict(class_id=cid, t_s=2.0 * i, person=person, source="strip",
             file=f"{person}/{cid}/strip_{i:09d}.jpg", w=w, h=h, face_x=w / 2 - 9.0, face_y=14.0,
             face_w=18.0, face_h=24.0, face_score=0.9, label_y0=h - 20, hand_icon=False,
             ring=False, speaking=bool(i % 3 == 0), sharp_face=100.0 + i, consistency=0.9)
    r.update(kw)
    return r


# --------------------------------------------------------------------------- pieces


def test_quotas_water_fill():
    counts = pd.Series({1: 5, 2: 100, 3: 40, 4: 100})
    q = D.quotas(counts, 150)
    assert q.sum() == 150 and (q <= counts).all()
    assert q[1] == 5 and q[3] == 40 and abs(q[2] - q[4]) <= 1
    assert D.quotas(counts, 10_000).equals(counts)
    assert D.quotas(pd.Series({1: 3, 2: 3}), 5).sum() == 5


def test_even_pick_spread():
    p = D.even_pick(100, 10)
    assert len(p) == 10 and len(set(p)) == 10 and p.min() < 10 and p.max() > 90


def test_split_whole_classes_and_both_people():
    rows = []
    for cid in range(1, 25):
        h = 113 if cid <= 10 else 68
        people = ("brady",) if cid == 24 else ("brady", "watson")
        for p in people:
            rows += [index_row(cid, p, i, h=h, w=141 if h == 113 else 84) for i in range(5)]
    df = pd.DataFrame(rows)
    df["label_y0"] = df["h"] - 19
    s1 = D.split_classes(df, seed=0)
    assert s1["class_id"].is_unique                          # one split per class
    assert set(s1["class_id"]) == set(df["class_id"])
    assert s1.loc[s1["class_id"] == 24, "split"].item() == "train"   # one person only
    for sp in ("val", "test"):
        part = s1[s1["split"] == sp]
        assert len(part) >= 2 and set(part["era"]) == {"large", "small"}
        assert (part["n_brady"] > 0).all() and (part["n_watson"] > 0).all()
    assert s1.equals(D.split_classes(df, seed=0))            # fixed seed
    assert not s1["split"].equals(D.split_classes(df, seed=1)["split"])


def test_crop_excludes_label_and_ring():
    tile = make_tile(label="Abcde", ring=True)
    tile[48:] = (0, 0, 255)                                  # a red label band from row 48
    rule = D.CropRule(size=48)
    # a box that reaches into the ring on the left and into the label at the bottom
    out = crop_rgb = D.crop_image(tile, x0=2.0, y0=20.0, side=34.0, label_y0=48, rule=rule)
    assert out.shape == (48, 48, 3) and out.dtype == np.uint8
    r, g, b = (crop_rgb[..., i].astype(int) for i in range(3))
    assert not ((r > 200) & (g < 60) & (b < 60)).any(), "label band leaked into the crop"
    assert not ((g > 150) & (r < 60) & (b > 100)).any(), "ring leaked into the crop"


def test_label_top_never_below_band():
    df = pd.DataFrame([index_row(1, "brady", 0, label_y0=60)])   # descender-only measurement
    assert D.label_top(df)[0] == 68 - 20


def test_filters_drop_label_overlap_corner_hand_and_odd_tiles():
    rows = [index_row(1, "brady", i) for i in range(20)]
    rows[0]["face_y"] = 40.0                                 # chin deep in the label band
    rows[1]["face_x"], rows[1]["face_y"] = 1.0, 2.0          # top-left corner (icons)
    rows[2]["hand_icon"] = True
    rows[3]["consistency"] = -0.2                            # overlay
    rows[4]["face_w"] = np.nan                               # no face
    df = pd.DataFrame(rows)
    df["label_score"], df["label_width"] = 0.95, 1.0
    df.loc[5, "label_score"] = 0.3                           # another name
    r = D.filter_reasons(df, D.crop_boxes(df), D.RULE)
    assert r.loc[0, "chin_in_label"] and r.loc[1, "icon_corner"] and r.loc[2, "hand_icon"]
    assert r.loc[3, "odd_tile"] and r.loc[4, "no_face"] and r.loc[5, "other_label"]
    assert not r.loc[0:5, "keep"].any() and r.loc[6:, "keep"].sum() >= 12


# --------------------------------------------------------------------------- end to end


def _write_faces(root, n_classes=6, per=30, odd=(("brady", 2, 3),)):
    """Invented crops of two invented people; `odd` puts another name on some tiles."""
    rows = []
    for cid in range(1, n_classes + 1):
        for person, label, bg in (("brady", "Abcde", (120, 140, 160)),
                                  ("watson", "Pq Wxyz", (60, 60, 70))):
            for i in range(per):
                lab = label
                for p_odd, c_odd, n_odd in odd:
                    if person == p_odd and cid == c_odd and i < n_odd:
                        lab = "Mnopqrstu"
                t = make_tile(label=lab, seed=cid * 1000 + i, bg=bg)
                r = index_row(cid, person, i)
                f = root / r["file"]
                f.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(f), t)
                rows.append(r)
    idx = root / "index"
    idx.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    for cid, g in df.groupby("class_id"):
        g.to_parquet(idx / f"{cid}.parquet", index=False)
    return df


def test_label_scores_flag_another_name(tmp_path):
    _write_faces(tmp_path, n_classes=2, per=40, odd=(("brady", 1, 4),))
    df = D.load_index(tmp_path)
    score, width = D.label_scores(df, tmp_path, min_group=20)
    odd = (df["person"] == "brady") & (df["class_id"] == 1) & (df["t_s"] < 8)
    ok = ~odd
    assert score[ok].min() > 0.8, score[ok].min()
    flagged = (score < 0.8) | (np.abs(width - 1) > 0.2)
    assert flagged[odd.to_numpy()].all()
    assert flagged[ok.to_numpy()].mean() < 0.05


def test_build_cache(tmp_path):
    _write_faces(tmp_path)
    out = tmp_path / "ae_data" / "faces.npz"
    rep = D.build(tmp_path, out, D.CropRule(size=32), cap_per_person=100, seed=0)
    z = np.load(out)
    n = len(z["images"])
    assert z["images"].shape == (n, 32, 32, 3) and z["images"].dtype == np.uint8
    for key in ("person", "class_id", "split", "speaking", "t_s", "face_px", "fill"):
        assert len(z[key]) == n
    meta = json.loads(str(z["meta"]))
    assert len(meta["face_box"]) == 4 and meta["people"] == ["brady", "watson"]
    for p in (0, 1):
        assert (z["person"] == p).sum() <= 100
    # a class is in one split only, and the csv agrees with the arrays
    split = pd.read_csv(out.with_name("split.csv"))
    code = {s: i for i, s in enumerate(D.SPLITS)}
    for cid, sp in zip(split["class_id"], split["split"]):
        assert set(z["split"][z["class_id"] == cid]) <= {code[sp]}
    assert rep["flagged_other_label"]["brady"] >= 3
    flagged = pd.read_csv(out.with_name("flagged_other_label.csv"))
    assert ((flagged["class_id"] == 2) & (flagged["person"] == "brady")).sum() >= 3
    assert (out.with_name("build.json")).exists()


# --------------------------------------------------------------------------- camera off


def camera_off_tile(w=84, h=68, seed=0, label="Abcde"):
    """Camera off: a round profile picture on a black tile, the name label below."""
    rng = np.random.default_rng(seed)
    t = np.clip(rng.normal(8, 3, (h, w, 3)), 0, 255).astype(np.uint8)
    pic = np.zeros_like(t)
    cv2.circle(pic, (w // 2, int(0.4 * h)), int(0.27 * h), (90, 140, 200), -1)
    cv2.ellipse(pic, (w // 2, int(0.34 * h)), (6, 4), 0, 0, 360, (40, 40, 60), -1)
    t = np.where(pic > 0, pic, t).astype(np.uint8)
    size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)[0]
    cv2.putText(t, label, ((w - size[0]) // 2, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                (255, 255, 255), 1, cv2.LINE_AA)
    return t


def face_filled_tile(w=84, h=68, seed=0, label="Abcde"):
    """A camera tile filled by a face-like picture: textured room, a large face with hair."""
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.integers(60, 200, (h, w, 3)).astype(np.uint8), (0, 0), 3)
    cv2.rectangle(t, (5, 8), (30, 30), (30, 60, 90), -1)                 # a picture on the wall
    cv2.ellipse(t, (w // 2, int(0.48 * h)), (20, 26), 0, 0, 360, (90, 140, 200), -1)
    cv2.ellipse(t, (w // 2, int(0.25 * h)), (22, 10), 0, 180, 360, (30, 40, 60), -1)   # hair
    cv2.rectangle(t, (w // 2 - 30, int(0.78 * h)), (w // 2 + 30, h), (50, 50, 140), -1)  # shirt
    size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)[0]
    cv2.putText(t, label, ((w - size[0]) // 2, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                (255, 255, 255), 1, cv2.LINE_AA)
    return t


def _write_tiles(root, specs):
    """specs: (class_id, person, i, kind) -> JPEG tiles and one index parquet per class."""
    rows = []
    for cid, person, i, kind in specs:
        t = {"off": camera_off_tile, "face": face_filled_tile, "plain": make_tile}[kind](seed=cid * 100 + i)
        r = index_row(cid, person, i)
        f = root / r["file"]
        f.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(f), t)
        rows.append(r)
    df = pd.DataFrame(rows)
    (root / "index").mkdir(parents=True, exist_ok=True)
    for cid, g in df.groupby("class_id"):
        g.to_parquet(root / "index" / f"{cid}.parquet", index=False)


def test_camera_off_rules(tmp_path):
    specs = ([(1, "brady", i, "off") for i in range(6)] + [(1, "brady", 10 + i, "face") for i in range(10)]
             + [(2, "brady", i, "off") for i in range(8)] + [(2, "brady", 10 + i, "face") for i in range(2)])
    _write_tiles(tmp_path, specs)
    df = D.load_index(tmp_path)
    _, blk, area = D.read_tiles(df, tmp_path)
    f = D.camera_off_flags(df, blk, area, tmp_path)
    off = df["file"].str.contains("strip_00000000[0-7]") & (df["t_s"] < 20)
    kind = np.array([s[3] for s in sorted(specs, key=lambda s: (s[0], s[2]))])
    order = df.sort_values(["class_id", "t_s"]).index
    k = pd.Series(kind, index=order).reindex(df.index)
    assert f.loc[k == "off", "camera_off"].all(), "a round picture on a black tile is rejected"
    assert not f.loc[k == "face", "camera_off"].any() and not f.loc[k == "face", "reaction"].any(), \
        "a tile filled by a face-like picture is kept"
    c1, c2 = df["class_id"] == 1, df["class_id"] == 2
    assert not f.loc[c1, "class_dropped"].any()                 # 6 of 16 flagged: class stays
    assert f.loc[c2, "class_dropped"].all()                     # 8 of 10: the whole class goes,
    assert f.loc[c2 & (k == "face"), "class_dropped"].all()     # its face tiles too
    assert off.any()


def test_camera_off_record_is_applied(tmp_path):
    specs = [(1, "brady", i, "face") for i in range(6)] + [(3, "brady", i, "face") for i in range(4)]
    _write_tiles(tmp_path, specs)
    df = D.load_index(tmp_path)
    one = df.loc[df["class_id"] == 1, "file"].iloc[0]
    pd.DataFrame({"class_id": [1, 3], "t_s": [0.0, 0.0], "person": ["brady", "brady"],
                  "file": [one, "brady/3/gone.jpg"], "black": [0.95, 0.95], "ncc": [1.0, 1.0],
                  "flagged": [True, True], "whole_class": [False, True],
                  "why": ["camera off", "camera off"]}).to_csv(tmp_path / "camera_off.csv", index=False)
    _, blk, area = D.read_tiles(df, tmp_path)
    f = D.camera_off_flags(df, blk, area, tmp_path)
    assert f.loc[df["file"] == one, "camera_off"].all() and f["camera_off"].sum() == 1
    assert f.loc[df["class_id"] == 3, "class_dropped"].all()   # a class dropped whole stays dropped
    lf = D.listed_flags(df, tmp_path)
    assert lf["camera_off"].sum() == 1 and lf.loc[df["class_id"] == 3, "class_dropped"].all()


def test_build_excludes_camera_off_and_records_counts(tmp_path):
    specs = []
    for cid in range(1, 7):
        for p in ("brady", "watson"):
            specs += [(cid, p, i, "face") for i in range(12)]
    specs += [(1, "brady", 20 + i, "off") for i in range(6)]           # camera off in class 1
    _write_tiles(tmp_path, specs)
    out = tmp_path / "ae_data" / "faces.npz"
    rep = D.build(tmp_path, out, D.CropRule(size=32), cap_per_person=1000, seed=0)
    z = np.load(out)
    cached = set(zip(z["class_id"].tolist(), z["person"].tolist(), np.round(z["t_s"], 3).tolist()))
    assert not any((1, 0, round(2.0 * (20 + i), 3)) in cached for i in range(6))
    meta = json.loads(str(z["meta"]))
    assert meta["camera_off"]["brady"]["camera_off"] == 6
    assert meta["filters"]["brady"]["camera_off"] == 6
    # a rebuild keeps the split of the first build (pinned)
    first = pd.read_csv(out.with_name("split.csv"))
    out2 = tmp_path / "ae_data" / "again.npz"
    D.build(tmp_path, out2, D.CropRule(size=32), cap_per_person=1000, seed=7,
            split_csv=out.with_name("split.csv"))
    second = pd.read_csv(out2.with_name("split.csv"))
    assert first.set_index("class_id")["split"].equals(second.set_index("class_id")["split"])
