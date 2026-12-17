"""Every main-stage frame of the two debaters: a training set for a higher-resolution face
autoencoder, the audio of their speaking runs for the audio-to-mouth model, and real listening
video as the lip-sync source.

    ../.venv/bin/python -m talk.stagedense plan                    # stage time per class, no video read
    ../.venv/bin/python -m talk.stagedense extract --class 104899  # one recording at a time (heavy)
    ../.venv/bin/python -m talk.stagedense summary

Where to look: the main-stage stills (faces/extract_crops.py --stage-only, private/faces_stage)
were taken about every 10 s (key frames) and each passed the identity checks. Consecutive stills
of the same person less than 12 s apart form a stretch; the window read is the stretch +- 6 s.

Every frame of a window (24 fps) is checked, in memory, before anything is written:
  1. the person's own tile is in the strip with their name label (LabelTemplates.owner);
  2. YuNet finds a stage face of at least 48 px and score 0.7 under the strip, and no other face
     overlaps its crop;
  3. that stage face is the same video as the person's labelled strip tile (strip_match: best
     tile = theirs, margin >= 0.05, NCC >= 0.6), as for the stills: on a run's first frame and
     then 4 times a second; on the frames between, the stage face box must overlap the previous
     frame's (IoU >= 0.5), so a switch of the stage to someone else ends the run at once;
  4. SFace: cosine >= 0.5 to the person's reference (the mean embedding of their kept stills of
     this class);
  5. the crop's corners are not black (faces/camera_off.corner_black < 0.9: no profile picture),
     and no coloured overlay (a reaction or highlight drawn over the tile: under 8% of strongly
     saturated pixels; real frames have at most 3%);
  6. no scene cut (mean change of the 64 px grey crop < 30 levels).
A run ends at the first frame that fails; runs under 1 s are dropped. The crop is the stills'
rule (face box + 30% of its size on every side, square), saved at 160 x 160, JPEG quality 92.
Per class and person at most 6,000 frames (whole runs, evenly thinned).

Per frame: speaking (own voice event at that time), speech share of the run, sharpness, a hand
over the mouth (lower face unlike the person's usual one: talk/lipsync.lower_face_atypicality
above the 90th percentile of their stills), others_speaking (another speaker's voice event or
word within 0.5 s), face width and score. Per run: frames, seconds, speaking share, others'
share, blinks (short dips of the eye regions' darkness, YuNet's eye landmarks), and audio.wav
(16 kHz mono) when the person speaks in the run, with every span in which anyone else speaks
(+-0.5 s) muted, so no other voice is kept (the burst rule, applied inside long runs).

Output (private, the dataset contract): faces_stage_dense/<person>/<class>/<run start ms>/
f_%05d.jpg and audio.wav; faces_stage_dense/index/<class>.parquet (one row per frame) and
faces_stage_dense/clips/<class>.parquet (one row per run). Signed links are never printed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C

OUT = C.PRIV / "faces_stage_dense"
SIDE = 160
MIN_RUN_S = 1.0
CAP = 6000
STRETCH_GAP_S = 12.0
PAD_S = 6.0
SFACE_MIN = 0.5
CUT_MAX = 30.0
MATCH_EVERY = 6           # the stage-to-strip template match at 4 Hz (and on a run's first frame);
IOU_MIN = 0.5             # in between, the stage face must stay where it was (box overlap)
RUN_MAX_S = 60.0
OVERLAY_MAX = 0.08        # share of strongly saturated pixels: a reaction / highlight overlay (normal <= 0.03)          # long runs are cut into pieces of at most a minute (memory)
MIN_FREE_GB = 5.0          # stop below this (the coordinator's line, 15 Dec); start needs START_FREE_GB
START_FREE_GB = 6.0


def stills(person: str | None = None) -> pd.DataFrame:
    from . import bursts as B
    d = B.read_parquets(C.STAGE / "index")
    d = d[d["face_h"].notna()]
    if person:
        d = d[d["person"] == person]
    return d.sort_values(["person", "class_id", "t_s"]).reset_index(drop=True)


def windows(person: str, cid: int, d: pd.DataFrame | None = None) -> list[tuple[float, float, int]]:
    """(t0, t1, stills) windows of one person in one class."""
    d = stills(person) if d is None else d
    t = np.sort(d.loc[(d["person"] == person) & (d["class_id"] == cid), "t_s"].to_numpy(float))
    out = []
    if not len(t):
        return out
    a, n = t[0], 1
    for x, y in zip(t[:-1], t[1:]):
        if y - x <= STRETCH_GAP_S:
            n += 1
            continue
        out.append((max(0.0, a - PAD_S), x + PAD_S, n))
        a, n = y, 1
    out.append((max(0.0, a - PAD_S), t[-1] + PAD_S, n))
    return out


def plan() -> pd.DataFrame:
    d = stills()
    rows = []
    for (p, cid), g in d.groupby(["person", "class_id"]):
        w = windows(p, int(cid), d)
        rows.append({"person": p, "class_id": int(cid), "stills": len(g), "windows": len(w),
                     "window_s": round(sum(b - a for a, b, _ in w), 1),
                     "stretch_s": round(sum(max(0.0, b - a - 2 * PAD_S) for a, b, _ in w), 1)})
    return pd.DataFrame(rows)


def free_gb(path: Path = C.PRIV) -> float:
    import shutil
    return shutil.disk_usage(path).free / 1e9


# --------------------------------------------------------------------------- extraction


class Checker:
    """The per-frame checks of one person in one class (see the module docstring)."""

    def __init__(self, cid: int, person: str):
        import cv2

        from faces import extract_crops as X
        self.X, self.cv2 = X, cv2
        self.cid, self.person, self.cfg = cid, person, X.CFG
        ht = pd.read_parquet(X.hand_tiles_path(cid), columns=X.TILE_COLS)
        self.tiles = X.TileIndex(ht[ht["tile_idx"] >= 0])
        self.labels = X.LabelTemplates.from_crops(cid, X.OUT_DIR, X.CFG)
        if person not in self.labels.people():
            raise SystemExit(f"{cid}: no name-label template for {person}")
        self.m = X.Models(need_sface=True)
        self.ref = self._reference()
        from .lipsync import lower_face_atypicality
        self._atyp = lower_face_atypicality
        self.atyp_ref, self.atyp_thr = self._atypical_reference()

    def _reference(self) -> np.ndarray:
        """Mean SFace embedding of the person's kept stills of this class."""
        cv2 = self.cv2
        d = stills(self.person)
        d = d[d["class_id"] == self.cid]
        embs = []
        for r in d.itertuples():
            img = cv2.imread(str(C.STAGE / r.file), cv2.IMREAD_COLOR)
            if img is None:
                continue
            f = self.m.detect(img, 1.0, 0.6)
            if len(f):
                embs.append(self.m.embed(img, f[int(np.argmax(f[:, 14]))]))
        if len(embs) < 2:
            raise SystemExit(f"{self.cid}: too few reference stills for {self.person}")
        e = np.mean(embs, 0)
        return e / np.linalg.norm(e)

    def _atypical_reference(self):
        from .lipsync import crop48
        cv2 = self.cv2
        d = stills(self.person)
        crops = []
        for r in d.itertuples():
            img = cv2.imread(str(C.STAGE / r.file), cv2.IMREAD_COLOR)
            if img is not None:
                crops.append(crop48(img[..., ::-1], (r.face_x, r.face_y, r.face_w, r.face_h)))
        crops = np.stack(crops)
        from faces.ae.dataset import RULE
        x0, y0, x1, y1 = RULE.face_box()
        sl = (slice(int((y0 + 0.55 * (y1 - y0)) * 48), int(y1 * 48)), slice(int(x0 * 48), int(x1 * 48)))
        low = crops[:, sl[0], sl[1]].astype(np.float32)
        low = (low - low.mean((1, 2, 3), keepdims=True)) / (low.std((1, 2, 3), keepdims=True) + 1e-6)
        ref = np.median(low, 0)
        a = ((low - ref) ** 2).mean((1, 2, 3))
        return ref, float(np.quantile(a, 0.9))

    def check(self, t: float, frame: np.ndarray, prev_grey: np.ndarray | None, prev_box=None,
              need_match: bool = True) -> tuple[bool, dict]:
        """(passes, record). The record holds the crop (BGR, SIDE x SIDE) when it passes."""
        X, cv2, cfg = self.X, self.cv2, self.cfg
        g = self.tiles.at(t)
        if g is None:
            return False, {"why": "no strip"}
        k, _s = self.labels.owner(frame, g, self.person)
        if k < 0:
            return False, {"why": "label"}
        H, W = frame.shape[:2]
        y_from = int(np.max(g["y1"])) + 4
        faces = self.m.detect(frame[y_from:], cfg.stage_det_scale, cfg.stage_det_score)
        if not len(faces):
            return False, {"why": "no stage face"}
        faces[:, 1] += y_from
        faces[:, 5:14:2] += y_from
        large = np.flatnonzero(faces[:, 2] >= cfg.stage_min_px)
        if not len(large):
            return False, {"why": "small"}
        sy0, sy1 = int(np.min(g["y0"])), int(np.max(g["y1"]))
        band = None

        def matches(j: int) -> bool:
            """The stage face j is the same video as the person's labelled strip tile k."""
            nonlocal band
            if band is None:
                band = cv2.GaussianBlur(frame[sy0:sy1], (0, 0), 0.7)
            fx_, fy_, fw_, fh_ = (float(v) for v in faces[j, :4])
            cx, cy = fx_ + fw_ / 2, fy_ + fh_ / 2 + 0.15 * fh_
            ex0, ex1 = int(max(0, cx - 1.1 * fw_)), int(min(W, cx + 1.1 * fw_))
            ey0, ey1 = int(max(y_from, cy - 1.2 * fh_)), int(min(H, cy + 1.2 * fh_))
            tmpl = cv2.GaussianBlur(frame[ey0:ey1, ex0:ex1], (0, 0), 0.7)
            sc = X.strip_match(tmpl, fw_, band, np.c_[g["x0"], g["x1"]], cfg.match_strip_face_px)
            o = np.argsort(-sc)
            second = float(sc[o[1]]) if len(o) > 1 else -1.0
            return int(o[0]) == k and sc[k] >= cfg.match_min_ncc and sc[k] - second >= cfg.match_pre_margin

        if prev_box is not None:          # follow the face of the previous frame
            ious = [iou(tuple(float(v) for v in faces[j, :4]), prev_box) for j in large]
            i = int(large[int(np.argmax(ious))])
            if max(ious) < IOU_MIN:
                return False, {"why": "face moved"}
            if need_match and not matches(i):
                return False, {"why": "strip match"}
        else:                             # a run starts: the stage face that is the person's tile
            hits = [int(j) for j in large if matches(int(j))]
            if len(hits) != 1:
                return False, {"why": "strip match"}
            i = hits[0]
        f = faces[i]
        x, y, w, h = (float(v) for v in f[:4])
        box = X.crop_box(f, cfg.stage_margin, (0, y_from, W, H))
        if any(X.boxes_overlap(box, faces[j]) for j in range(len(faces)) if j != i):
            return False, {"why": "another face"}
        e = self.m.embed(frame, f)
        sim = float(e @ self.ref)
        if sim < SFACE_MIN:
            return False, {"why": "identity", "sface": sim}
        x0, y0, x1, y1 = box
        crop = frame[y0:y1, x0:x1]
        side = max(crop.shape[:2])
        if crop.shape[0] != crop.shape[1]:                 # clipped at an edge: pad to a square
            crop = cv2.copyMakeBorder(crop, 0, side - crop.shape[0], 0, side - crop.shape[1], cv2.BORDER_REPLICATE)
        from faces.camera_off import corner_black
        if corner_black(crop) >= 0.9:
            return False, {"why": "camera off"}
        small = cv2.resize(crop, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        if float(((hsv[..., 1] > 150) & (hsv[..., 2] > 120)).mean()) > OVERLAY_MAX or overlay_dot(hsv):
            return False, {"why": "overlay"}            # a reaction, highlight or dot drawn over the tile
        grey = cv2.resize(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (64, 64)).astype(np.float32)
        if prev_grey is not None and float(np.abs(grey - prev_grey).mean()) > CUT_MAX:
            return False, {"why": "cut", "grey": grey}
        # extras: sharpness, hand over the mouth, eyes (for blinks)
        from .lipsync import crop48
        fx, fy = (x - x0) * SIDE / side, (y - y0) * SIDE / side
        fw, fh = w * SIDE / side, h * SIDE / side
        c48 = crop48(small[..., ::-1], (fx, fy, fw, fh))
        atyp = float(self._atyp(c48[None], self.atyp_ref)[0])
        eyes = []
        for ex, ey in ((f[4], f[5]), (f[6], f[7])):
            r = max(2, int(0.18 * w))
            a, b = int(ex) - r, int(ey) - r // 2
            patch = cv2.cvtColor(frame[max(0, b):b + r, max(0, a):a + 2 * r], cv2.COLOR_BGR2GRAY)
            eyes.append(float((patch < np.percentile(patch, 30) if patch.size else np.zeros(1)).mean()
                              if patch.size else np.nan))
        return True, {"crop": small, "grey": grey, "box": (x, y, w, h), "face_w": w, "face_score": float(f[14]), "sface": sim,
                      "sharp_face": X.lapvar(frame[max(0, int(y)):int(y + h), max(0, int(x)):int(x + w)]),
                      "hand_over_mouth": bool(atyp > self.atyp_thr), "atypical": atyp,
                      "eye_dark": float(np.nanmean([abs(e - np.nanmedian(eyes)) for e in eyes]) if eyes else np.nan),
                      "eye_raw": eyes}


def overlay_dot(hsv: np.ndarray, min_px: int = 60, max_px: int = 3000) -> bool:
    """A small round dot drawn over the stage video (orange and blue ones seen on 15 Dec): a
    compact, round patch of strongly saturated colour (saturation and value >= 170, any hue),
    60-3000 px at 160 px and at least 60% of its enclosing circle; none in clean frames."""
    import cv2
    m = ((hsv[..., 1] >= 170) & (hsv[..., 2] >= 170)).astype(np.uint8)
    if m.sum() < min_px:
        return False
    sc = (hsv.shape[0] / 160) ** 2
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    for k in range(1, n):
        a = st[k, 4]
        if min_px * sc <= a <= max_px * sc:
            ys, xs = np.nonzero(lab == k)
            (_cx, _cy), r = cv2.minEnclosingCircle(np.c_[xs, ys].astype(np.float32))
            if a / max(np.pi * r * r, 1.0) >= 0.6:
                return True
    return False


def flag_overlays() -> dict:
    """Mark frames already extracted that carry the dot (`overlay` column in the index); the
    files are kept for the record, and training should drop flagged frames."""
    import cv2
    from . import bursts as B
    out = {}
    for ip in sorted((OUT / "index").glob("*.parquet")):
        ix = pd.read_parquet(ip)
        flags = []
        for f in ix["file"]:
            img = cv2.imread(str(OUT / f))
            flags.append(bool(img is not None and overlay_dot(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))))
        ix["overlay"] = flags
        ix.to_parquet(ip, index=False)
        out[ip.stem] = int(np.sum(flags))
    return out


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / max(aw * ah + bw * bh - inter, 1e-9)


def count_blinks(eye_series: list[list[float]], fps: float = C.FPS) -> int:
    """Short changes of the eye regions (both eyes together): frames where the change from the
    run's median exceeds 4 robust spreads, grouped into events of at most 0.4 s."""
    v = np.array([np.nanmean(e) if len(e) else np.nan for e in eye_series], float)
    if np.isnan(v).all() or len(v) < 8:
        return 0
    med = np.nanmedian(v)
    mad = np.nanmedian(np.abs(v - med)) + 1e-6
    hit = np.abs(v - med) > 4 * 1.4826 * mad
    events, k = 0, 0
    while k < len(hit):
        if hit[k]:
            j = k
            while j < len(hit) and hit[j]:
                j += 1
            if (j - k) <= int(0.4 * fps):
                events += 1
            k = j
        else:
            k += 1
    return events


def write_audio(dd: Path, rel: Path, ts: np.ndarray, oth_sp, url_get, media, why: dict) -> str | None:
    """audio.wav (16 kHz mono) of a run in which the person speaks, with every span in which
    anyone else speaks (voice events and their words, +-0.5 s) muted, so no other voice is kept."""
    from faces import extract_crops as X
    try:
        a0, x = X.read_audio(url_get(False), float(ts[0]), float(ts[-1] + 1 / C.FPS), media)
    except Exception:  # noqa: BLE001 - a failed read leaves the run without audio
        why["audio_error"] = why.get("audio_error", 0) + 1
        return None
    from voices import audio as VA
    y = VA.resample(x.astype(np.float32) / 32768.0, X.AUDIO_SR, 16000)
    t = a0 + np.arange(len(y)) / 16000
    mute = X.inside(t, [(a - 0.5, b + 0.5) for a, b in oth_sp])
    if mute.any():
        k = np.ones(321, np.float32) / 321                  # 20 ms ramps at the edges of each muted span
        gain = np.clip(np.convolve((~mute).astype(np.float32), k, "same"), 0, 1)
        y = y * gain * (~mute)                             # exactly silent inside, faded at the edges
    VA.write_wav(dd / "audio.wav", y, 16000)
    return str(rel / "audio.wav")


def keep_paced(runs: list[dict], cap: int) -> list[dict]:
    """Whole runs, in time order, kept while the kept frames lag the target share of the frames
    seen so far: about `cap` frames in all, spread evenly over the class."""
    total = sum(c["n_frames"] for c in runs)
    if total <= cap:
        return runs
    f, seen, kept, out = cap / total, 0, 0, []
    for c in sorted(runs, key=lambda c: c["clip_start_s"]):
        seen += c["n_frames"]
        if kept + c["n_frames"] / 2 <= f * seen:
            out.append(c)
            kept += c["n_frames"]
    return out


def write_run(cid: int, person: str, r: list[dict], own_sp, oth_sp, url_get, media, rows: list, why: dict) -> dict:
    """Frames, audio (when the person speaks alone) and index rows of one run; returns its clip row."""
    import cv2

    from faces import extract_crops as X
    ts = np.array([x["t"] for x in r])
    rel = Path(person) / str(cid) / f"{int(round(ts[0] * 1000)):09d}"
    dd = OUT / rel
    dd.mkdir(parents=True, exist_ok=True)
    spk = X.inside(ts, [(a - 0.3, b + 0.3) for a, b in own_sp])
    others = X.inside(ts, [(a - 0.5, b + 0.5) for a, b in oth_sp])
    share = float(spk.mean())
    audio_rel = write_audio(dd, rel, ts, oth_sp, url_get, media, why) if share > 0 else None
    for kk, x in enumerate(r):
        name = f"f_{kk:05d}.jpg"
        cv2.imwrite(str(dd / name), x["crop"], [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append({"class_id": cid, "person": person, "clip_start_s": round(float(ts[0]), 4),
                     "frame_t_s": round(x["t"], 4), "k": kk, "file": str(rel / name),
                     "face_w": round(x["face_w"], 2), "face_score": round(x["face_score"], 4),
                     "speaking": bool(spk[kk]), "others_speaking": bool(others[kk]), "speech_share": round(share, 3),
                     "sharp_face": round(float(x["sharp_face"]), 2), "hand_over_mouth": x["hand_over_mouth"],
                     "camera_off": False, "sface": round(x["sface"], 4)})
    return {"class_id": cid, "person": person, "clip_start_s": round(float(ts[0]), 4), "dir": str(rel),
            "n_frames": len(r), "seconds": round(len(r) / C.FPS, 2), "speaking_share": round(share, 3),
            "others_share": round(float(others.mean()), 3), "audio_file": audio_rel,
            "hand_over_mouth_share": round(float(np.mean([x["hand_over_mouth"] for x in r])), 3),
            "blinks": count_blinks([x["eye_raw"] for x in r]),
            "face_w_median": round(float(np.median([x["face_w"] for x in r])), 1)}


def extract_class(cid: int, people=C.PEOPLE, max_minutes: float = 0.0) -> dict:
    """Read the stage windows of one class (one ffmpeg seek per window) and write the runs."""
    import cv2

    from faces import extract_crops as X
    if free_gb() < MIN_FREE_GB:
        raise SystemExit(f"stop at class {cid}: {free_gb():.1f} GB free on this disk (the limit is {MIN_FREE_GB:g} GB)")
    d = stills()
    url_get, media = X.class_source(cid)
    reader = X.make_dense_reader(url_get, media)
    H = int(media["height"])
    own_events, other_events, own_word_mask = X._voice_rules()
    voice = pd.read_parquet(X.TABLES_DIR / "voice.parquet", filters=[("class_id", "==", cid)])
    wp = X.TABLES_DIR / "words.parquet"
    words = pd.read_parquet(wp, columns=["class_id", "start_s", "end_s", "role", "role_event_start_s"],
                            filters=[("class_id", "==", cid)]) if wp.exists() else None
    rows, clips, report = [], [], {"class_id": cid}
    t_start = time.time()
    for person in people:
        ws = windows(person, cid, d)
        if not ws:
            continue
        chk = Checker(cid, person)
        own = own_events(voice, person)
        own_sp = X.merge_spans(zip(own["start_s"], own["end_s"], strict=True)) if len(own) else []
        oth = other_events(voice, person)
        oth_sp = X.merge_spans(zip(oth["start_s"], oth["end_s"], strict=True)) if len(oth) else []
        if words is not None and len(words):
            ow = words[~own_word_mask(words, person)]
            oth_sp = X.merge_spans(list(oth_sp) + list(zip(ow["start_s"], ow["end_s"], strict=True)))
        why: dict = {}
        written: list[dict] = []

        def finish(run: list[dict]) -> None:
            if len(run) < MIN_RUN_S * C.FPS:
                return
            written.append(write_run(cid, person, run, own_sp, oth_sp, url_get, media, rows, why))

        for (t0, t1, _n) in ws:
            if free_gb() < MIN_FREE_GB:
                why["stopped_low_disk"] = 1
                break
            cur, prev, prev_box = [], None, None
            for t, frame in reader(t0, t1, (0, H)):
                need = not cur or len(cur) % MATCH_EVERY == 0
                ok, rec = chk.check(float(t), frame, prev, prev_box, need)
                if ok:
                    rec["t"] = float(t)
                    cur.append(rec)
                    prev, prev_box = rec["grey"], rec["box"]
                    if len(cur) >= RUN_MAX_S * C.FPS:
                        finish(cur)
                        cur = []
                else:
                    why[rec["why"]] = why.get(rec["why"], 0) + 1
                    finish(cur)
                    cur, prev, prev_box = [], None, None
            finish(cur)
            if max_minutes and (time.time() - t_start) / 60 > max_minutes:
                why["stopped_at_time_limit"] = 1
                break
        # the cap: whole runs, evenly thinned (the dropped runs' files are deleted)
        keep = keep_paced(written, CAP)
        if len(keep) < len(written):
            import shutil
            dropped = {c["dir"] for c in written} - {c["dir"] for c in keep}
            for dd_ in dropped:
                shutil.rmtree(OUT / dd_, ignore_errors=True)
            rows[:] = [r for r in rows if str(Path(r["file"]).parent) not in dropped]
            written = keep
        clips.extend(written)
        report[person] = {"runs": len(written), "frames": int(sum(c["n_frames"] for c in written)),
                          "seconds": round(sum(c["n_frames"] for c in written) / C.FPS, 1),
                          "blinks": int(sum(c["blinks"] for c in written)),
                          "with_audio": int(sum(c["audio_file"] is not None for c in written)),
                          "failed_frames": why}
    (OUT / "index").mkdir(parents=True, exist_ok=True)
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(OUT / "index" / f"{cid}.parquet", index=False)
    pd.DataFrame(clips).to_parquet(OUT / "clips" / f"{cid}.parquet", index=False)
    report["minutes"] = round((time.time() - t_start) / 60, 2)
    report["free_gb"] = round(free_gb(), 1)
    return report


def fix_class(cid: int) -> dict:
    """For a class extracted before 15 Dec 00:00: apply the frame cap (whole runs, paced) and
    write the audio of speaking runs with other speakers muted; add `others_speaking`."""
    import shutil

    from faces import extract_crops as X
    ip, cp = OUT / "index" / f"{cid}.parquet", OUT / "clips" / f"{cid}.parquet"
    ix, cl = pd.read_parquet(ip), pd.read_parquet(cp)
    rep = {"class_id": cid}
    keep_dirs = []
    for person, g in cl.groupby("person"):
        k = keep_paced(g.to_dict("records"), CAP)
        keep_dirs += [c["dir"] for c in k]
        for d in set(g["dir"]) - {c["dir"] for c in k}:
            shutil.rmtree(OUT / d, ignore_errors=True)
    cl = cl[cl["dir"].isin(keep_dirs)].copy()
    ix = ix[ix["file"].map(lambda f: str(Path(f).parent)).isin(keep_dirs)].copy()
    own_events, other_events, own_word_mask = X._voice_rules()
    voice = pd.read_parquet(X.TABLES_DIR / "voice.parquet", filters=[("class_id", "==", cid)])
    wp = X.TABLES_DIR / "words.parquet"
    words = pd.read_parquet(wp, columns=["class_id", "start_s", "end_s", "role", "role_event_start_s"],
                            filters=[("class_id", "==", cid)]) if wp.exists() else None
    url_get, media = X.class_source(cid)
    why: dict = {}
    ix["others_speaking"] = False
    cl["others_share"] = 0.0
    for person, g in cl.groupby("person"):
        oth = other_events(voice, person)
        oth_sp = X.merge_spans(zip(oth["start_s"], oth["end_s"], strict=True)) if len(oth) else []
        if words is not None and len(words):
            ow = words[~own_word_mask(words, person)]
            oth_sp = X.merge_spans(list(oth_sp) + list(zip(ow["start_s"], ow["end_s"], strict=True)))
        for i, c in g.iterrows():
            m = ix["file"].map(lambda f: str(Path(f).parent)) == c["dir"]
            ts = ix.loc[m, "frame_t_s"].to_numpy(float)
            others = X.inside(ts, [(a - 0.5, b + 0.5) for a, b in oth_sp])
            ix.loc[m, "others_speaking"] = others
            cl.at[i, "others_share"] = round(float(others.mean()), 3)
            if c["speaking_share"] > 0 and not (OUT / c["dir"] / "audio.wav").exists():
                cl.at[i, "audio_file"] = write_audio(OUT / c["dir"], Path(c["dir"]), ts, oth_sp, url_get, media, why)
    ix.to_parquet(ip, index=False)
    cl.to_parquet(cp, index=False)
    for person, g in cl.groupby("person"):
        rep[person] = {"runs": len(g), "frames": int(g["n_frames"].sum()), "seconds": round(float(g["seconds"].sum()), 1),
                       "with_audio": int(g["audio_file"].notna().sum()), "blinks": int(g["blinks"].sum())}
    rep["audio_errors"] = why.get("audio_error", 0)
    return rep


def summary() -> pd.DataFrame:
    from . import bursts as B
    c = B.read_parquets(OUT / "clips")
    if not len(c):
        return c
    return c.groupby(["person", "class_id"]).agg(runs=("dir", "size"), frames=("n_frames", "sum"),
                                                 seconds=("seconds", "sum"), blinks=("blinks", "sum"),
                                                 speaking=("speaking_share", "mean"),
                                                 with_audio=("audio_file", lambda s: int(s.notna().sum())))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    e = sub.add_parser("extract")
    e.add_argument("--class", dest="cid", type=int, required=True)
    e.add_argument("--people", default=",".join(C.PEOPLE))
    e.add_argument("--max-minutes", type=float, default=0.0)
    sub.add_parser("summary")
    sub.add_parser("flag-overlays")
    f = sub.add_parser("fix")
    f.add_argument("--class", dest="cid", type=int, required=True)
    a = ap.parse_args(argv)
    C.threads(2)
    if a.cmd == "plan":
        p = plan()
        print(p.to_string(index=False))
        print(p.groupby("person")[["stills", "windows", "window_s", "stretch_s"]].sum().to_string())
    elif a.cmd == "extract":
        print(json.dumps(extract_class(a.cid, tuple(a.people.split(",")), a.max_minutes), indent=1, default=str))
    elif a.cmd == "flag-overlays":
        print(json.dumps(flag_overlays(), indent=1))
    elif a.cmd == "fix":
        print(json.dumps(fix_class(a.cid), indent=1, default=str))
    else:
        print(summary().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
