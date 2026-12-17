"""Rung 2: a pretrained lip-sync model supplies the mouth motion, our autoencoder supplies the
identity and the look.

    ../.venv/bin/python -m talk.lipsync prep                    # face sources for the pod (Mac, 20 s)
    bash talk/pod/push.sh HOST PORT; ... run.sh on the pod ...; bash talk/pod/pull.sh HOST PORT
    ../.venv/bin/python -m talk.lipsync project --ae pca_k128,conv_k128,pca_k32   # Mac
    ../.venv/bin/python -m talk.lipsync score                   # numbers for the write-up

1. `prep` (Mac): per person, the best face sources we have, written for the pod under
   private/talk/lipsync/in/<person>/<variant>/ with meta.json (kind, frames, per-frame face box):
     stage_*  a main-stage still (faces 105-141 px wide, the sharpest view in the recordings),
              moved by the head motion of one of the person's real silent bursts (translation and
              scale of the face box, 1.2 s, played back and forth by the lip-sync model), so the
              head is not frozen. Candidates are ranked (face score, frontal, mouth closed, sharp)
              and a contact sheet is written so a hand over the face can be ruled out by eye.
     stack_*  a stacked 96 x 96 still (faces/ae/stack.py), padded for the detector's margin.
     burst_*  a real strip burst (every frame of 1.2 s): real blinks and motion, but the face is
              only about 23 px wide; the name label and ring are cut off.
2. The pod (talk/pod/run.sh) upscales each source (labelled pretrained step: GFPGAN v1.4 face
   restoration with Real-ESRGAN x2 background, or plain Lanczos for comparison), runs the
   pretrained lip-sync model (LatentSync 1.6; MuseTalk 1.5 as a second) for every debate line of
   that person, and writes AIGEN_<model>_<variant>_line_<iii>_<person>_raw.mp4 with the
   original WAV muxed back in.
3. `project` (Mac): every output frame is cropped with the autoencoder's own crop rule around
   the face (YuNet, the same detector the training crops used, boxes smoothed over +-3 frames),
   encoded, optionally smoothed in latent space, and decoded with that person's decoder. Writes
   the projected 48 x 48 frames (.npz, a tile source for the assembler), a "blend" version (the
   projected face pasted back into the pretrained frame with a feathered ellipse, colours
   matched: looks like a stage tile), and a labelled side-by-side preview.
4. `score`: for each clip and projector, the same numbers as every rung:
     mouth r / gain   mouth cue of the pretrained crop vs after projection (does the motion survive)
     identity         P(person) from a logistic regression on PCA-128 codes of real burst frames
                      (training classes), and the distance to the nearest real frame of that
                      person in PCA space, relative to real frames' own nearest-neighbour distance
     sync             correlation of the mouth cue with the speech envelope at the best lag within
                      +-0.2 s, and the same with the audio shifted by 0.3 and 0.5 s (it must drop)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import bursts as B
from . import common as C

LS = C.OUT / "lipsync"
IN = LS / "in"
RAW = LS / "out"                       # pulled from the pod
PROJ = LS / "projected"
YUNET = C.PRIV / "models" / "face_detection_yunet_2023mar.onnx"


# --------------------------------------------------------------------------- detection, crops


class Yunet:
    """The detector the training crops were cut with (faces/extract_crops.py Models.detect)."""

    def __init__(self, path: Path = YUNET):
        import cv2
        if not Path(path).exists():
            raise SystemExit(f"missing {path}")
        self.det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), 0.5, 0.3, 500)

    def detect(self, img_rgb: np.ndarray, score: float = 0.5) -> np.ndarray | None:
        """(x, y, w, h, score) of the most confident face, or None."""
        import cv2
        bgr = np.ascontiguousarray(img_rgb[..., ::-1])
        scale = 1.0
        if max(bgr.shape[:2]) > 640:
            scale = 640 / max(bgr.shape[:2])
            bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        self.det.setInputSize((bgr.shape[1], bgr.shape[0]))
        self.det.setScoreThreshold(score)
        _, f = self.det.detect(bgr)
        if f is None or not len(f):
            return None
        j = int(np.argmax(f[:, 14]))
        x, y, w, h = (float(v) / scale for v in f[j, :4])
        return np.array([x, y, w, h, float(f[j, 14])])


def smooth_track(boxes: list[np.ndarray | None], half: int = 3) -> np.ndarray:
    """(n, 4) face boxes with gaps interpolated and centre/height smoothed over +-half frames."""
    df = pd.DataFrame([b[:4] if b is not None else [np.nan] * 4 for b in boxes],
                      columns=["face_x", "face_y", "face_w", "face_h"])
    df["k"] = np.arange(len(df))
    if df["face_h"].isna().all():
        raise ValueError("no face found in any frame")
    s = B.smooth_boxes(df, half=half)
    return s[["face_x", "face_y", "face_w", "face_h"]].to_numpy()


def crop48(frame: np.ndarray, box) -> np.ndarray:
    """The autoencoder crop (faces/ae/dataset.py rule) of an RGB frame with no label band."""
    from faces.ae import dataset as D
    x, y, w, h = (float(v) for v in box[:4])
    side = D.RULE.side * h
    cx, cy = x + w / 2, y + h / 2 - D.RULE.lift * h
    H, W = frame.shape[:2]
    rule = D.CropRule(ring_px=0)                         # a pretrained frame has no ring or label
    return D.crop_image(np.ascontiguousarray(frame[..., ::-1]), cx - side / 2, cy - side / 2, side, H, rule)


def crop_rect(box) -> tuple[float, float, float]:
    from faces.ae import dataset as D
    x, y, w, h = (float(v) for v in box[:4])
    side = D.RULE.side * h
    return x + w / 2 - side / 2, y + h / 2 - D.RULE.lift * h - side / 2, side


# --------------------------------------------------------------------------- prep


class CameraOffGuard:
    """faces/camera_off.py's record (private/faces/camera_off.csv): a source inside a flagged
    window (within 4 s of a camera-off or reaction tile, or in a class dropped whole) is never
    prepared. For main-stage stills only camera-off tiles count (a reaction does not cover the
    stage), as in the purge."""

    def __init__(self, path: Path = C.FACES / "camera_off.csv"):
        from faces import camera_off as CO
        self.CO = CO
        self.ok = Path(path).exists()
        if not self.ok:
            return
        f = pd.read_csv(path)
        f = f[f["flagged"].astype(bool)]
        self.whole = {(p, int(c)) for p, c, w in zip(f["person"], f["class_id"], f["whole_class"]) if bool(w)}
        self.times = {k: np.sort(g["t_s"].to_numpy(float)) for k, g in
                      ((tuple((p, int(c))), g) for (p, c), g in f.groupby(["person", "class_id"]))}
        off = f[f["black"] >= CO.BLACK_MIN]
        self.times_stage = {k: np.sort(g["t_s"].to_numpy(float)) for k, g in
                            ((tuple((p, int(c))), g) for (p, c), g in off.groupby(["person", "class_id"]))}

    def hit(self, person, cid, t, stage: bool = False) -> np.ndarray:
        n = len(np.atleast_1d(t))
        if not self.ok:
            return np.zeros(n, bool)
        return self.CO.hit(np.broadcast_to(np.asarray(person, object), n), np.broadcast_to(np.asarray(cid), n),
                           np.atleast_1d(t), self.whole, self.times_stage if stage else self.times)


def _stage_candidates(person: str, n: int, guard: CameraOffGuard | None = None) -> pd.DataFrame:
    d = B.read_parquets(C.STAGE / "index")
    d = d[(d["person"] == person) & d["face_h"].notna() & (d["face_score"] >= 0.85)].copy()
    if guard is not None and len(d):
        d = d[~guard.hit(person, d["class_id"].to_numpy(), d["t_s"].to_numpy(), stage=True)]
    d = d[[(C.STAGE / f).exists() for f in d["file"]]]
    if not len(d):
        return d
    from .replay import mouth_cue
    import cv2
    crops = []
    for r in d.itertuples():
        img = cv2.imread(str(C.STAGE / r.file), cv2.IMREAD_COLOR)
        crops.append(crop48(img[..., ::-1], (r.face_x, r.face_y, r.face_w, r.face_h)) if img is not None
                     else np.zeros((48, 48, 3), np.uint8))
    crops = np.stack(crops)
    d["mouth"] = mouth_cue(crops)
    d["atypical"] = lower_face_atypicality(crops)
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)  # noqa: E731
    d["rank_score"] = (1.5 * z(np.log(d["face_h"])) + z(np.log(d["sharp_face"].clip(lower=1))) - z(d["pose_dyaw"].abs())
                       - z(d["pose_droll"].abs()) - 0.5 * z(d["mouth"]) - 2.5 * z(d["atypical"])
                       + 0.5 * (~d["speaking"].fillna(False).astype(bool)) + z(d["face_score"]))
    return d.sort_values("rank_score", ascending=False).head(n)


def lower_face_atypicality(crops48: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    """A hand over the mouth or chin: how unlike the lower face is from the reference (default:
    the pixel-wise median of the crops given), after normalising brightness and contrast."""
    from faces.ae.dataset import RULE
    x0, y0, x1, y1 = RULE.face_box()
    sl = (slice(int((y0 + 0.55 * (y1 - y0)) * 48), int(y1 * 48)), slice(int(x0 * 48), int(x1 * 48)))
    low = crops48[:, sl[0], sl[1]].astype(np.float32)
    low = (low - low.mean((1, 2, 3), keepdims=True)) / (low.std((1, 2, 3), keepdims=True) + 1e-6)
    ref = np.median(low, 0) if ref is None else ref
    return ((low - ref) ** 2).mean((1, 2, 3))


MOTIONS = ("static", "gentle")


def motion_track(kind: str, fw_over_fh: float, seed: int = 0, fps: float = C.FPS) -> np.ndarray:
    """(n, 4): dx, dy (in face heights), scale, rotation (degrees) for each frame.
    static: no motion (2 s; the lip-sync model then moves only the mouth).
    gentle: slow drift, 8 s long, two sinusoids per axis at 1/8 and 1/4 Hz (nothing faster than
    0.5 Hz, no frame-to-frame jumps), excursion at most 1% of the face width, rotation at most
    0.5 degrees, scale +-0.2%; applied to the head only (the background stays put)."""
    if kind == "static":
        return np.tile([0.0, 0.0, 1.0, 0.0], (int(2 * fps), 1))
    if kind != "gentle":
        raise ValueError(f"motion {kind!r}: static or gentle")
    rng = np.random.default_rng(seed)
    n = int(8 * fps)
    t = np.arange(n) / fps

    def curve():
        ph, a = rng.uniform(0, 2 * np.pi, 2), rng.uniform(0.5, 1.0, 2)
        c = a[0] * np.sin(2 * np.pi * t / 8 + ph[0]) + a[1] * np.sin(2 * np.pi * t / 4 + ph[1])
        c = c - c[0]
        return c / max(np.abs(c).max(), 1e-9)
    cap = 0.01 * fw_over_fh                                  # 1% of the face width, in face heights
    return np.stack([curve() * cap, curve() * cap * 0.6, 1 + curve() * 0.002, curve() * 0.5], 1)


def _write_frames(d: Path, frames: list[np.ndarray]) -> None:
    import cv2
    (d / "frames").mkdir(parents=True, exist_ok=True)
    for k, fr in enumerate(frames):
        cv2.imwrite(str(d / "frames" / f"f_{k:03d}.png"), fr[..., ::-1])


def prep(people=C.PEOPLE, n_stage: int = 1, n_stack: int = 1, n_burst: int = 0, n_sheet: int = 8,
         out: Path = IN, picks: dict[str, list] | None = None, motions=("gentle",)) -> list[dict]:
    """picks: person -> 1-based positions on that person's contact sheet, or source names
    (`stage_<class>_<t ms>`); else the top n_stage. Each chosen still is written once per motion
    as `<name>_m-<motion>`. Strip bursts (n_burst) are off: LatentSync cannot find their faces."""
    import cv2
    from PIL import Image

    from .pod.lipsync_run import motion_frames
    guard = CameraOffGuard()
    written = []
    for person in people:
        cand = _stage_candidates(person, max(n_stage, n_sheet), guard)
        if len(cand):
            sheet = [cv2.imread(str(C.STAGE / f))[..., ::-1] for f in cand["file"]]
            sheet = [cv2.resize(s, (160, 160), interpolation=cv2.INTER_AREA) for s in sheet]
            img = np.concatenate(sheet, 1)
            out.mkdir(parents=True, exist_ok=True)
            Image.fromarray(C.label_strip(img if img.shape[1] % 2 == 0 else img[:, :-1],
                                          "candidates for the lip-sync source, ranked left to right")
                            ).save(out / f"sheet_stage_{person}.png")
        want = (picks or {}).get(person)
        if want:
            names = [f"stage_{r.class_id}_{int(round(r.t_s * 1000)):09d}" for r in cand.itertuples()]
            idx = [k - 1 if isinstance(k, int) else names.index(k) for k in want
                   if (isinstance(k, int) and 0 < k <= len(cand)) or k in names]
            chosen = cand.iloc[idx]
        else:
            chosen = cand.head(n_stage)
        for r in chosen.itertuples():
            src = cv2.imread(str(C.STAGE / r.file), cv2.IMREAD_COLOR)[..., ::-1]
            H, W = src.shape[:2]
            box = (r.face_x, r.face_y, r.face_w, r.face_h)
            base_name = f"stage_{r.class_id}_{int(round(r.t_s * 1000)):09d}"
            for motion in motions:
                track = motion_track(motion, r.face_w / r.face_h, seed=int(r.class_id) + int(r.t_s))
                name = f"{base_name}_m-{motion}"
                d = out / person / name
                frames = motion_frames(src, box, track, 1.0, head_mask=True)
                _write_frames(d, frames[:: max(1, len(frames) // 24)])      # a preview subset
                cv2.imwrite(str(d / "base.png"), src[..., ::-1])
                fx, fy, fw, fh = box
                cx, cy = fx + fw / 2, fy + fh / 2
                boxes = [[cx + dx * fh - s_ * fw / 2, cy + dy * fh - s_ * fh / 2, s_ * fw, s_ * fh]
                         for dx, dy, s_, _rot in track]
                meta = {"person": person, "variant": name, "kind": "stage", "fps": C.FPS, "frames": len(track),
                        "size": [W, H], "face_boxes": np.round(boxes, 2).tolist(), "upscale": 2,
                        "base": "base.png", "base_face_box": [round(float(v), 2) for v in box],
                        "track": np.round(track, 6).tolist(), "head_mask": True, "motion": motion,
                        "source": {"class_id": int(r.class_id), "t_s": float(r.t_s)}}
                (d / "meta.json").write_text(json.dumps(meta, indent=1))
                written.append(meta)
        # stacked stills (never from a flagged window)
        si = C.STILLS / "index.csv"
        if si.exists() and n_stack:
            s = pd.read_csv(si)
            s = s[(s["person"] == person) & (s["frames_used"] >= 3) & ~s["speaking"].astype(bool)]
            s = s[~guard.hit(person, s["class_id"].to_numpy(), s["t_s"].to_numpy())]
            s = s[[(C.STILLS / f).exists() for f in s["file"]]]
            from faces.ae.dataset import RULE
            for r in s.sort_values("rho_median", ascending=False).head(n_stack).itertuples():
                img = cv2.imread(str(C.STILLS / r.file))[..., ::-1]
                pad = int(0.35 * img.shape[0])
                big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)
                blur = cv2.GaussianBlur(big, (0, 0), 6)
                m = np.zeros(big.shape[:2], np.float32)
                m[pad:-pad, pad:-pad] = 1
                m = cv2.GaussianBlur(m, (0, 0), 4)[..., None]
                big = (big * m + blur * (1 - m)).astype(np.uint8)
                x0, y0, x1, y1 = RULE.face_box()
                S = img.shape[0]
                box = [pad + x0 * S, pad + y0 * S, (x1 - x0) * S, (y1 - y0) * S]
                name = f"stack_{Path(r.file).stem}"
                d = out / person / name
                _write_frames(d, [big])
                meta = {"person": person, "variant": name, "kind": "stack", "fps": C.FPS, "frames": 1,
                        "size": [big.shape[1], big.shape[0]], "face_boxes": [np.round(box, 2).tolist()],
                        "upscale": 4, "motion": "none (still)",
                        "source": {"class_id": int(r.class_id), "t_s": float(r.t_s)}}
                (d / "meta.json").write_text(json.dumps(meta, indent=1))
                written.append(meta)
        if n_burst:
            raise SystemExit("strip bursts are no longer prepared: LatentSync's detector cannot find their faces")
    return written


def listening_segments(person: str, min_s: float = 3.0, allow_speaking: bool = False) -> pd.DataFrame:
    """In the extracted main-stage runs (talk/stagedense.py), the longest stretch of each run in
    which the person is not speaking (unless allow_speaking) and no hand covers the mouth."""
    from . import stagedense as SD
    ix = B.read_parquets(SD.OUT / "index")
    if not len(ix):
        return pd.DataFrame()
    ix = ix[ix["person"] == person].sort_values(["class_id", "clip_start_s", "k"])
    clips = B.read_parquets(SD.OUT / "clips").set_index("dir")
    rows = []
    for (cid, start), g in ix.groupby(["class_id", "clip_start_s"]):
        ok = ~g["hand_over_mouth"].astype(bool).to_numpy()
        if not allow_speaking:
            ok &= ~g["speaking"].astype(bool).to_numpy()
        best, cur, best_a = 0, 0, 0
        for i, v in enumerate(ok):
            cur = cur + 1 if v else 0
            if cur > best:
                best, best_a = cur, i - cur + 1
        if best < min_s * C.FPS:
            continue
        sub = g.iloc[best_a:best_a + best]
        d = str(Path(sub["file"].iloc[0]).parent)
        rows.append({"person": person, "class_id": int(cid), "dir": d, "k0": int(sub["k"].iloc[0]), "n": best,
                     "seconds": round(best / C.FPS, 2), "t0": float(sub["frame_t_s"].iloc[0]),
                     "face_w": float(sub["face_w"].median()), "sharp": float(sub["sharp_face"].median()),
                     "blinks_run": int(clips.loc[d, "blinks"]) if d in clips.index else 0,
                     "blink_rate": (int(clips.loc[d, "blinks"]) / max(float(clips.loc[d, "seconds"]), 1.0))
                     if d in clips.index else 0.0,
                     "speaking_share": float(sub["speaking"].mean())})
    return pd.DataFrame(rows)


def prep_video(people=C.PEOPLE, n: int = 1, out: Path = IN, max_s: float = 10.0, picks: dict | None = None
               ) -> list[dict]:
    """LatentSync sources from real main-stage video of the person listening (the default):
    the best listening stretches (long, large and sharp face, blinks in the run), at most
    max_s seconds from their middle, as a 24 fps clip. The restored clip is also the listener's
    idle footage, so these sources need no lip-synced idle clip."""
    import cv2
    from . import stagedense as SD
    guard = CameraOffGuard()
    written = []
    for person in people:
        seg = listening_segments(person)
        listening = True
        if not len(seg):                      # e.g. the professor speaks whenever he is on stage
            seg = listening_segments(person, allow_speaking=True)
            listening = False
            print(f"{person}: no listening stretch; using stage video in which he speaks (the lip-sync "
                  f"model replaces the lower face; his idle clip is then lip-synced to silence)", flush=True)
        if not len(seg):
            print(f"{person}: no usable stage stretch of 3 s or more yet", flush=True)
            continue
        seg = seg[~guard.hit(person, seg["class_id"].to_numpy(), seg["t0"].to_numpy(), stage=True)]
        if (seg["seconds"] >= 6).any():                  # long enough to loop without a visible repeat
            seg = seg[seg["seconds"] >= 6]
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)  # noqa: E731
        seg = seg.assign(score=z(np.minimum(seg["seconds"], max_s)) + z(np.log(seg["face_w"]))
                         + 0.5 * z(np.log(seg["sharp"].clip(lower=1))) + z(seg["blink_rate"]))
        want = (picks or {}).get(person)
        chosen = seg[seg["dir"].isin(want)] if want else seg.sort_values("score", ascending=False).head(n)
        for r in chosen.itertuples():
            m = min(r.n, int(max_s * C.FPS))
            k0 = r.k0 + (r.n - m) // 2
            files = [SD.OUT / r.dir / f"f_{k:05d}.jpg" for k in range(k0, k0 + m)]
            name = f"video_{r.class_id}_{Path(r.dir).name}"
            d = out / person / name
            d.mkdir(parents=True, exist_ok=True)
            frames = [cv2.imread(str(f))[..., ::-1] for f in files]
            C.write_video(d / "clip.mp4", frames, C.FPS, crf=10, title=f"stage source, {person}",
                          comment="Real class video of this person listening (main stage), a lip-sync source.")
            S = frames[0].shape[0]
            fh = S / 1.6                                   # the stage crop: face box + 30% each side
            box = [(S - 0.85 * fh) / 2, 0.3 * fh, 0.85 * fh, fh]
            meta = {"person": person, "variant": name, "kind": "video", "clip": "clip.mp4", "fps": C.FPS,
                    "frames": m, "size": [S, S], "face_boxes": [np.round(box, 1).tolist()] * m, "upscale": 3,
                    "motion": "real (main stage, " + ("listening" if listening else "speaking: mouth replaced") + ")",
                    "listening": listening, "blinks_in_run": int(r.blinks_run),
                    "source": {"class_id": int(r.class_id), "t_s": float(r.t0), "dir": r.dir, "k0": int(k0)}}
            (d / "meta.json").write_text(json.dumps(meta, indent=1))
            written.append(meta)
    return written


def compare(person: str, line: str, folders: list[Path], labels: list[str], out: Path, size: int = 360,
            model: str = "LatentSync 1.6") -> Path:
    """The same line from several source variants side by side: each pretrained output
    centre-cropped to a square, labelled, with the line's audio and the AI notice."""
    import cv2
    from PIL import Image, ImageDraw
    clips = []
    for d in folders:
        hit = sorted(p for p in Path(d).glob(f"*line_{line}*_raw.mp4"))
        if not hit:
            raise SystemExit(f"no line {line} in {d}")
        clips.append(C.Clip(hit[0]))
    n = max(c.n for c in clips)

    def panel(img, title):
        h, w = img.shape[:2]
        m = min(h, w)
        sq = cv2.resize(np.ascontiguousarray(img[(h - m) // 2:(h - m) // 2 + m, (w - m) // 2:(w - m) // 2 + m]),
                        (size, size), interpolation=cv2.INTER_AREA)
        head = Image.new("RGB", (size, 26), (30, 30, 30))
        ImageDraw.Draw(head).text((8, 5), title, font=C.font(14, True), fill=(235, 235, 235))
        return np.concatenate([np.asarray(head), sq], 0)
    frames = (C.label_strip(np.concatenate([panel(c.frame(i), t) for c, t in zip(clips, labels, strict=True)], 1),
                            f"AI-GENERATED  lip motion: external pretrained model ({model}); synthetic voice", h=26)
              for i in range(n))
    wav = extract_wav(sorted(Path(folders[0]).glob(f"*line_{line}*_raw.mp4"))[0], Path(out).with_suffix(".tmp.wav"))
    try:
        C.write_video(out, frames, clips[0].fps, audio=wav, title=f"lip-sync source variants, {person}, line {line}")
    finally:
        wav.unlink(missing_ok=True)
        for c in clips:
            c.close()
    return Path(out)


def mouth_metrics(path: Path, det: Yunet | None = None) -> dict:
    """Sync, smoothness and sharpness of one lip-synced clip's mouth region. The mouth box is
    fixed per clip (median of YuNet's mouth corners), so detector jitter is not measured."""
    import cv2

    from voices import audio as VA
    det = det or Yunet()
    frames, fps = read_video(path, max_side=384)
    corners = []
    for f in frames[:: max(1, len(frames) // 40)]:
        bgr = np.ascontiguousarray(f[..., ::-1])
        det.det.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, r = det.det.detect(bgr)
        if r is not None and len(r):
            j = int(np.argmax(r[:, 14]))
            corners.append(r[j, 10:14])
    if not corners:
        return {"clip": Path(path).name, "error": "no face"}
    mx0, my0, mx1, my1 = np.median(corners, 0)
    cx, cy, w = (mx0 + mx1) / 2, (my0 + my1) / 2, max(8.0, abs(mx1 - mx0) * 1.6)
    h = w * 0.9
    y0, y1, x0, x1 = int(cy - 0.4 * h), int(cy + 0.6 * h), int(cx - w / 2), int(cx + w / 2)
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames]
    box = [x[max(0, y0):y1, max(0, x0):x1] for x in g]
    face = [x[max(0, int(cy - 2.2 * h)):y1, max(0, int(cx - 1.2 * w)):int(cx + 1.2 * w)] for x in g]
    cue = np.array([fb.mean() - mb.mean() for fb, mb in zip(face, box, strict=True)])
    wav = extract_wav(path, Path(path).with_suffix(".tmp.wav"))
    x, sr = VA.read_wav(wav)
    wav.unlink(missing_ok=True)
    env = envelope(x, sr, fps, len(cue))
    d = np.r_[0.0, [np.abs(a - b).mean() for a, b in zip(box[1:], box[:-1], strict=True)]]
    lo, hi = env <= np.quantile(env, 0.3), env >= np.quantile(env, 0.7)
    return {"clip": Path(path).name, **sync_scores(cue, env, fps),
            "pause_jitter": round(float(d[lo].mean() / max(d[hi].mean(), 1e-6)), 3),
            "mouth_motion": round(float(d.mean()), 3),
            "mouth_sharpness": round(float(np.median([cv2.Laplacian(b, cv2.CV_32F).var() for b in box])), 1)}


def sweep(folders: list[Path], labels: list[str]) -> pd.DataFrame:
    """mouth_metrics for every line clip of each variant folder, with the pod's seconds per line."""
    det = Yunet()
    rows = []
    for d, lab in zip(folders, labels, strict=True):
        man = {}
        mp = Path(d) / "manifest.jsonl"
        if mp.exists():
            for ln in mp.read_text().splitlines():
                r = json.loads(ln)
                man[r["file"]] = r
        for clip in sorted(Path(d).glob("*line_*_raw.mp4")):
            m = mouth_metrics(clip, det)
            rows.append({"variant": lab, **m, "seconds_per_line": man.get(clip.name, {}).get("seconds")})
            print(json.dumps(rows[-1]), flush=True)
    df = pd.DataFrame(rows)
    if len(df):
        print(df.groupby("variant").mean(numeric_only=True).round(3).to_string())
    return df


def stretch_pose(person: str, seg: pd.DataFrame, step: int = 12, max_s: float = 30.0) -> pd.DataFrame:
    """Pose, steadiness, lighting and mouth movement of candidate stretches (YuNet at 2 Hz on
    the 160 px stage crops); a stretch longer than max_s is cut to its steadiest max_s window."""
    import cv2

    from . import stagedense as SD
    det = Yunet()
    out = []
    for r in seg.itertuples():
        recs = []
        for k in range(r.k0, r.k0 + r.n, step):
            img = cv2.imread(str(SD.OUT / r.dir / f"f_{k:05d}.jpg"))
            if img is None:
                continue
            det.det.setInputSize((img.shape[1], img.shape[0]))
            _, f = det.det.detect(img)
            if f is None or not len(f):
                recs.append(None)
                continue
            f = f[int(np.argmax(f[:, 14]))]
            rex, rey, lex, ley, nx, ny = f[4:10]
            ed = max(1e-3, float(np.hypot(lex - rex, ley - rey)))
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            x, y, w, h = (int(v) for v in f[:4])
            face = g[max(0, y):y + h, max(0, x):x + w]
            half = face.shape[1] // 2
            mx0, my0, mx1, my1 = f[10:14]
            mouth = g[int(min(my0, my1) - 0.3 * ed):int(max(my0, my1) + 0.4 * ed), int(mx0 - 0.2 * ed):int(mx1 + 0.2 * ed)]
            from .stagedense import overlay_dot
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
            band = ycc[min(img.shape[0] - 1, int(y + 0.8 * h)):, max(0, int(x - 0.25 * w)):int(x + 1.25 * w)]
            skin = float(((band[..., 1] >= 135) & (band[..., 1] <= 180) & (band[..., 2] >= 85)
                          & (band[..., 2] <= 135)).mean()) if band.size else 0.0
            recs.append({"k": k, "dot": overlay_dot(hsv), "skin_below": skin, "yaw": float((nx - (rex + lex) / 2) / ed), "pitch": float((ny - (rey + ley) / 2) / ed),
                         "roll": float(np.degrees(np.arctan2(ley - rey, lex - rex))), "cx": float(x + w / 2),
                         "cy": float(y + h / 2), "light": float(abs(face[:, :half].mean() - face[:, half:].mean())
                                                                / max(face.mean(), 1.0)) if face.size else np.nan,
                         "mouth": mouth.copy() if mouth.size else None})
        ok = [q for q in recs if q is not None]
        if len(ok) < max(3, len(recs) // 2):
            continue
        win = max(3, int(max_s * C.FPS / step))
        best, best_cost = (0, len(ok)), np.inf
        for a in range(0, max(1, len(ok) - win + 1)):
            seg_ = ok[a:a + win]
            cost = np.std([q["cx"] for q in seg_]) + np.std([q["cy"] for q in seg_]) + 20 * np.std([q["yaw"] for q in seg_])
            if cost < best_cost:
                best, best_cost = (a, min(len(ok), a + win)), cost
        sel = ok[best[0]:best[1]]
        mm = [q["mouth"] for q in sel if q["mouth"] is not None]
        mouth_move = float(np.mean([np.abs(cv2.resize(a, (24, 16)) - cv2.resize(b, (24, 16))).mean()
                                    for a, b in zip(mm[1:], mm[:-1], strict=True)])) if len(mm) > 2 else np.nan
        out.append({**r._asdict(), "k_start": sel[0]["k"], "k_end": sel[-1]["k"] + step,
                    "win_s": round((sel[-1]["k"] + step - sel[0]["k"]) / C.FPS, 1),
                    "yaw": float(np.median([abs(q["yaw"]) for q in sel])), "pitch": float(np.median([q["pitch"] for q in sel])),
                    "roll": float(np.median([abs(q["roll"]) for q in sel])),
                    "steady": float(best_cost), "light": float(np.nanmedian([q["light"] for q in sel])),
                    "mouth_move": mouth_move, "detected": round(len(ok) / max(1, len(recs)), 2),
                    "dots": int(sum(q["dot"] for q in sel)),
                    "skin_below": float(np.median([q["skin_below"] for q in sel])),
                    "skin_below_max": float(np.quantile([q["skin_below"] for q in sel], 0.9))})
    df = pd.DataFrame(out)
    if len(df):
        df = df[df["dots"] == 0]                         # no frame with a dot drawn over it
        # a hand at the chin or mouth: skin colour in the band from the chin down, well above the
        # person's usual (the median over all candidate stretches)
        df = df.copy()        # (a skin-colour hand test was tried and does not work here: pick by eye)
    if len(df):
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)  # noqa: E731
        pd_ = (df["pitch"] - df["pitch"].median()).abs()
        cost = (z(df["yaw"]) + z(pd_) + z(df["roll"]) + z(df["steady"]) + 0.5 * z(df["light"])
                - 0.5 * z(np.log(df["face_w"])))
        if df["speaking_share"].mean() > 0.5:          # always speaking (Watson): small mouth movement
            cost = cost + z(df["mouth_move"].fillna(df["mouth_move"].median()))
        df["rank_cost"] = cost.round(3)
        df = df.sort_values("rank_cost").reset_index(drop=True)
    return df


def candidate_sheet(person: str, n: int = 8, min_s: float = 10.0, out: Path | None = None,
                    keep: list[int] | None = None, title: str | None = None) -> pd.DataFrame:
    """Ranked stage stretches of the person and ONE labelled contact sheet (start, middle, end
    frame of each candidate window). Only frames that passed the stage checks are shown."""
    import cv2
    from PIL import Image, ImageDraw

    from . import stagedense as SD
    seg = listening_segments(person, min_s=min_s)
    if not len(seg):
        seg = listening_segments(person, min_s=min_s, allow_speaking=True)
    guard = CameraOffGuard()
    seg = seg[~guard.hit(person, seg["class_id"].to_numpy(), seg["t0"].to_numpy(), stage=True)]
    df = stretch_pose(person, seg).head(n)
    if keep:                                      # ranks chosen by eye (1-based), renumbered
        df = df.iloc[[k - 1 for k in keep if 0 < k <= len(df)]].reset_index(drop=True)
    rows = []
    for i, r in enumerate(df.itertuples()):
        ks = [r.k_start, (r.k_start + r.k_end) // 2, max(r.k_start, r.k_end - 12)]
        tiles = [cv2.resize(cv2.imread(str(SD.OUT / r.dir / f"f_{k:05d}.jpg")), (150, 150))[..., ::-1] for k in ks]
        strip = np.concatenate(tiles, 1)
        lab = Image.new("RGB", (strip.shape[1], 22), (30, 30, 30))
        ImageDraw.Draw(lab).text((6, 4), f"#{i + 1}  class {r.class_id}  t {r.t0 + (r.k_start - r.k0) / C.FPS:.0f} s  "
                                 f"{r.win_s:.0f} s  yaw {r.yaw:.2f}  steady {r.steady:.1f}",
                                 font=C.font(12, True), fill=(235, 235, 235))
        rows.append(np.concatenate([np.asarray(lab), strip], 0))
    if rows and out is not None:
        cols = 2 if len(rows) <= 8 else 3
        while len(rows) % cols:
            rows.append(np.zeros_like(rows[0]))
        grid = np.concatenate([np.concatenate(rows[c::cols], 0) for c in range(cols)], 1)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(C.label_strip(grid, title or f"{person}: candidate source stretches (real class video, label-checked)",
                                      h=24)).save(out)
    return df


LOOP_FPS = 25          # LatentSync's frame rate: loops are written at 25 fps so frame counts are exact


def _resample(frames: list[np.ndarray], fps_in: float, fps_out: float) -> list[np.ndarray]:
    n = int(round(len(frames) * fps_out / fps_in))
    return [frames[min(len(frames) - 1, int(round(i * fps_in / fps_out)))] for i in range(n)]


def _xfade(a: list[np.ndarray], b: list[np.ndarray], k: int) -> list[np.ndarray]:
    """a then b, the last k frames of a blended into the first k of b."""
    k = max(0, min(k, len(a), len(b)))
    if k == 0:
        return a + b
    w = np.linspace(0, 1, k + 2)[1:-1]
    mid = [(a[len(a) - k + j].astype(np.float32) * (1 - w[j]) + b[j].astype(np.float32) * w[j] + 0.5).astype(np.uint8)
           for j in range(k)]
    return a[:len(a) - k] + mid + b[k:]


def _calm_end(frames: list[np.ndarray], tail: int) -> int:
    """Index near the end with the least motion (a good place to turn around, not mid-blink:
    a blink is a burst of change in the eye region, so the calmest frame is not in one)."""
    g = [f.astype(np.float32).mean(2)[::4, ::4] for f in frames]
    d = np.r_[np.inf, [np.abs(a - b).mean() for a, b in zip(g[1:], g[:-1], strict=True)]]
    lo = max(1, len(frames) - tail)
    m = np.convolve(d, np.ones(3) / 3, "same")
    return lo + int(np.argmin(m[lo:]))


def prep_loop(person: str, parts: list[tuple[str, int, int]], name: str, listening: bool = True,
              out: Path = IN, xfade: int = 6) -> dict:
    """A long, seamless source from real stage stretches (dir, k0, k1 at 24 fps): the parts in
    time order joined with cross-fades, then played forward and back with the turn-arounds at
    the calmest frames near each end and cross-faded, so the loop is cyclic (its last frame
    leads into its first). Written at 25 fps. The pod starts each line's input at the loop
    frame the listener footage shows at that moment, so nothing jumps at a line change."""
    import cv2

    from . import stagedense as SD
    guard = CameraOffGuard()
    seq: list[np.ndarray] = []
    for (d, k0, k1) in parts:
        ix = B.read_parquets(SD.OUT / "index")
        row = ix[ix["file"].str.startswith(d + "/")].iloc[0]
        if guard.hit(person, int(row["class_id"]), float(row["clip_start_s"]), stage=True)[0]:
            raise SystemExit(f"{d} lies in a camera-off window")
        fr = []
        for k in range(k0, k1):                     # a window end may overshoot the run: stop there
            img = cv2.imread(str(SD.OUT / d / f"f_{k:05d}.jpg"))
            if img is None:
                break
            fr.append(img[..., ::-1])
        seq = _xfade(seq, fr, xfade) if seq else fr
    seq = _resample(seq, C.FPS, LOOP_FPS)
    tail = LOOP_FPS                                        # turn within the last second
    e = _calm_end(seq, tail)
    fwd = seq[:e + 1]
    s0 = len(seq) - 1 - _calm_end(seq[::-1], tail)        # the calmest frame near the start
    fwd = fwd[s0:]
    back = fwd[::-1][1:-1]
    loop = _xfade(fwd, back, 4)            # back ends on fwd[1], so the cycle closes on fwd[0] by itself
    d = out / person / f"loop_{name}"
    d.mkdir(parents=True, exist_ok=True)
    C.write_video(d / "clip.mp4", loop, LOOP_FPS, crf=10, title=f"stage loop source, {person}",
                  comment="Real class video of this person (main stage), looped as a lip-sync source.")
    S = loop[0].shape[0]
    fh = S / 1.6
    box = [(S - 0.85 * fh) / 2, 0.3 * fh, 0.85 * fh, fh]
    meta = {"person": person, "variant": f"loop_{name}", "kind": "video", "clip": "clip.mp4", "fps": LOOP_FPS,
            "frames": len(loop), "period": len(loop), "loop": True, "listening": listening, "size": [S, S],
            "face_boxes": [np.round(box, 1).tolist()] * len(loop), "upscale": 3,
            "motion": "real (main stage), looped forward and back with soft turns",
            "parts": [{"dir": p_, "k0": a, "k1": b} for p_, a, b in parts]}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def check_sources(root: Path = IN) -> list[str]:
    """Prepared sources that fall inside a camera-off window (they must be deleted)."""
    guard = CameraOffGuard()
    bad = []
    for m in sorted(Path(root).glob("*/*/meta.json")):
        meta = json.loads(m.read_text())
        src = meta.get("source")
        if src is None:                                   # older sources: parse the name
            parts = meta["variant"].split("_")
            try:
                src = {"class_id": int(parts[1]), "t_s": int(parts[2][:9]) / 1000}
            except (IndexError, ValueError):
                continue
        if guard.hit(meta["person"], src["class_id"], src["t_s"], stage=meta["kind"] == "stage")[0]:
            bad.append(f"{meta['person']}/{meta['variant']}")
    return bad


# --------------------------------------------------------------------------- project


def read_video(path: Path, max_side: int = 384) -> tuple[list[np.ndarray], float]:
    """RGB frames, shrunk so the longer side is at most max_side (the 48 px crop needs far less;
    this keeps a 15 s clip of 512 px frames well under the Mac's memory budget)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        s = max_side / max(fr.shape[:2])
        if s < 1:
            fr = cv2.resize(fr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        frames.append(fr[..., ::-1].copy())
    cap.release()
    return frames, fps


def extract_wav(path: Path, out: Path, sr: int = 24000) -> Path:
    import subprocess
    subprocess.run([C.ffmpeg_bin(), "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
                    "-c:a", "pcm_s16le", str(out)], check=True)
    return out


def resample_frames(frames: list[np.ndarray], fps_in: float, fps_out: float = C.FPS) -> list[np.ndarray]:
    """Nearest frame at each output time (25 -> 24 fps drops one frame in 25)."""
    n_out = int(np.floor(len(frames) / fps_in * fps_out + 1e-6))
    return [frames[min(len(frames) - 1, int(np.floor(i / fps_out * fps_in + 1e-6)))] for i in range(n_out)]


def latent_smooth(z: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or len(z) < 3:
        return z
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(z, sigma, axis=0, mode="nearest")


def blend_back(frame: np.ndarray, box, face48: np.ndarray) -> np.ndarray:
    """The projected face pasted back into the frame: resized to the crop, colours matched to
    the original inside a feathered ellipse on the face box."""
    import cv2
    x0, y0, side = crop_rect(box)
    S = int(round(side))
    X0, Y0 = int(round(x0)), int(round(y0))
    H, W = frame.shape[:2]
    face = cv2.resize(face48, (S, S), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    out = frame.astype(np.float32).copy()
    ax0, ay0, ax1, ay1 = max(0, X0), max(0, Y0), min(W, X0 + S), min(H, Y0 + S)
    if ax1 <= ax0 or ay1 <= ay0:
        return frame
    f = face[ay0 - Y0:ay1 - Y0, ax0 - X0:ax1 - X0]
    o = out[ay0:ay1, ax0:ax1]
    yy, xx = np.mgrid[ay0:ay1, ax0:ax1]
    bx, by, bw, bh = (float(v) for v in box[:4])
    r2 = ((xx - (bx + bw / 2)) / (bw * 0.62)) ** 2 + ((yy - (by + bh / 2)) / (bh * 0.62)) ** 2
    m = np.clip((1.0 - r2) / 0.25, 0, 1)[..., None]
    inside = m[..., 0] > 0.5
    if inside.sum() > 20:
        f = (f - f[inside].mean(0)) / (f[inside].std(0) + 1e-6) * o[inside].std(0) + o[inside].mean(0)
    out[ay0:ay1, ax0:ax1] = o * (1 - m) + f * m
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def project_clip(path: Path, person: str, faces: list[C.Face], det: Yunet, sigma: float = 0.0,
                 out: Path = PROJ, preview: bool = True) -> list[dict]:
    """Project one pretrained clip through each autoencoder; returns one row per projector.
    Writes under `out` (= projected/<model>/<variant>/): <projector>/<base>.npz (48 x 48, a tile
    source: `--faces brady=<that folder>`), <projector>_blend/<base>.npz (pasted back into the
    pretrained frame), pretrained48/<base>.npz (the pretrained face, cropped the same way) and
    preview/<base>__<projector>.mp4 (labelled side by side)."""
    from voices import audio as VA

    from .replay import mouth_cue
    frames, fps = read_video(path)
    frames = resample_frames(frames, fps, C.FPS)
    boxes = smooth_track([det.detect(f) for f in frames])
    crops = np.stack([crop48(f, b) for f, b in zip(frames, boxes, strict=True)])
    out.mkdir(parents=True, exist_ok=True)
    wav = extract_wav(path, out / f"{path.stem}.tmp.wav")
    x, sr = VA.read_wav(wav)
    base = path.stem.replace("_raw", "")
    rows = []
    C.save_frames(out / "pretrained48" / f"{base}.npz", crops, kind="pretrained crop", source=path.name, person=person)
    for face in faces:
        z = latent_smooth(face.encode(crops), sigma)
        dec = face.decode(z, person)
        tag = f"{face.spec}" + (f"_s{sigma:g}" if sigma > 0 else "")
        C.save_frames(out / tag / f"{base}.npz", dec, kind="projected", ae=face.spec, source=path.name,
                      person=person, label="lip motion from a pretrained model, face from our autoencoder")
        blend = [blend_back(f, b, d) for f, b, d in zip(frames, boxes, dec, strict=True)]
        hh, ww = blend[0].shape[:2]
        C.save_frames(out / f"{tag}_blend" / f"{base}.npz", np.stack([b[:hh - hh % 2, :ww - ww % 2] for b in blend]),
                      kind="projected+blend", ae=face.spec, source=path.name, person=person)
        rows.append({"clip": path.name, "person": person, "projector": tag, "frames": len(dec),
                     "audio_s": round(len(x) / sr, 3), "mouth_before": mouth_cue(crops).tolist(),
                     "mouth_after": mouth_cue(dec).tolist()})
        if preview:
            def panel(img, title):
                from .replay import _panel
                return _panel(img, title, 4)
            vid = [C.label_strip(np.concatenate([panel(a, "pretrained (external)"), panel(b, f"ours: {tag}")], 1),
                                 "AI-GENERATED  lip motion: pretrained model; face: our autoencoder")
                   for a, b in zip(crops, dec, strict=True)]
            C.write_video(out / "preview" / f"{base}__{tag}.mp4", vid, audio=wav, title=f"projection {tag}")
    wav.unlink(missing_ok=True)
    return rows


def project(specs: list[str], raw: Path = RAW, sigma: float = 0.0, allow_partial: bool = False,
            pattern: str = "AIGEN_*_raw.mp4", preview: bool = True) -> Path:
    faces = [C.Face(s, allow_partial=allow_partial) for s in specs]
    det = Yunet()
    rows = []
    for p in sorted(Path(raw).rglob(pattern)):
        rel = p.relative_to(raw).parts                    # <model>/<person>/<variant>/<file>
        if len(rel) < 4 or rel[1] not in C.PEOPLE:
            continue
        model, person, variant = rel[0], rel[1], rel[2]
        rows += project_clip(p, person, faces, det, sigma, out=PROJ / model / variant, preview=preview)
        print(f"projected {p.name} through {', '.join(specs)}", flush=True)
    PROJ.mkdir(parents=True, exist_ok=True)
    out = PROJ / "projection.jsonl"
    with out.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return out


# --------------------------------------------------------------------------- score


def envelope(x: np.ndarray, sr: int, fps: float = C.FPS, n: int | None = None) -> np.ndarray:
    """Speech envelope at the video frame rate: log energy in 40 ms windows centred on frames."""
    n = n or int(np.floor(len(x) / sr * fps))
    half = int(0.02 * sr)
    out = np.zeros(n)
    for i in range(n):
        c = int(i / fps * sr)
        seg = x[max(0, c - half):c + half]
        out[i] = np.log(np.mean(seg ** 2) + 1e-8) if len(seg) else np.log(1e-8)
    return out


def sync_scores(mouth: np.ndarray, env: np.ndarray, fps: float = C.FPS, search_s: float = 0.2,
                shifts=(0.3, 0.5)) -> dict:
    """Correlation of the mouth cue with the speech envelope at the best lag within +-search_s,
    and at the audio shifted by +-s for each s (both signs, worst case kept)."""
    from .replay import corr
    n = min(len(mouth), len(env))
    m, e = np.asarray(mouth[:n], float), np.asarray(env[:n], float)

    def at(lag: int) -> float:
        if lag >= 0:
            return corr(m[lag:], e[:n - lag])
        return corr(m[:n + lag], e[-lag:])
    L = int(round(search_s * fps))
    rs = {lag: at(lag) for lag in range(-L, L + 1)}
    best = max(rs, key=lambda k: -np.inf if np.isnan(rs[k]) else rs[k])
    out = {"sync_r": round(float(rs[best]), 3), "sync_lag_s": round(best / fps, 3)}
    for s in shifts:
        k = int(round(s * fps))
        vals = [at(best + k), at(best - k)]
        out[f"sync_r_shift{s:g}"] = round(float(np.nanmax(vals)), 3)
    return out


class IdentityProbe:
    """P(person) from PCA-128 codes of real burst frames of the training classes, and the
    distance to the person's nearest real frame relative to real frames' own."""

    def __init__(self):
        from sklearn.linear_model import LogisticRegression
        bt, arr = B.load_meta()
        z = B.codes("pca_k128")
        tr = bt["split"].to_numpy()[arr["burst"]] == "train"
        who = (bt["person"].to_numpy()[arr["burst"]] == "watson").astype(int)
        self.clf = LogisticRegression(max_iter=2000, C=0.1).fit(z[tr], who[tr])
        self.pca = C.Face("pca_k128")
        self.real = {p: z[tr & (who == i)] for i, p in enumerate(C.PEOPLE)}
        rng = np.random.default_rng(0)
        self.ref = {}
        for p, zz in self.real.items():                   # real frames' own NN distance (other bursts)
            b = arr["burst"][tr & (who == C.PEOPLE.index(p))]
            pick = rng.choice(len(zz), min(300, len(zz)), replace=False)
            d = []
            for i in pick:
                other = zz[b != b[i]]
                d.append(np.sqrt(((other - zz[i]) ** 2).sum(1)).min())
            self.ref[p] = float(np.median(d))

    def __call__(self, frames48: np.ndarray, person: str) -> dict:
        z = self.pca.encode(frames48)
        p = self.clf.predict_proba(z)[:, 1]
        p_person = p if person == "watson" else 1 - p
        zz = self.real[person]
        nn = np.array([np.sqrt(((zz - q) ** 2).sum(1)).min() for q in z[:: max(1, len(z) // 60)]])
        return {"p_person": round(float(p_person.mean()), 3),
                "nn_ratio": round(float(np.median(nn) / self.ref[person]), 3)}


def score_frames(frames48: np.ndarray, person: str, wav_x: np.ndarray, sr: int, probe: IdentityProbe,
                 mouth_ref: np.ndarray | None = None) -> dict:
    from .replay import corr, mouth_cue
    m = mouth_cue(frames48)
    env = envelope(wav_x, sr, C.FPS, len(m))
    out = {**sync_scores(m, env), **probe(frames48, person)}
    if mouth_ref is not None:
        n = min(len(m), len(mouth_ref))
        out["mouth_r"] = round(corr(m[:n], mouth_ref[:n]), 3)
        out["mouth_gain"] = round(float(np.std(m[:n]) / max(np.std(mouth_ref[:n]), 1e-9)), 3)
    return out


def score(proj: Path = PROJ, raw: Path = RAW) -> pd.DataFrame:
    """Every projected clip (and its pretrained crop) scored the same way."""
    from voices import audio as VA

    from .replay import mouth_cue
    probe = IdentityProbe()
    rows = []
    for pre in sorted(Path(proj).glob("*/*/pretrained48/*.npz")):
        vdir = pre.parent.parent
        model, variant, base = vdir.parent.name, vdir.name, pre.stem
        crops, meta = C.load_frames(pre)
        person = meta["person"]
        rawp = Path(raw) / model / person / variant / f"{base}_raw.mp4"
        if not rawp.exists():
            continue
        wav = extract_wav(rawp, vdir / f"{base}.tmp.wav")
        x, sr = VA.read_wav(wav)
        wav.unlink(missing_ok=True)
        m_ref = mouth_cue(crops)
        key = {"model": model, "variant": variant, "clip": base, "person": person}
        rows.append({**key, "projector": "none (pretrained crop)", **score_frames(crops, person, x, sr, probe)})
        for d in sorted(p for p in vdir.iterdir() if p.is_dir()):
            if d.name in ("pretrained48", "preview") or d.name.endswith("_blend") or not (d / pre.name).exists():
                continue
            fr, _ = C.load_frames(d / pre.name)
            rows.append({**key, "projector": d.name, **score_frames(fr, person, x, sr, probe, m_ref)})
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(Path(proj) / "scores.csv", index=False)
        speech = df[~df["clip"].str.contains("idle")]
        summ = speech.groupby(["person", "model", "projector"]).mean(numeric_only=True).round(3)
        summ.to_csv(Path(proj) / "scores_summary.csv")
        print(summ.to_string())
    return df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--people", default=",".join(C.PEOPLE))
    p.add_argument("--n-stage", type=int, default=1)
    p.add_argument("--n-stack", type=int, default=1)
    p.add_argument("--n-burst", type=int, default=0)
    p.add_argument("--pick", action="append", default=[],
                   help="PERSON=I,J or PERSON=stage_<class>_<t ms>: stage stills (sheet position or name)")
    p.add_argument("--motion", default="gentle", help="comma list of: static, gentle")
    p.add_argument("--video", type=int, default=0, help="N real main-stage listening clips per person (the default source)")
    q = sub.add_parser("project")
    q.add_argument("--ae", default="pca_k128,conv_k128")
    q.add_argument("--raw", type=Path, default=RAW)
    q.add_argument("--sigma", type=float, default=0.0, help="latent smoothing over frames (Gaussian sd)")
    q.add_argument("--pattern", default="AIGEN_*_raw.mp4")
    q.add_argument("--no-preview", action="store_true")
    q.add_argument("--allow-partial", action="store_true")
    sub.add_parser("score")
    sub.add_parser("check", help="prepared sources inside a camera-off window (must be deleted)")
    cm = sub.add_parser("compare", help="one line from several variant folders, side by side")
    cm.add_argument("--person", required=True)
    cm.add_argument("--line", required=True, help="e.g. 001")
    cm.add_argument("--folders", required=True, help="comma list of output folders (pulled)")
    cm.add_argument("--labels", required=True, help="comma list, one per folder")
    cm.add_argument("--out", type=Path, required=True)
    cs = sub.add_parser("candidates", help="ranked stage stretches and one labelled contact sheet")
    cs.add_argument("--person", required=True)
    cs.add_argument("--n", type=int, default=8)
    cs.add_argument("--min-s", type=float, default=10.0)
    cs.add_argument("--keep", default="", help="ranks to keep (1-based), e.g. 3,6,8")
    cs.add_argument("--name", default="candidates")
    lp = sub.add_parser("loop", help="a seamless looped source from chosen stage stretches")
    lp.add_argument("--person", required=True)
    lp.add_argument("--name", required=True)
    lp.add_argument("--parts", required=True, help="DIR:K0:K1 ... (24 fps frame ranges), space separated")
    lp.add_argument("--speaking", action="store_true", help="the source shows him speaking (idle is lip-synced to silence)")
    sw = sub.add_parser("sweep", help="sync, smoothness, sharpness and time of settings variants")
    sw.add_argument("--folders", required=True)
    sw.add_argument("--labels", required=True)
    a = ap.parse_args(argv)
    C.threads(2)
    if a.cmd == "prep":
        picks = {k: [int(v) if v.isdigit() else v for v in vs.split(",") if v]
                 for k, _, vs in (x.partition("=") for x in a.pick)}
        if a.video:
            for m in prep_video(tuple(a.people.split(",")), a.video):
                print(f"{m['person']}/{m['variant']}: real stage video, {m['frames']} frames, blinks in the run: "
                      f"{m['blinks_in_run']}", flush=True)
        for m in prep(tuple(a.people.split(",")), a.n_stage, a.n_stack, a.n_burst, picks=picks,
                      motions=tuple(x for x in a.motion.split(",") if x)):
            print(f"{m['person']}/{m['variant']}: {m['kind']}, {m['frames']} frames, {m['size']}", flush=True)
        print(f"sources under {IN}; contact sheets: {IN}/sheet_stage_<person>.png")
    elif a.cmd == "project":
        print(project([s for s in a.ae.split(",") if s], a.raw, a.sigma, a.allow_partial, a.pattern,
                      not a.no_preview))
    elif a.cmd == "compare":
        from .assemble import check_private
        check_private(a.out)
        print(compare(a.person, a.line, [Path(x) for x in a.folders.split(",")], a.labels.split(","), a.out))
    elif a.cmd == "candidates":
        out = LS / f"{a.name}_{a.person}.png"
        keep = [int(x) for x in a.keep.split(",") if x]
        df = candidate_sheet(a.person, a.n, a.min_s, out, keep or None,
                             f"{a.person}: source stretches to choose from (real class video)" if keep else None)
        print(df[["class_id", "dir", "k_start", "k_end", "win_s", "yaw", "pitch", "roll", "steady", "light",
                  "mouth_move", "face_w", "blinks_run", "rank_cost"]].round(3).to_string())
        df.to_csv(LS / f"{a.name}_{a.person}.csv", index=False)
        print(f"sheet: {out}")
    elif a.cmd == "loop":
        parts = [(q.split(":")[0], int(q.split(":")[1]), int(q.split(":")[2])) for q in a.parts.split()]
        m = prep_loop(a.person, parts, a.name, listening=not a.speaking)
        print(f"{m['person']}/{m['variant']}: {m['frames']} frames at {m['fps']} fps ({m['frames'] / m['fps']:.1f} s loop)")
    elif a.cmd == "sweep":
        sweep([Path(x) for x in a.folders.split(",")], a.labels.split(","))
    elif a.cmd == "check":
        bad = check_sources()
        print("sources in camera-off windows:", bad or "none")
        return 1 if bad else 0
    else:
        score()
    return 0


if __name__ == "__main__":
    sys.exit(main())
