"""Shared pieces: paths, the AI-generated label, fonts, the autoencoder wrapper, clip reading
and writing through ffmpeg.

Every file this package writes that holds a face or a voice goes under `private/talk/` and
carries the AI-generated label: a visible strip or banner in every video frame, and the same
statement in the file's metadata.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P3 = HERE.parent                                            # pipeline3/
PRIV = P3 / "private"
OUT = PRIV / "talk"
DENSE = PRIV / "faces_dense"
FACES = PRIV / "faces"
RUNS = Path(os.environ.get("TALK_AE_RUNS", FACES / "ae_out" / "runs"))   # override: an older ladder
SPLIT_CSV = FACES / "ae_data" / "split.csv"
STILLS = FACES / "ae_out" / "stack" / "stills"
STAGE = PRIV / "faces_stage"
VOICES_OUT = PRIV / "voices" / "pod" / "out"
PEOPLE = ("brady", "watson")
FPS = 24

AI_LABEL = "AI-generated: voices and faces are synthetic"
AI_COMMENT = ("AI-generated video: the voices and faces are synthetic (cloned voices, faces drawn "
              "by models trained on class recordings), made with the permission of both people "
              "for a CS156 class project. Not a real recording.")


def threads(n: int = 2) -> None:
    """At most n threads for torch, OpenCV and BLAS (the Mac is shared with other jobs)."""
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(v, str(n))
    try:
        import cv2
        cv2.setNumThreads(n)
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        torch.set_num_threads(n)
    except Exception:  # noqa: BLE001
        pass


def ffmpeg_bin(name: str = "ffmpeg") -> str:
    p = shutil.which(name) or f"/opt/homebrew/bin/{name}"
    if not Path(p).exists():
        raise SystemExit(f"{name} not found")
    return p


# --------------------------------------------------------------------------- fonts


def font_path(bold: bool = False) -> str:
    """DejaVu Sans (Bitstream Vera licence): shipped with matplotlib, and in Ubuntu's
    fonts-dejavu-core. TALK_FONT overrides."""
    env = os.environ.get("TALK_FONT_BOLD" if bold else "TALK_FONT")
    if env and Path(env).exists():
        return env
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    cands = []
    try:
        import matplotlib
        cands.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name)
    except Exception:  # noqa: BLE001
        pass
    cands += [Path("/usr/share/fonts/truetype/dejavu") / name, Path("/usr/share/fonts/TTF") / name]
    for c in cands:
        if c.exists():
            return str(c)
    raise SystemExit("no DejaVu font found: pip install matplotlib, or set TALK_FONT")


_FONTS: dict = {}

# The classroom style matches the class interface's look: an Arial/Helvetica-like sans for the
# interface and a Georgia-like serif for the poll text. On the Mac these are the system's Arial
# and Georgia (used only to render, never copied into the repo); elsewhere open look-alikes
# (Liberation Sans / Serif, metric-compatible with Arial / Times), then DejaVu.
_SUPP = Path("/System/Library/Fonts/Supplemental")
_LIB = Path("/usr/share/fonts/truetype/liberation")
FAMILIES = {
    ("sans", False): [_SUPP / "Arial.ttf", _LIB / "LiberationSans-Regular.ttf"],
    ("sans", True): [_SUPP / "Arial Bold.ttf", _LIB / "LiberationSans-Bold.ttf"],
    ("serif", False): [_SUPP / "Georgia.ttf", Path("/usr/share/fonts/truetype/gelasio/Gelasio-Regular.ttf"),
                       _LIB / "LiberationSerif-Regular.ttf"],
    ("serif", True): [_SUPP / "Georgia Bold.ttf", Path("/usr/share/fonts/truetype/gelasio/Gelasio-Bold.ttf"),
                      _LIB / "LiberationSerif-Bold.ttf"],
}


def family_path(family: str, bold: bool = False) -> str:
    """The first installed font of a family ('sans', 'serif'); DejaVu if none is."""
    env = os.environ.get(f"TALK_{family.upper()}{'_BOLD' if bold else ''}")
    if env and Path(env).exists():
        return env
    for p in FAMILIES.get((family, bool(bold)), []):
        if p.exists():
            return str(p)
    if family == "serif":
        try:
            import matplotlib
            p = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ("DejaVuSerif-Bold.ttf" if bold else "DejaVuSerif.ttf")
            if p.exists():
                return str(p)
        except Exception:  # noqa: BLE001
            pass
    return font_path(bold)


def font(size: int, bold: bool = False, family: str = "dejavu"):
    from PIL import ImageFont
    key = (int(size), bool(bold), family)
    if key not in _FONTS:
        path = font_path(bold) if family == "dejavu" else family_path(family, bold)
        _FONTS[key] = ImageFont.truetype(path, int(size))
    return _FONTS[key]


def label_strip(frame: np.ndarray, text: str, h: int = 20, bg=(150, 20, 20)) -> np.ndarray:
    """The frame with a strip below it that reads `text` (white on dark red). Heights stay even."""
    from PIL import Image, ImageDraw
    H, W = frame.shape[:2]
    h = h + (H + h) % 2
    strip = Image.new("RGB", (W, h), bg)
    d = ImageDraw.Draw(strip)
    size = max(8, h - 8)
    f = font(size, bold=True)
    while d.textlength(text, font=f) > W - 6 and size > 6:
        size -= 1
        f = font(size, bold=True)
    while d.textlength(text, font=f) > W - 6 and len(text) > 14:     # still too long: cut the end
        text = text[:-2].rstrip() + "…" if not text.endswith("…") else text[:-3].rstrip() + "…"
    tw = d.textlength(text, font=f)
    d.text(((W - tw) / 2, (h - size) / 2 - 1), text, fill=(255, 255, 255), font=f)
    out = np.concatenate([frame, np.asarray(strip)], 0)
    if out.shape[1] % 2:
        out = np.concatenate([out, out[:, -1:]], 1)
    return out


def upscale(frame: np.ndarray, size: int, how: str = "nearest") -> np.ndarray:
    import cv2
    interp = {"nearest": cv2.INTER_NEAREST, "lanczos": cv2.INTER_LANCZOS4,
              "cubic": cv2.INTER_CUBIC, "area": cv2.INTER_AREA}[how]
    return cv2.resize(frame, (size, size), interpolation=interp)


# --------------------------------------------------------------------------- autoencoders


def parse_spec(spec: str) -> tuple[str, int]:
    """'conv_k64' -> ('conv', 64); 'pca_k128' -> ('pca', 128)."""
    name, _, k = spec.rpartition("_k")
    if not name or not k.isdigit():
        raise ValueError(f"model spec {spec!r}: expected <model>_k<k>, e.g. conv_k64")
    return name, int(k)


class Face:
    """A trained face autoencoder, read-only: encode 48x48 RGB crops to codes and decode codes
    to crops. For the two-decoder model `person` picks the decoder; the ladder models have one
    decoder for both people."""

    def __init__(self, spec: str, runs: Path = RUNS, allow_partial: bool = False, model=None):
        import torch
        self.spec = spec
        self.name, self.k = parse_spec(spec)
        if model is not None:                               # tests: an untrained model
            self.model = model.eval()
            self.partial = False
        else:
            from faces.ae.evaluate import load_run
            run_dir = Path(runs) / ("pca" if self.name == "pca" else spec)
            got = load_run(run_dir, torch.device("cpu"))
            if got is None:
                raise SystemExit(f"no trained weights for {spec} under {runs}")
            m, _cfg = got
            self.model = (m.with_k(self.k) if self.name == "pca" else m).eval()
            done = (run_dir / "done.json").exists()
            self.partial = not done
            if self.partial and not allow_partial:
                raise SystemExit(f"{spec} is still training (no done.json); pass --allow-partial "
                                 "to use its best weights so far")
        self.swap = self.name == "swap"
        self.size = self._out_size()

    def _out_size(self) -> int:
        """The decoder's output side (48 for the ladder; larger for a stage-resolution model)."""
        import torch
        with torch.no_grad():
            z = torch.zeros(1, self.k)
            x = self.model.decode(z, 0) if self.swap else self.model.decode(z)
        return int(x.shape[-1]) if x.ndim == 4 else int(round((x.numel() / 3) ** 0.5))

    def encode(self, imgs: np.ndarray, batch: int = 256) -> np.ndarray:
        import torch

        from faces.ae.models import to_float
        out = []
        with torch.no_grad():
            for a in range(0, len(imgs), batch):
                out.append(self.model.encode(to_float(np.ascontiguousarray(imgs[a:a + batch]))).numpy())
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, self.k), np.float32)

    def decode(self, z: np.ndarray, person: int | str = 0, batch: int = 256) -> np.ndarray:
        import torch
        who = PEOPLE.index(person) if isinstance(person, str) else int(person)
        out = []
        with torch.no_grad():
            for a in range(0, len(z), batch):
                zz = torch.as_tensor(np.asarray(z[a:a + batch], np.float32))
                x = self.model.decode(zz, who) if self.swap else self.model.decode(zz)
                x = x.reshape(len(zz), 3, self.size, self.size).clamp(0, 1)
                out.append((x.permute(0, 2, 3, 1).numpy() * 255 + 0.5).astype(np.uint8))
        return np.concatenate(out) if out else np.zeros((0, self.size, self.size, 3), np.uint8)


# --------------------------------------------------------------------------- clips


def ffprobe_duration(path: Path) -> float:
    r = subprocess.run([ffmpeg_bin("ffprobe"), "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def ffprobe_tags(path: Path) -> dict:
    r = subprocess.run([ffmpeg_bin("ffprobe"), "-v", "error", "-show_entries", "format_tags",
                        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return {k.lower(): v for k, v in json.loads(r.stdout).get("format", {}).get("tags", {}).items()}


def write_video(path: Path, frames: Iterable[np.ndarray], fps: float = FPS, audio: Path | None = None,
                title: str = "", comment: str = AI_COMMENT, crf: int = 18, threads_n: int = 2,
                preset: str = "medium", extra_meta: dict | None = None) -> Path:
    """Frames (H x W x 3 RGB uint8, all the same size, even sides) to an H.264 MP4 through an
    ffmpeg pipe, with the AI-generated statement in the metadata; `audio` is muxed as AAC.
    Written to a .part file and renamed when ffmpeg succeeds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.mp4")
    it = iter(frames)
    first = next(it)
    H, W = first.shape[:2]
    if H % 2 or W % 2:
        raise ValueError(f"frame size {W}x{H}: both sides must be even")
    cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y", "-threads", str(threads_n),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "pipe:0"]
    if audio is not None:
        cmd += ["-i", str(audio)]
    cmd += ["-map", "0:v"] + (["-map", "1:a", "-c:a", "aac", "-b:a", "160k"] if audio is not None else [])
    cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-threads", str(threads_n), "-movflags", "+faststart+use_metadata_tags",
            "-metadata", f"title={('[AI-GENERATED] ' + title).strip()}",
            "-metadata", f"comment={comment}", "-metadata", f"description={comment}",
            "-metadata", "ai_generated=true"]
    for k, v in (extra_meta or {}).items():
        cmd += ["-metadata", f"{k}={v}"]
    cmd += [str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = 0
    try:
        proc.stdin.write(np.ascontiguousarray(first, np.uint8).tobytes())
        n = 1
        for fr in it:
            if fr.shape[:2] != (H, W):
                raise ValueError(f"frame {n} is {fr.shape[1]}x{fr.shape[0]}, expected {W}x{H}")
            proc.stdin.write(np.ascontiguousarray(fr, np.uint8).tobytes())
            n += 1
    finally:
        proc.stdin.close()
        code = proc.wait()
    if code != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed ({code}) writing {path.name}")
    tmp.replace(path)
    return path


def save_frames(path: Path, frames: np.ndarray, fps: float = FPS, **meta) -> Path:
    """The model's own frames, lossless (uint8 N x H x W x 3) with their metadata. Used by the
    assembler as a tile source; the MP4 previews next to them carry the visible label."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = {"fps": fps, "frames": int(len(frames)), "ai_generated": True, "label": AI_LABEL, **meta}
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(tmp, frames=np.asarray(frames, np.uint8), meta=np.array(json.dumps(m)))
    tmp.replace(path)
    return path


def load_frames(path: Path) -> tuple[np.ndarray, dict]:
    z = np.load(path)
    return z["frames"], json.loads(str(z["meta"]))


class Clip:
    """A face source for one tile: frames .npz (lossless model output), a video (with an
    optional sidecar .json giving `face_rect` [x, y, w, h], the face area without the label
    strip), or a still image. `frame(i)` gives frame i (clamped to the last frame, or wrapped
    with loop=True); video is read forward only, reopened when asked to go back."""

    def __init__(self, path: Path, loop: bool = False):
        import cv2
        self.path, self.loop = Path(path), loop
        self.rect = None
        side = self.path.with_suffix(".json")
        if side.exists():
            try:
                self.rect = json.loads(side.read_text()).get("face_rect")
            except Exception:  # noqa: BLE001
                self.rect = None
        suf = self.path.suffix.lower()
        self.frames = None
        self.cap = None
        if suf == ".npz":
            self.frames, meta = load_frames(self.path)
            self.fps = float(meta.get("fps", FPS))
            self.n = len(self.frames)
        elif suf in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            img = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(self.path)
            self.frames = img[None, ..., ::-1].copy()
            self.fps, self.n = FPS, 1
        else:
            cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                raise FileNotFoundError(self.path)
            self.fps = float(cap.get(cv2.CAP_PROP_FPS) or FPS)
            self.n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
            self._open()
        self.duration = self.n / self.fps if self.n else 0.0

    def _open(self):
        import cv2
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(str(self.path))
        self.pos, self.last = -1, None

    def _crop(self, fr: np.ndarray) -> np.ndarray:
        if self.rect:
            x, y, w, h = (int(v) for v in self.rect)
            fr = fr[y:y + h, x:x + w]
        return fr

    def frame(self, i: int) -> np.ndarray:
        if self.n <= 0 and self.cap is None:
            raise ValueError(f"{self.path.name}: no frames")
        n = max(1, self.n)
        i = i % n if self.loop else min(max(0, i), n - 1)
        if self.frames is not None:
            return self._crop(self.frames[i])
        if i < self.pos:
            self._open()
        while self.pos < i:
            ok, fr = self.cap.read()
            if not ok:
                break
            self.pos += 1
            self.last = fr[..., ::-1]
        if self.last is None:
            raise ValueError(f"{self.path.name}: could not read frame {i}")
        return self._crop(self.last)

    def at(self, t: float) -> np.ndarray:
        return self.frame(int(np.floor(t * self.fps + 1e-6)))

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
