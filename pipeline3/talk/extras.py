"""Two small extras made from finished pieces (Mac, no GPU). Both carry the AI notice in every frame.

  bloopers  a blooper reel. The assembler's video of the blooper script is cut into its clips;
            a clapperboard with the take number and a "Cut!" go between them, as at the end of a
            film. Which clips are scripted is kept in the .json beside the video, not on screen.
  verdict   one lip-synced clip of one person with a scarf and a small cartoon rat in a chef's hat
            drawn on (tracked to the face), a banner saying that it is a joke, the words as captions,
            and a grading-book card.

    $PY -m talk.extras bloopers --video RAW.mp4 --script bloopers.jsonl --out AIGEN_bloopers.mp4
    $PY -m talk.extras verdict --clip LIPSYNCED.mp4 --wav LINE.wav --text "..." --out AIGEN_verdict.mp4

The blooper script is the voiced script (JSON lines) with three more fields per line: `clip` (which
clip the line belongs to), `clip_title`, and `words_by` ("model" or "scripted"; `source` says
which debate a model's line came from). RAW.mp4 is `talk.assemble`'s video of that script, with
its .json beside it (the lines' start and end times).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from talk import common as C

SR = 48000
BANNER_BG, BANNER_FG = (255, 200, 61), (20, 20, 20)
BG = (18, 19, 23)
NOTICE = "AI-generated: synthetic voices and faces of Brady and Prof. Watson, made with their permission"
HAND_FONTS = ["/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf", "/System/Library/Fonts/Noteworthy.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"]


# --------------------------------------------------------------------------- sound


def read_audio(path: Path, sr: int = SR) -> np.ndarray:
    """Any audio or video file's sound as mono float32 at `sr` (through ffmpeg)."""
    r = subprocess.run([C.ffmpeg_bin(), "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
                        "-f", "f32le", "pipe:1"], capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.float32).copy()


def write_wav(path: Path, x: np.ndarray, sr: int = SR) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return Path(path)


def clap(sr: int = SR, seed: int = 0) -> np.ndarray:
    """A clapperboard: two noise bursts a few milliseconds apart with a short wooden ring."""
    rng = np.random.default_rng(seed)
    n = int(0.16 * sr)
    t = np.arange(n) / sr
    burst = rng.standard_normal(n) * np.exp(-t / 0.010)
    burst = np.diff(burst, prepend=0.0) * 0.9 + burst * 0.35             # brighter
    ring = np.sin(2 * np.pi * 1150 * t) * np.exp(-t / 0.035) * 0.35 + np.sin(2 * np.pi * 420 * t) * np.exp(-t / 0.05) * 0.3
    x = burst + ring
    d = int(0.011 * sr)
    x[d:] += 0.6 * burst[:-d]
    return (0.7 * x / np.abs(x).max()).astype(np.float32)


def say(text: str, voice: str | None, sr: int = SR) -> np.ndarray | None:
    """A system voice saying `text` (macOS `say`); None when there is no such program."""
    if not shutil.which("say"):
        return None
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "say.aiff"
        cmd = ["say", "-o", str(out)] + (["-v", voice] if voice else []) + [text]
        if subprocess.run(cmd, capture_output=True).returncode != 0 or not out.exists():
            return None
        x = read_audio(out, sr)
    return (0.8 * x / max(1e-6, np.abs(x).max())).astype(np.float32)


def put(track: np.ndarray, x: np.ndarray | None, at_s: float, sr: int = SR) -> None:
    if x is None:
        return
    a = max(0, int(at_s * sr))
    b = min(len(track), a + len(x))
    if b > a:
        track[a:b] += x[: b - a]


# --------------------------------------------------------------------------- drawing


def fit_font(d, text: str, width: int, size: int, bold: bool = False, family: str = "sans"):
    """The largest font up to `size` at which `text` fits in `width`."""
    while size > 10:
        f = C.font(size, bold, family)
        if d.textlength(text, font=f) <= width:
            return f
        size -= 1
    return C.font(size, bold, family)


def banner(img, text: str, h: int, bg=BANNER_BG, fg=BANNER_FG) -> None:
    """The notice as a full-width strip across the top of a PIL image."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, img.width, h), fill=bg)
    f = fit_font(d, text, img.width - 60, int(h * 0.52), bold=True)
    d.text((img.width / 2, h / 2), text, font=f, fill=fg, anchor="mm")


def slate(size: tuple[int, int], take: int, title: str, words: str, scripted: bool, is_open: bool,
          head: str = "BLOOPER REEL") -> np.ndarray:
    """One slate frame: a clapperboard with the take number, the clip's title and whose words."""
    from PIL import Image, ImageDraw
    W, H = size
    s = H / 1080
    img = Image.new("RGB", (W, H), BG)
    banner(img, NOTICE, int(46 * s))
    d = ImageDraw.Draw(img)
    # the board
    bx, by, bw, bh = int(300 * s), int(430 * s), int(520 * s), int(360 * s)
    if not title:
        bx = (W - bw) // 2
    d.rounded_rectangle((bx, by, bx + bw, by + bh), radius=int(14 * s), fill=(34, 36, 42), outline=(235, 235, 235), width=max(2, int(4 * s)))
    for k in (1, 2):
        y = by + int(bh * k / 3)
        d.line((bx, y, bx + bw, y), fill=(235, 235, 235), width=max(1, int(2 * s)))
    d.text((bx + int(22 * s), by + int(18 * s)), head, font=C.font(int(40 * s), True, "sans"), fill=(240, 240, 240))
    d.text((bx + int(22 * s), by + int(bh / 3) + int(20 * s)), "TAKE", font=C.font(int(34 * s), False, "sans"), fill=(190, 190, 190))
    d.text((bx + bw - int(26 * s), by + int(bh / 3) + int(bh / 6)), str(take), font=C.font(int(96 * s), True, "sans"), fill=(255, 255, 255), anchor="rm")
    d.text((bx + int(22 * s), by + int(2 * bh / 3) + int(26 * s)), "CS156 · Final Pipeline", font=C.font(int(30 * s), False, "sans"), fill=(190, 190, 190))
    # the sticks: a fixed lower one and an upper one hinged at the left, open before the clap
    sh = int(52 * s)

    def stick(y0: int, ang: float) -> None:
        lay = Image.new("RGBA", (bw, sh), (245, 245, 245, 255))
        ld = ImageDraw.Draw(lay)
        for k in range(-2, 14):
            x0 = int(k * bw / 9)
            ld.polygon([(x0, sh), (x0 + int(bw / 18), sh), (x0 + int(bw / 18) + sh, 0), (x0 + sh, 0)], fill=(20, 20, 20, 255))
        big = Image.new("RGBA", (2 * bw, 2 * bw), (0, 0, 0, 0))
        big.paste(lay, (bw, bw - sh))                              # hinge at the centre of `big`: the stick's lower left corner
        rot = big.rotate(ang, resample=Image.BICUBIC, center=(bw, bw))
        img.paste(rot, (bx - bw, y0 + sh - bw), rot)

    stick(by - sh - int(4 * s), 0.0)
    stick(by - 2 * sh - int(8 * s), 17.0 if is_open else 0.0)
    if not title:
        return np.asarray(img, np.uint8)
    # the words
    tx = bx + bw + int(90 * s)
    tw = W - tx - int(110 * s)
    f = fit_font(d, title, tw, int(84 * s), bold=True)
    d.text((tx, int(505 * s)), title, font=f, fill=(255, 255, 255))
    d.text((tx, int(625 * s)), words, font=fit_font(d, words, tw, int(36 * s)), fill=BANNER_BG if scripted else (200, 204, 212))
    return np.asarray(img, np.uint8)


def card(size: tuple[int, int], lines: list[tuple[str, int, bool]]) -> np.ndarray:
    """A plain card: the notice strip and centred lines of (text, size at 1080p, bold)."""
    from PIL import Image, ImageDraw
    W, H = size
    s = H / 1080
    img = Image.new("RGB", (W, H), BG)
    banner(img, NOTICE, int(46 * s))
    d = ImageDraw.Draw(img)
    y = H / 2 - sum(int(sz * 1.5 * s) for _, sz, _ in lines) / 2
    for text, sz, bold in lines:
        d.text((W / 2, y), text, font=fit_font(d, text, W - 200, int(sz * s), bold), fill=(255, 255, 255) if bold else (200, 204, 212), anchor="ma")
        y += int(sz * 1.5 * s)
    return np.asarray(img, np.uint8)


# --------------------------------------------------------------------------- bloopers


def clips_of(rows: list[dict], lines: list[dict], pad: float = 0.28) -> list[dict]:
    """The reel's clips in order: title, whose words, and the stretch of the raw video to keep."""
    if len(rows) != len(lines):
        raise SystemExit(f"the script has {len(rows)} lines, the video's metadata {len(lines)}")
    out = []
    for c in sorted({int(r["clip"]) for r in rows}):
        idx = [k for k, r in enumerate(rows) if int(r["clip"]) == c]
        r0 = rows[idx[0]]
        scripted = any(rows[k].get("words_by") == "scripted" for k in idx)
        src = r0.get("source") or ""
        words = "words: scripted" if scripted else "words: the models' own" + (f", from {src}" if src else "")
        out.append({"clip": c, "title": r0.get("clip_title") or f"Clip {c + 1}", "scripted": scripted, "words": words,
                    "t0": max(0.0, float(lines[idx[0]]["start_s"]) - pad), "t1": float(lines[idx[-1]]["end_s"]) + pad})
    return out


def bloopers(video: Path, script: Path, out: Path, slate_s: float = 1.5, voice: str | None = "Daniel",
             title_s: float = 1.2, end_s: float = 1.2) -> dict:
    import cv2
    meta = json.loads(Path(video).with_suffix(".json").read_text())
    rows = [json.loads(x) for x in Path(script).read_text().splitlines() if x.strip()]
    cl = clips_of(rows, meta["lines"])
    cap = cv2.VideoCapture(str(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    raw = read_audio(video)
    cut, snap = say("Cut!", voice), clap()
    ns, nt, ne = round(slate_s * fps), round(title_s * fps), round(end_s * fps)
    n_clap = max(1, ns - round(0.30 * fps))                       # the slate frame on which the sticks close
    tracks, plan = [], []
    tracks.append(np.zeros(int(nt / fps * SR), np.float32))
    plan.append(("card", card(size, [("BLOOPER REEL", 110, True)]), nt))
    for k, c in enumerate(cl):
        a = np.zeros(int(ns / fps * SR), np.float32)
        if k:
            put(a, cut, 0.04)
        put(a, snap, n_clap / fps)
        tracks.append(a)
        plan.append(("slate", (k + 1, c), ns))
        f0, f1 = round(c["t0"] * fps), round(c["t1"] * fps)
        seg = raw[int(f0 / fps * SR): int(f1 / fps * SR)]
        tracks.append(np.pad(seg, (0, max(0, int((f1 - f0) / fps * SR) - len(seg)))))
        plan.append(("clip", (f0, f1), f1 - f0))
    a = np.zeros(int(ne / fps * SR), np.float32)
    put(a, cut, 0.04)
    tracks.append(a)
    plan.append(("card", card(size, [("That's a wrap.", 96, True)]), ne))

    def frames():
        pos = 0
        for kind, what, n in plan:
            if kind == "card":
                for _ in range(n):
                    yield what
            elif kind == "slate":
                take, c = what
                op = slate(size, take, "", "", False, True)
                shut = slate(size, take, "", "", False, False)
                for j in range(n):
                    yield op if j < n_clap else shut
            else:
                f0, f1 = what
                if pos > f0:
                    raise SystemExit("clips overlap in the raw video")
                while pos < f0:
                    cap.grab()
                    pos += 1
                last = None
                for _ in range(f1 - f0):
                    ok, fr = cap.read()
                    pos += 1
                    last = fr[..., ::-1] if ok else last
                    if last is None:
                        raise SystemExit("the raw video ended early")
                    yield last

    with tempfile.TemporaryDirectory() as td:
        wav = write_wav(Path(td) / "reel.wav", np.concatenate(tracks))
        C.write_video(out, frames(), fps=fps, audio=wav, title="Blooper reel", crf=19,
                      extra_meta={"scripted_clips": sum(c["scripted"] for c in cl), "clips": len(cl)})
    cap.release()
    info = {"video": Path(out).name, "ai_generated": True, "label": NOTICE, "seconds": round(C.ffprobe_duration(out), 2),
            "clips": [{k: c[k] for k in ("clip", "title", "scripted", "words")} for c in cl]}
    Path(out).with_suffix(".json").write_text(json.dumps(info, indent=1))
    return info


# --------------------------------------------------------------------------- verdict


def scarf_layer(side: int, box, colour=(92, 108, 130), ss: int = 2):
    """An RGBA layer (side x side) with a thick ribbed knit scarf wound round the neck of the face
    box (x, y, w, h): three rolls that follow the jaw, each shaded like a tube with ribs along it,
    one long ribbed end down the front, and a soft shadow underneath."""
    from PIL import Image, ImageDraw, ImageFilter
    x, y, w, h = (float(v) * ss for v in box[:4])
    S = side * ss
    lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    cx, chin = x + w / 2, y + h - 0.09 * w                        # the detector's box ends a little under the chin
    fs = np.linspace(-1.0, 1.0, 61)

    def shade(k: float) -> tuple:
        return tuple(int(max(0, min(255, v * k))) for v in colour)

    def curve(q: float) -> np.ndarray:                            # q = 0 under the jaw ... 1 the scarf's lower edge
        top = chin + 0.03 * w - 0.27 * w * np.abs(fs) ** 2.2
        bot = chin + 0.50 * w - 0.58 * w * np.abs(fs) ** 2.0
        return np.stack([cx + fs * (0.45 + 0.23 * q) * w, (1 - q) * top + q * bot], 1)

    def band(P: np.ndarray, hw: np.ndarray, ribs: int, flat: float = 0.0) -> None:
        """A knitted band along the centre line P with half-width hw per point: ribs run along it,
        bright in the middle and dark at the edges (a rolled tube); `flat` lessens the roll."""
        T = np.gradient(P, axis=0)
        N = np.stack([-T[:, 1], T[:, 0]], 1)
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
        ts = np.linspace(-1.0, 1.0, ribs)
        lw = int(2 * hw.max() / (ribs - 1) * 1.4) + 1
        for j in np.argsort(-np.abs(ts)):                         # edges first, the middle on top
            t = ts[j]
            k = 0.40 + 0.78 * math.cos(t * math.pi / 2) ** 0.9
            k = flat * 0.95 + (1 - flat) * k
            Q = P + (t * hw)[:, None] * N
            d.line([tuple(q) for q in Q], fill=(*shade(k * (0.90 if j % 2 else 1.0)), 255), width=lw, joint="curve")
        for t in (ts[:-1] + ts[1:]) / 2:                          # the grooves between the ribs
            Q = P + (t * hw)[:, None] * N
            d.line([tuple(q) for q in Q], fill=(*shade(0.36), 120), width=max(1, int(lw * 0.2)), joint="curve")

    taper = 1 - 0.5 * np.abs(fs) ** 3                             # the rolls narrow where they go behind the neck
    end = np.stack([np.linspace(cx - 0.10 * w, cx - 0.17 * w, 14), np.linspace(chin + 0.30 * w, S + 0.12 * w, 14)], 1)
    band(end, np.full(14, 0.19 * w), 11, flat=0.5)                # the long end, behind the rolls
    band(curve(0.92), 0.135 * w * taper, 9)                       # (the owner's pick of 15 Dec: bold ribs, rolls that follow the jaw)
    band(curve(0.52), 0.135 * w * taper, 9)
    band(curve(0.13), 0.120 * w * taper, 9)
    alpha = lay.getchannel("A")
    sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    sh.putalpha(alpha.filter(ImageFilter.GaussianBlur(0.035 * w)).point(lambda v: int(v * 0.5)))
    out = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    out.paste(sh, (0, int(0.03 * w)), sh)
    out = Image.alpha_composite(out, lay.filter(ImageFilter.GaussianBlur(0.35 * ss)))
    return out.resize((side, side), Image.LANCZOS)


_CUT: dict = {}


def cutout(path: Path):
    """A picture on a plain white ground as RGBA with the ground made transparent (a flood fill
    from the borders, so white inside the figure stays)."""
    import cv2
    from PIL import Image
    key = str(path)
    if key not in _CUT:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        white = np.pad((rgb.min(2) > 236).astype(np.uint8), 2, constant_values=1)
        n, lab = cv2.connectedComponents(white, connectivity=4)
        ground = (lab == lab[0, 0])[2:-2, 2:-2]
        alpha = cv2.GaussianBlur(cv2.erode((~ground).astype(np.uint8) * 255, np.ones((3, 3), np.uint8)), (0, 0), 0.7)
        _CUT[key] = Image.fromarray(np.dstack([rgb, alpha]), "RGBA")
    return _CUT[key]


def rat_layer(side: int, box, t: float = 0.0, ss: int = 2, image: Path | None = None):
    """An RGBA layer with a small rat on the shoulder beside the face box; it bobs a little. With
    `image` (a picture on white, supplied by the owner, kept private), that picture cut out and
    turned to look at the person; else our own drawing: a blue-grey cartoon rat in a chef's hat
    with a wooden spoon."""
    from PIL import Image, ImageDraw
    if image is not None:
        x, y, w, h = (float(v) for v in box[:4])
        pic = cutout(Path(image)).transpose(Image.FLIP_LEFT_RIGHT)
        hh = int(0.70 * w)
        pic = pic.resize((max(1, int(pic.width * hh / pic.height)), hh), Image.LANCZOS)
        lay = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        bob = 0.012 * w * math.sin(2 * math.pi * 0.9 * t)
        lay.paste(pic, (int(x + w / 2 + 0.80 * w - pic.width / 2), int(y + h - 0.02 * w - hh + bob)), pic)
        return lay
    x, y, w, h = (float(v) * ss for v in box[:4])
    S = side * ss
    lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    u = 0.30 * w                                                    # the rat's unit: about its head width
    bx = x + w / 2 + 0.74 * w                                       # on the shoulder at the right of the picture
    by = y + h - 0.06 * w + 0.02 * u * math.sin(2 * math.pi * 0.9 * t)
    grey, belly, pink, ink = (92, 132, 170), (178, 204, 226), (240, 170, 178), (26, 26, 32)
    wood = (196, 150, 84)

    def ell(cx_, cy_, rx, ry, fill, outline=None, width=0):
        d.ellipse((cx_ - rx, cy_ - ry, cx_ + rx, cy_ + ry), fill=(*fill, 255), outline=(*outline, 255) if outline else None, width=width)

    lw = max(2, int(0.035 * u))
    d.arc((bx + 0.15 * u, by - 0.95 * u, bx + 1.25 * u, by + 0.15 * u), 300, 90, fill=(*pink, 255), width=max(3, int(0.09 * u)))   # the tail
    ell(bx, by - 0.62 * u, 0.56 * u, 0.66 * u, grey, ink, lw)                                    # body
    ell(bx - 0.08 * u, by - 0.52 * u, 0.33 * u, 0.44 * u, belly)
    for sx in (-1, 1):                                                                            # feet, and the other hand
        ell(bx + sx * 0.30 * u - 0.06 * u, by - 0.03 * u, 0.20 * u, 0.09 * u, pink, ink, lw)
    ell(bx - 0.38 * u, by - 0.66 * u, 0.11 * u, 0.08 * u, pink, ink, lw)
    sx_, sy_ = bx + 0.62 * u, by - 0.78 * u                                                       # a wooden spoon, held up
    d.line((sx_, sy_, sx_ + 0.20 * u, sy_ - 1.15 * u), fill=(*wood, 255), width=max(3, int(0.09 * u)))
    ell(sx_ + 0.25 * u, sy_ - 1.42 * u, 0.20 * u, 0.30 * u, wood, ink, lw)
    ell(sx_ + 0.02 * u, sy_ - 0.02 * u, 0.12 * u, 0.09 * u, pink, ink, lw)
    hx, hy = bx - 0.14 * u, by - 1.52 * u                                                         # the head, turned to the person
    for sx in (-0.52, 0.50):                                                                      # ears
        ell(hx + sx * u, hy - 0.36 * u, 0.30 * u, 0.32 * u, grey, ink, lw)
        ell(hx + sx * u, hy - 0.36 * u, 0.18 * u, 0.20 * u, pink)
    ell(hx, hy, 0.52 * u, 0.44 * u, grey, ink, lw)
    ell(hx - 0.40 * u, hy + 0.14 * u, 0.30 * u, 0.20 * u, belly, ink, lw)                         # snout
    ell(hx - 0.68 * u, hy + 0.10 * u, 0.075 * u, 0.065 * u, pink, ink, lw)                        # nose
    for sx, sy in ((-0.20, -0.10), (0.12, -0.12)):                                                # eyes
        ell(hx + sx * u, hy + sy * u, 0.075 * u, 0.10 * u, ink)
        ell(hx + sx * u - 0.02 * u, hy + sy * u - 0.035 * u, 0.025 * u, 0.03 * u, (255, 255, 255))
    for dy in (-0.05, 0.05, 0.14):                                                                # whiskers
        d.line((hx - 0.52 * u, hy + 0.16 * u, hx - 1.02 * u, hy + (0.16 + 2.2 * dy) * u), fill=(*ink, 220), width=max(1, int(0.02 * u)))
    d.arc((hx - 0.55 * u, hy + 0.08 * u, hx - 0.20 * u, hy + 0.34 * u), 20, 110, fill=(*ink, 255), width=lw)   # a smile
    for ox in (-0.26, 0.0, 0.26):                                                                 # the toque: a puffy top on a band
        ell(hx + ox * u, hy - 0.86 * u - (0.06 * u if ox == 0 else 0), 0.24 * u, 0.24 * u, (250, 250, 250), ink, lw)
    d.rounded_rectangle((hx - 0.36 * u, hy - 0.74 * u, hx + 0.36 * u, hy - 0.40 * u), radius=int(0.05 * u), fill=(250, 250, 250, 255), outline=(*ink, 255), width=lw)
    return lay.resize((side, side), Image.LANCZOS)


def sentences(text: str, dur: float, lead: float = 0.1, tail: float = 0.25) -> list[tuple[float, float, str]]:
    """Caption times: each sentence gets a share of the speech in proportion to its letters."""
    import re
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    tot = sum(len(p) for p in parts) or 1
    out, t = [], lead
    for p in parts:
        d_ = (dur - lead - tail) * len(p) / tot
        out.append((t, t + d_, p))
        t += d_
    return out


def hand_font(size: int):
    from PIL import ImageFont
    for p in HAND_FONTS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return C.font(size, True, "serif")


def verdict(clip: Path, wav: Path, text: str, out: Path, name: str = "Watson-GPT", joke: str | None = None,
            grade: str = "5", student: str = "Brady", hold_s: float = 1.2, scarf: bool = True,
            write_at: float | None = None, rat: bool = True, rat_image: Path | None = None) -> dict:
    """The clip on the left with the scarf, a grading book on the right in which the grade is
    written during the last sentence, the words as captions, and the joke notice on top."""
    import cv2
    from PIL import Image, ImageDraw
    from talk import lipsync as L
    cap = cv2.VideoCapture(str(clip))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f[..., ::-1].copy())
    cap.release()
    if not fr:
        raise SystemExit(f"no frames in {clip}")
    dur = len(read_audio(wav)) / SR
    n_speech = min(len(fr), int(math.ceil(dur * fps)))
    fr = fr[:n_speech]
    side0 = min(fr[0].shape[:2])
    det = L.Yunet()
    track = L.smooth_track([det.detect(f) for f in fr], half=4) if (scarf or rat) else None
    W, H, T = 1920, 1080, 860
    tx, ty = 120, 150
    k = T / side0
    caps = sentences(text, dur)
    t_write = write_at if write_at is not None else caps[-1][0] + 0.35 * (caps[-1][1] - caps[-1][0])
    joke = joke or ("OF COURSE THIS IS A JOKE: a scripted line in an AI-generated voice and face of Prof. Watson, made with his permission")
    # the fixed parts
    base = Image.new("RGB", (W, H), BG)
    banner(base, joke, 64)
    d = ImageDraw.Draw(base)
    px, py, pw, ph = 1070, 170, 730, 760                           # the grading book
    d.rounded_rectangle((px + 8, py + 10, px + pw + 8, py + ph + 10), radius=18, fill=(8, 8, 10))
    d.rounded_rectangle((px, py, px + pw, py + ph), radius=18, fill=(250, 246, 232))
    for j in range(9):
        yy = py + 190 + j * 62
        d.line((px + 30, yy, px + pw - 30, yy), fill=(170, 196, 226), width=2)
    d.line((px + 110, py + 130, px + 110, py + ph - 30), fill=(226, 120, 120), width=2)
    d.text((px + 40, py + 34), "Grading book", font=C.font(52, True, "serif"), fill=(40, 36, 30))
    d.text((px + 42, py + 100), "CS156 · Final Pipeline", font=C.font(28, False, "serif"), fill=(110, 100, 90))
    hf = hand_font(54)
    d.text((px + 130, py + 190 + 62 - 8), student, font=hf, fill=(30, 52, 130), anchor="ls")
    d.text((px + 130, py + 190 + 2 * 62 - 8), "many models, lots of perspective", font=hand_font(34), fill=(30, 52, 130), anchor="ls")
    base_np = np.asarray(base, np.uint8)
    mask = Image.new("L", (T, T), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, T - 1, T - 1), radius=22, fill=255)
    label = C.font(30, True, "sans")
    gf = hand_font(330)
    gx, gy = px + pw - 190, py + 190 + 5 * 62

    def frames():
        total = len(fr) + round(hold_s * fps)
        for i in range(total):
            j = min(i, len(fr) - 1)
            t = i / fps
            f = fr[j]
            h0, w0 = f.shape[:2]
            f = f[(h0 - side0) // 2:(h0 - side0) // 2 + side0, (w0 - side0) // 2:(w0 - side0) // 2 + side0]
            tile = Image.fromarray(cv2.resize(f, (T, T), interpolation=cv2.INTER_CUBIC))
            if scarf:
                sl = scarf_layer(T, track[j] * k)
                tile.paste(sl, (0, 0), sl)
            if rat:
                rl = rat_layer(T, track[j] * k, t, image=rat_image)
                tile.paste(rl, (0, 0), rl)
            td = ImageDraw.Draw(tile, "RGBA")                      # the name, top left, clear of the scarf
            nw = int(td.textlength(name, font=label)) + 36
            td.rounded_rectangle((18, 18, 18 + nw, 70), radius=12, fill=(0, 0, 0, 150))
            td.text((18 + nw / 2, 44), name, font=label, fill=(255, 255, 255, 255), anchor="mm")
            img = Image.fromarray(base_np)
            img.paste(tile, (tx, ty), mask)
            dd = ImageDraw.Draw(img, "RGBA")
            if t >= t_write:                                       # the grade is written, then circled
                a = min(1.0, (t - t_write) / 0.35)
                g = Image.new("RGBA", (420, 420), (0, 0, 0, 0))
                ImageDraw.Draw(g).text((210, 210), grade, font=gf, fill=(30, 52, 130, int(255 * a)), anchor="mm")
                img.paste(g, (gx - 210, gy - 210), g)
                b = min(1.0, max(0.0, (t - t_write - 0.35) / 0.5))
                if b > 0:
                    dd.arc((gx - 170, gy - 190, gx + 170, gy + 190), -100, -100 + int(372 * b), fill=(200, 40, 40, 255), width=9)
            for a0, a1, s_ in caps:
                if a0 <= t < a1 or (s_ is caps[-1][2] and t >= a1):
                    dd.text((W / 2, H - 38), s_, font=fit_font(dd, s_, W - 160, 40, True), fill=(255, 255, 255, 255), anchor="mm")
                    break
            yield np.asarray(img, np.uint8)

    C.write_video(out, frames(), fps=fps, audio=wav, title="A joke: the verdict", crf=18,
                  comment="AI-generated voice and face of Prof. Watson saying a scripted line, as a joke. Not a real recording and not his opinion.")
    info = {"video": Path(out).name, "ai_generated": True, "joke": True, "label": joke, "text": text,
            "seconds": round(C.ffprobe_duration(out), 2), "grade_written_at_s": round(t_write, 2)}
    Path(out).with_suffix(".json").write_text(json.dumps(info, indent=1))
    return info


# --------------------------------------------------------------------------- our own face alone


def own_face(strip: Path, meta: Path, wav_dir: Path, lines: list[int], out: Path, side: int = 800, gap_s: float = 0.35) -> dict:
    """Our own 96 px talking face on its own, large, while the person speaks: the same face track as
    the strip tile of the assembled video (without its connection effects), with those lines' sound."""
    import cv2
    from PIL import Image, ImageDraw
    from talk import assemble as A
    tr = A.StripTrack(strip)
    L_ = {int(x["i"]): x for x in json.loads(Path(meta).read_text())["lines"]}
    person = L_[lines[0]]["speaker"]
    if any(L_[i]["speaker"] != person for i in lines) or getattr(tr, "person", person) != person:
        raise SystemExit("the lines and the face track must belong to one person")
    fps, H0, F0 = tr.fps, 44, 48
    name = {"watson": "Watson-GPT", "brady": "Brady-GPT"}[person]
    base = Image.new("RGB", (side, H0 + side + F0), BG)
    banner(base, "AI-generated voice and face, made with permission", H0)
    ImageDraw.Draw(base).text((side / 2, H0 + side + F0 / 2), f"{name} · ours · 96 px PCA", font=C.font(24, True, "sans"), fill=(235, 235, 235), anchor="mm")
    base_np = np.asarray(base, np.uint8)
    segs, audio, speech = [], [], 0.0
    for i in lines:
        x = read_audio(next(Path(wav_dir).glob(f"AIGEN_line_{i:03d}_{person}.wav")))
        n = int(math.ceil((len(x) / SR + gap_s) * fps))
        speech += len(x) / SR
        audio.append(np.pad(x, (0, max(0, round(n / fps * SR) - len(x)))))
        segs.append((float(L_[i]["start_s"]), n))

    def frames():
        for t0, n in segs:
            for j in range(n):
                fr = base_np.copy()
                fr[H0:H0 + side] = cv2.resize(tr.frame(t0 + j / fps)[1], (side, side), interpolation=cv2.INTER_CUBIC)
                yield fr

    with tempfile.TemporaryDirectory() as td:
        wav = write_wav(Path(td) / "a.wav", np.concatenate(audio))
        C.write_video(out, frames(), fps=fps, audio=wav, title=f"{name}: our 96 px PCA talking face", crf=18)
    info = {"video": Path(out).name, "ai_generated": True, "person": person, "lines": lines, "speech_s": round(speech, 1), "seconds": round(C.ffprobe_duration(out), 2)}
    Path(out).with_suffix(".json").write_text(json.dumps(info, indent=1))
    return info


# --------------------------------------------------------------------------- command line


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bloopers")
    b.add_argument("--video", type=Path, required=True, help="talk.assemble's video of the blooper script (its .json beside it)")
    b.add_argument("--script", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--slate-s", type=float, default=1.5)
    b.add_argument("--voice", default="Daniel", help="the system voice that says Cut! ('' for none)")
    v = sub.add_parser("verdict")
    v.add_argument("--clip", type=Path, required=True)
    v.add_argument("--wav", type=Path, required=True)
    v.add_argument("--text", required=True, help="the words, in plain spelling (the captions)")
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--name", default="Watson-GPT")
    v.add_argument("--grade", default="5")
    v.add_argument("--no-scarf", action="store_true")
    v.add_argument("--no-rat", action="store_true", help="leave out the cartoon rat on the shoulder")
    v.add_argument("--rat-image", type=Path, default=None, help="a picture on white to use for the rat (kept under private/); default: our own drawing")
    v.add_argument("--write-at", type=float, default=None, help="seconds: when the grade is written (default: in the last sentence)")
    o_ = sub.add_parser("own-face")
    o_.add_argument("--strip", type=Path, required=True, help="talk.stage_a2f strip's track of one person")
    o_.add_argument("--meta", type=Path, required=True, help="the assembled video's .json (line times)")
    o_.add_argument("--wav-dir", type=Path, required=True)
    o_.add_argument("--lines", required=True, help="e.g. 27,11")
    o_.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    C.threads(2)
    for o in (a.out,):
        if "private" not in Path(o).resolve().parts:
            raise SystemExit("write these under pipeline3/private/ (they show real people's cloned faces)")
    if a.cmd == "own-face":
        info = own_face(a.strip, a.meta, a.wav_dir, [int(x) for x in a.lines.split(",")], a.out)
    elif a.cmd == "bloopers":
        info = bloopers(a.video, a.script, a.out, a.slate_s, a.voice or None)
    else:
        info = verdict(a.clip, a.wav, a.text, a.out, name=a.name, grade=a.grade, scarf=not a.no_scarf, write_at=a.write_at, rat=not a.no_rat, rat_image=a.rat_image)
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
