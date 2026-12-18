"""C. The composed debate video: a made-up online classroom in which the two debaters are tiles
and the "other students" are AI models.

    ../.venv/bin/python -m talk.assemble --script SCRIPT.jsonl --wav-dir DIR \\
        --faces brady=DIR_OR_FILE --faces watson=DIR_OR_FILE [--idle brady=FILE ...] \\
        [--config CONFIG.json] [--topic "..."] [--hand 12.5:3] [--react 8:heart] \\
        --out private/talk/video/X.mp4

The frame (1280 x 720, 24 fps; positions are fractions of the frame in `Layout`, so they can be
moved in a config without touching code):
  * top bar: a made-up session title and the class timer.
  * the strip of small participant tiles (5:4, as in the class recordings), filled with AI
    "students" (Claude, ChatGPT, Gemini, ...): each a plain original avatar (a coloured disc with
    initials; no logo artwork). An image at private/talk/assets/students/<name>.png replaces the
    disc. Now and then a strip tile shows a reaction or a raised hand; none of them speaks.
  * the disclosure banner under the strip, for the whole duration, never covered.
  * bottom left, where a poll sits in class: the debate topic and the running captions.
  * the two debaters stacked to its right (Brady-GPT on top): the face, a signal icon top left,
    the name label, a ring around the active speaker, the raised-hand badge on the student.
  * far right: chat (short, harmless scripted lines from the AI students) and reactions.
Everything is drawn here with shapes and DejaVu Sans (an open font); no interface pixels are
copied and no product logo is drawn.

The gag, on by default: each debater tile has a connection level (signal bars 0-3; brady 2
orange, watson 1 red) and matching effects, drawn once from the seed: a lower frame rate (frames
held), short freezes, block artefacts, a little extra blur and a "connection unstable" toast. The
audio is never touched. Below 2 bars freezes may fall in the person's own lines; at 2 they avoid
them so the lips stay watchable. Level 3 means no effects.

Audio: the per-line WAVs (voices/tts.py `speak`: AIGEN_line_<iii>_<person>.wav) in script order
with `gap_s` between lines, after the audible two-beep AI marker, at 48 kHz. Each line's face
clip starts with its line; a shorter clip holds its last frame, a longer one is cut. Outside its
own lines a tile shows the person's idle clip, played back and forth.

Face sources (`--faces person=PATH`): a directory with per-line clips named *line_<iii>* (.npz
frames from talk.generate, .mp4 with an optional .json `face_rect`, or an image) and optionally
*idle*; or one file for every line (a placeholder).

Labelling: the banner is in every frame; the MP4's title, comment and description say the same;
a sidecar .json records the timeline, the settings and the seed; `verify` reads the file back.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import common as C

BANNER = ("AI-generated: synthetic voices and faces of Brady and Prof. Watson, "
          "made with their permission")
BANNER_BG = (255, 200, 61)
BANNER_FG = (20, 20, 20)
BG = (17, 19, 23)
BAR = (27, 30, 36)
PANEL = (35, 38, 45)
TILE_BG = (42, 45, 52)
RING = (64, 196, 255)
DIM = (160, 164, 172)
LEVEL_COLOUR = {3: (52, 199, 89), 2: (255, 149, 0), 1: (255, 59, 48), 0: (140, 140, 140)}
REACTIONS = {"heart": ((235, 64, 82), "♥", (255, 255, 255)),
             "smile": ((255, 204, 51), "☺", (60, 40, 0)),
             "laugh": ((255, 204, 51), "☻", (60, 40, 0)),
             "star": ((150, 90, 230), "★", (255, 255, 255)),
             "check": ((46, 170, 90), "✔", (255, 255, 255)),
             "plus1": ((52, 120, 246), "+1", (255, 255, 255)),
             "question": ((90, 100, 120), "?", (255, 255, 255)),
             "wow": ((255, 149, 0), "!", (255, 255, 255))}
STUDENTS = ("ChatGPT", "Claude", "OLMo", "Gemini", "Grok", "Ollama", "Qwen", "DeepSeek", "Phi", "Mistral")
AVATAR_COLOURS = ((196, 112, 80), (84, 150, 112), (88, 124, 214), (120, 96, 190), (96, 84, 170),
                  (214, 132, 56), (64, 112, 190), (96, 96, 104), (200, 84, 120), (60, 150, 160),
                  (170, 150, 60), (140, 90, 70))
CHAT_POOL = ("+1", "interesting", "good point", "can you say more?", "agreed", "hmm",
             "nice", "what about the test set?", "hi all", "following", "fair", "true")
ASSETS = C.OUT / "assets" / "students"


@dataclass
class Layout:
    """Boxes as fractions of the frame: (x, y, w, h)."""
    size: tuple = (1280, 720)
    topbar: tuple = (0.0, 0.0, 1.0, 0.058)
    strip: tuple = (0.012, 0.068, 0.976, 0.118)       # one row of student tiles, centred
    strip_aspect: float = 1.25                        # tile width / height, as in the recordings
    strip_gap: float = 0.006
    banner: tuple = (0.0, 0.196, 1.0, 0.036)
    panel: tuple = (0.012, 0.245, 0.49, 0.742)        # topic and captions (where a poll sits)
    debaters: dict = field(default_factory=lambda: {"brady": (0.514, 0.245, 0.255, 0.364),
                                                    "watson": (0.514, 0.623, 0.255, 0.364)})
    chat: tuple = (0.781, 0.245, 0.207, 0.742)

    @property
    def W(self) -> int:
        return int(self.size[0])

    @property
    def H(self) -> int:
        return int(self.size[1])

    def px(self, box, even: bool = False) -> tuple[int, int, int, int]:
        x, y, w, h = (int(round(v * s)) for v, s in zip(box, (self.W, self.H, self.W, self.H), strict=True))
        if even:
            w, h = w - w % 2, h - h % 2
        return x, y, w, h

    def student_boxes(self, n: int) -> list[tuple[int, int, int, int]]:
        return strip_boxes(self, n)


@dataclass
class Speaker:
    name: str = ""                     # label on the tile
    signal: int = 2                    # bars lit, 0-3 (3 = no effects)
    fps: float = 0.0                   # 0: from the level (3: 24, 2: 12, 1: 8, 0: 4)
    blur: float = -1.0                 # Gaussian sigma per 240 px of tile; < 0: from the level
    freeze_per_min: float = -1.0       # < 0: from the level
    freeze_s: tuple = (0.35, 0.9)
    freeze_in_own_lines: bool | None = None   # None: only below 2 bars
    blocks_per_min: float = -1.0
    block_frames: tuple = (3, 8)
    toasts: int = -1                   # "connection unstable" toasts; < 0: from the level
    interp: str = "cubic"              # upscaling of the face inside the tile

    def resolved(self) -> Speaker:
        lv = max(0, min(3, int(self.signal)))
        d = {3: (24.0, 0.0, 0.0, 0.0, 0), 2: (12.0, 0.6, 1.0, 1.5, 0), 1: (8.0, 1.1, 3.0, 4.0, 2),
             0: (4.0, 1.8, 5.0, 6.0, 3)}[lv]
        return Speaker(self.name, lv, self.fps or d[0], d[1] if self.blur < 0 else self.blur,
                       d[2] if self.freeze_per_min < 0 else self.freeze_per_min, tuple(self.freeze_s),
                       (lv < 2) if self.freeze_in_own_lines is None else self.freeze_in_own_lines,
                       d[3] if self.blocks_per_min < 0 else self.blocks_per_min, tuple(self.block_frames),
                       d[4] if self.toasts < 0 else self.toasts, self.interp)


@dataclass
class Config:
    style: str = "classroom"                    # "classroom" (the class interface) or "call"
    title: str = "CS156 Session 27 - Wizards and Magic: the Debate"
    banner: str = BANNER
    topic_title: str = "Is machine learning just magic, and are we the wizards?"
    topic_lines: tuple = ()
    strip_warn: tuple = ("Grok", "Ollama")     # classroom: a poor-connection triangle after these
    strip_red: tuple = ()                         # classroom: these name bars in red
    meters: tuple = (0, 0, 1)                     # classroom: the three meters' starting counts
    countdown_s: float = 347.0                    # classroom: the countdown pill starts here
    topics_at: list = field(default_factory=list)  # [{"line": i or "t": s, "title": ...}]: poll per segment
    auto_signals_per_line: float = 0.5            # classroom: seeded class signals, on average per line
    auto_meters_per_line: float = 0.3             # classroom: seeded agree / disagree / unsure ticks
    idle_segments: dict = field(default_factory=dict)   # {person: [idle clip per topic segment]}
    idle_cycle: bool = False                      # idle clips are seamless loops: play round and round
    idle_periods: dict = field(default_factory=dict)    # {person: [loop period per segment]} (from the plan)
    strip_ours: dict = field(default_factory=dict)  # classroom: {person: stage_a2f strip track}: the first
                                                  # strip tiles show our own face (professor first)
    strip_tag: str = "ours · 96 px PCA"           # classroom: small line over the name on those tiles
    strip_signal: bool = True                     # classroom: the connection bars on those strip tiles too
    main_tag: str = "pretrained lip-sync"         # classroom: small line over the name on the big tiles
    hands_file: str = ""                          # hand-token output: raises per professor turn
    student: str = "brady"                       # the raised-hand badge goes on this tile
    students: tuple = STUDENTS
    student_assets: str = str(ASSETS)
    participants: int = 0                        # 0: debaters + students
    speakers: dict = field(default_factory=lambda: {
        "brady": asdict(Speaker("Brady-GPT", 2)), "watson": asdict(Speaker("Watson-GPT", 1))})
    layout: dict = field(default_factory=dict)   # overrides of Layout fields
    gap_s: float = 0.6
    lead_s: float = 0.4
    tail_s: float = 1.2
    marker: bool = True                          # the two-beep AI marker at the start
    hand_lead_s: float = 1.6                     # a line marked "hand": badge this long before it
    hands: list = field(default_factory=list)    # [{"t": s, "dur": s}] on the student's tile
    reactions: list = field(default_factory=list)   # [{"t": s, "kind": "heart"}]
    chat: list = field(default_factory=list)     # [{"t": s, "who": "Claude", "text": "..."}]
    chat_auto: bool = True                       # seeded harmless lines when `chat` is empty
    strip_events_per_min: float = 3.0            # reactions / raised hands on student tiles
    seed: int = 0
    fps: int = C.FPS
    sr: int = 48000
    crf: int = 20

    @staticmethod
    def load(path: Path | None) -> Config:
        c = Config()
        if path:
            for k, v in json.loads(Path(path).read_text()).items():
                if k == "speakers":
                    for p, s in v.items():
                        c.speakers[p] = {**c.speakers.get(p, asdict(Speaker(p))), **s}
                elif hasattr(c, k):
                    setattr(c, k, tuple(v) if isinstance(getattr(c, k), tuple) else v)
                else:
                    raise SystemExit(f"config: unknown key {k!r}")
        return c

    def speaker(self, p: str) -> Speaker:
        d = dict(self.speakers.get(p, {}))
        d.setdefault("name", p.capitalize() + "-GPT")
        return Speaker(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}).resolved()

    def lay(self):
        if self.style == "classroom":
            from .classroom import ClassLayout
            L = ClassLayout()
            L.ours_tiles = len(self.strip_ours or {})
        elif self.style == "call":
            L = Layout()
        else:
            raise SystemExit(f"unknown style {self.style!r}: classroom or call")
        for k, v in self.layout.items():
            if not hasattr(L, k):
                raise SystemExit(f"layout: unknown key {k!r}")
            setattr(L, k, tuple(v) if isinstance(v, list) else v)
        return L


# --------------------------------------------------------------------------- inputs


def read_script(path: Path) -> list[dict]:
    """Lines in order: {i, speaker, text, ...optional react / hand / face}. Speaker names as in
    voices/tts.py (brady, watson, brady-gpt, prof, ...)."""
    alias = {"brady": "brady", "brady-gpt": "brady", "brady_gpt": "brady", "student": "brady",
             "watson": "watson", "watson-gpt": "watson", "watson_gpt": "watson", "prof": "watson",
             "professor": "watson"}
    out = []
    for k, ln in enumerate(Path(path).read_text().splitlines()):
        if not ln.strip():
            continue
        r = json.loads(ln)
        sp = alias.get(str(r.get("speaker", "")).strip().lower())
        if sp is None:
            raise SystemExit(f"script line {k + 1}: unknown speaker {r.get('speaker')!r}")
        out.append({**r, "i": len(out), "speaker": sp, "text": " ".join(str(r.get("text", "")).split())})
    if not out:
        raise SystemExit("empty script")
    return out


def find_line_wavs(lines: list[dict], wav_dir: Path | None, per_line: dict[int, Path],
                   per_person: dict[str, Path]) -> list[Path]:
    out = []
    for ln in lines:
        i, p = ln["i"], ln["speaker"]
        if i in per_line:
            out.append(Path(per_line[i]))
            continue
        hit = sorted(Path(wav_dir).glob(f"*line_{i:03d}_{p}*.wav")) if wav_dir else []
        if hit:
            out.append(hit[0])
        elif p in per_person:
            out.append(Path(per_person[p]))
        else:
            raise SystemExit(f"no WAV for line {i} ({p}): give --wav-dir, --wav {i}=PATH or --wav-person {p}=PATH")
    return out


PREVIEW_TAGS = ("_preview", "_px", "_lanczos", "_still")   # labelled previews: never a tile source


def _pick(d: Path, pattern: str) -> Path | None:
    for ext in (".npz", ".mp4", ".mov", ".mkv", ".png", ".jpg"):
        hit = sorted(p for p in d.glob(f"{pattern}{ext}") if not any(t in p.stem for t in PREVIEW_TAGS))
        if hit:
            return hit[0]
    return None


def face_sources(lines: list[dict], faces: dict[str, Path], idle: dict[str, Path],
                 people: tuple[str, ...]) -> tuple[dict, dict]:
    """(line i -> clip path or None, person -> idle clip path)."""
    per_line, idle_out = {}, {}
    for p in people:
        src = faces.get(p)
        if p in idle:
            idle_out[p] = Path(idle[p])
        elif src and Path(src).is_dir():
            idle_out[p] = _pick(Path(src), f"*idle*{p}*") or _pick(Path(src), "*idle*") or _pick(Path(src), f"*{p}*")
        elif src:
            idle_out[p] = Path(src)
        if idle_out.get(p) is None:
            raise SystemExit(f"no face source for {p}: give --faces {p}=DIR_OR_FILE")
    for ln in lines:
        p, i = ln["speaker"], ln["i"]
        src = faces.get(p)
        if ln.get("face"):
            per_line[i] = Path(ln["face"])
        elif src and Path(src).is_dir():
            per_line[i] = _pick(Path(src), f"*line_{i:03d}*")
        else:
            per_line[i] = Path(src) if src else None
    return per_line, idle_out


# --------------------------------------------------------------------------- timeline


def build_audio(wavs: list[Path], cfg: Config) -> tuple[np.ndarray, list[tuple[float, float]], float]:
    """The clean track at cfg.sr and each line's (start, end) in seconds."""
    from voices import audio as VA
    xs = []
    for w in wavs:
        x, s = VA.read_wav(w)
        xs.append(VA.resample(x, s, cfg.sr))
    marker = VA.tone_marker(cfg.sr) if cfg.marker else None
    track, spans = VA.combine(xs, cfg.sr, cfg.gap_s, marker=marker, lead_s=cfg.lead_s, tail_s=cfg.tail_s)
    return track, [(s["start_s"], s["end_s"]) for s in spans], len(track) / cfg.sr


def wrap(text: str, fnt, width: int) -> list[str]:
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if fnt.getlength(t) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def effect_events(cfg: Config, sp: Speaker, own: list[tuple[float, float]], total: float,
                  rng: np.random.Generator, tw: int, th: int) -> dict:
    """Freezes, block artefacts and toasts for one tile, drawn once from the seed."""
    def times(rate_per_min: float) -> np.ndarray:
        n = rng.poisson(rate_per_min * total / 60.0) if rate_per_min > 0 else 0
        return np.sort(rng.uniform(0.8, max(0.9, total - 0.8), n))

    def in_own(t0: float, t1: float) -> bool:
        return any(t0 < e and t1 > s for s, e in own)

    freezes = []
    for t in times(sp.freeze_per_min):
        d = float(rng.uniform(*sp.freeze_s))
        if (not sp.freeze_in_own_lines and in_own(t, t + d)) or (freezes and t < freezes[-1][1] + 0.5):
            continue
        freezes.append((float(t), float(t + d)))
    blocks = []
    starts = list(times(sp.blocks_per_min)) + [f[1] for f in freezes if rng.random() < 0.6]
    for t in sorted(starts):
        n = int(rng.integers(sp.block_frames[0], sp.block_frames[1] + 1))
        rects = []
        for _ in range(int(rng.integers(1, 4))):
            w, h = int(rng.integers(tw // 5, tw // 2)), int(rng.integers(th // 8, th // 3))
            rects.append((int(rng.integers(0, tw - w)), int(rng.integers(0, th - h)), w, h))
        blocks.append({"t0": float(t), "t1": float(t + n / cfg.fps), "rects": rects,
                       "block": int(rng.choice([6, 8, 12, 16]))})
    toasts = []
    if sp.toasts > 0:
        cands = [f[0] for f in freezes] or sorted(rng.uniform(2.0, max(2.5, total - 3.0), sp.toasts))
        for t in cands:
            if not toasts or t > toasts[-1] + max(6.0, total / (sp.toasts + 1)):
                toasts.append(float(t))
            if len(toasts) >= sp.toasts:
                break
    return {"freezes": freezes, "blocks": blocks, "toasts": toasts}


# --------------------------------------------------------------------------- sprites


def _ss(size: tuple[int, int], scale: int = 4):
    """A supersampled RGBA canvas and a function returning it downsampled (antialiased)."""
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (size[0] * scale, size[1] * scale), (0, 0, 0, 0))

    def done():
        return np.asarray(img.resize(size, Image.LANCZOS)).copy()
    return img, ImageDraw.Draw(img), done


def signal_sprite(level: int) -> np.ndarray:
    s = 4
    img, d, done = _ss((44, 32), s)
    d.rounded_rectangle((0, 0, 44 * s - 1, 32 * s - 1), radius=8 * s, fill=(0, 0, 0, 150))
    col = LEVEL_COLOUR[max(0, min(3, level))]
    for j, hgt in enumerate((8, 14, 20)):
        x0 = (11 + 8 * j) * s
        d.rounded_rectangle((x0, (26 - hgt) * s, x0 + 5 * s, 26 * s), radius=1 * s,
                            fill=(*col, 255) if j < level else (110, 110, 110, 200))
    return done()


def hand_sprite(size: int = 52, bg: bool = True) -> np.ndarray:
    s = 4
    img, d, done = _ss((52, 52), s)
    if bg:
        d.ellipse((0, 0, 52 * s - 1, 52 * s - 1), fill=(25, 25, 25, 210))
    yel, edge = (255, 200, 61, 255), (120, 80, 0, 255)
    for x, top in ((16, 11), (21.5, 8), (27, 9), (32.5, 12)):          # four fingers
        d.rounded_rectangle((x * s, top * s, (x + 5) * s, 30 * s), radius=int(2.5 * s), fill=yel,
                            outline=edge, width=s)
    d.rounded_rectangle((15 * s, 22 * s, 38 * s, 41 * s), radius=7 * s, fill=yel, outline=edge, width=s)
    d.polygon([(15 * s, 33 * s), (9 * s, 24 * s), (12 * s, 21 * s), (19 * s, 28 * s)], fill=yel, outline=edge)
    d.rounded_rectangle((16 * s, 23 * s, 37 * s, 40 * s), radius=6 * s, fill=yel)
    out = done()
    if size != 52:
        import cv2
        out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)
    return out


def mic_sprite(on: bool, active: bool = False) -> np.ndarray:
    s = 4
    img, d, done = _ss((20, 20), s)
    col = (64, 196, 255, 255) if active else ((230, 230, 230, 255) if on else (200, 200, 200, 255))
    d.rounded_rectangle((7 * s, 2 * s, 13 * s, 12 * s), radius=3 * s, fill=col)
    d.arc((4 * s, 5 * s, 16 * s, 15 * s), 0, 180, fill=col, width=int(1.5 * s))
    d.line((10 * s, 15 * s, 10 * s, 18 * s), fill=col, width=int(1.5 * s))
    if not on:
        d.line((3 * s, 3 * s, 17 * s, 18 * s), fill=(255, 69, 58, 255), width=2 * s)
    return done()


def cam_sprite() -> np.ndarray:
    s = 4
    img, d, done = _ss((22, 16), s)
    d.rounded_rectangle((1 * s, 3 * s, 14 * s, 13 * s), radius=2 * s, fill=(220, 220, 220, 255))
    d.polygon([(15 * s, 8 * s), (21 * s, 4 * s), (21 * s, 12 * s)], fill=(220, 220, 220, 255))
    return done()


def text_sprite(text: str, size: int, colour=(255, 255, 255), bold: bool = False, bg=None,
                pad: tuple[int, int] = (0, 0), radius: int = 0) -> np.ndarray:
    from PIL import Image, ImageDraw
    f = C.font(size, bold)
    l, t, r, b = f.getbbox(text)
    w, h = int(r - min(0, l)) + 2 * pad[0] + 1, int(size * 1.25) + 2 * pad[1]
    img = Image.new("RGBA", (max(1, w), max(1, h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if bg is not None:
        d.rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, fill=bg)
    d.text((pad[0], pad[1] + (size * 1.25 - (b - t)) / 2 - t), text, font=f, fill=colour)
    return np.asarray(img).copy()


def reaction_sprite(kind: str, size: int = 46) -> np.ndarray:
    bgc, glyph, fg = REACTIONS.get(kind, REACTIONS["heart"])
    s = 4
    img, d, done = _ss((size, size), s)
    d.ellipse((0, 0, size * s - 1, size * s - 1), fill=(*bgc, 255))
    big = C.font(int(size * (0.52 if len(glyph) == 1 else 0.4)) * s, bold=len(glyph) > 1)
    l, t, r, b = big.getbbox(glyph)
    d.text(((size * s - (r - l)) / 2 - l, (size * s - (b - t)) / 2 - t), glyph, font=big, fill=(*fg, 255))
    return done()


def pill(parts: list[np.ndarray], h: int, gap: int = 6, pad: int = 8, alpha: int = 165) -> np.ndarray:
    from PIL import Image, ImageDraw
    w = sum(p.shape[1] for p in parts) + gap * (len(parts) - 1) + 2 * pad
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 3, fill=(0, 0, 0, alpha))
    out = np.asarray(img).copy()
    x = pad
    for p in parts:
        blit(out, p, x, (h - p.shape[0]) // 2)
        x += p.shape[1] + gap
    return out


def toast_sprite(text: str = "Connection unstable") -> np.ndarray:
    return pill([text_sprite("⚠", 16, (255, 204, 0), bold=True), text_sprite(text, 14, bold=True)],
                34, gap=7, pad=12, alpha=225)


def blit(dst: np.ndarray, src: np.ndarray, x: float, y: float, alpha: float = 1.0) -> None:
    """Alpha-composite RGBA `src` onto RGB or RGBA `dst` at (x, y), clipped to dst."""
    x, y = int(round(x)), int(round(y))
    h, w = src.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if x1 <= x0 or y1 <= y0 or alpha <= 0:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
    if s.shape[2] == 3:
        s = np.concatenate([s, np.full(s.shape[:2] + (1,), 255, np.float32)], 2)
    a = s[..., 3:4] / 255.0 * alpha
    d = dst[y0:y1, x0:x1, :3].astype(np.float32)
    dst[y0:y1, x0:x1, :3] = (d * (1 - a) + s[..., :3] * a + 0.5).astype(np.uint8)
    if dst.shape[2] == 4:
        da = dst[y0:y1, x0:x1, 3:4].astype(np.float32) / 255.0
        dst[y0:y1, x0:x1, 3:4] = ((a + da * (1 - a)) * 255 + 0.5).astype(np.uint8)


def round_mask(w: int, h: int, r: int) -> np.ndarray:
    """True outside a rounded rectangle (the corners to paint with the background)."""
    yy, xx = np.mgrid[0:h, 0:w]
    m = np.zeros((h, w), bool)
    for cx, cy in ((r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)):
        q = ((xx < r) if cx == r else (xx > w - 1 - r)) & ((yy < r) if cy == r else (yy > h - 1 - r))
        m |= q & ((xx - cx) ** 2 + (yy - cy) ** 2 > r * r)
    return m


def initials(name: str) -> str:
    caps = [c for c in name if c.isupper()]
    return "".join(caps[:2]) if len(caps) >= 2 else name[:2].capitalize()


def image_disc(img: np.ndarray, d: int, margin: float = 0.17) -> np.ndarray:
    """An image (BGR or BGRA, any size) contained whole in a disc of diameter d, aspect kept,
    with a margin. The disc colour follows the image's background: its own opaque border colour
    (white for art on white, teal for a mark on a teal square); for a transparent background, a
    light disc unless the visible mark is itself light (then a dark disc, so it cannot vanish)."""
    import cv2
    from PIL import Image, ImageDraw
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    img = img.astype(np.float32)
    rgb, a = img[..., [2, 1, 0]], img[..., 3]
    ring =np.concatenate([img[:2].reshape(-1, 4), img[-2:].reshape(-1, 4), img[:, :2].reshape(-1, 4),
                           img[:, -2:].reshape(-1, 4)])
    if np.median(ring[:, 3]) < 128:                           # transparent background
        vis = a > 40
        lum = float((rgb[vis] @ np.array([0.299, 0.587, 0.114])).mean()) if vis.any() else 0.0
        disc = (58, 58, 62) if lum > 205 else (246, 246, 246)
        content = vis
    else:                                                     # opaque: its own border colour
        bc = np.median(ring[:, [2, 1, 0]], 0)
        disc = tuple(int(v) for v in bc)
        content = np.abs(rgb - bc).max(2) > 28
    ys, xs = np.nonzero(content)
    if len(ys):
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = img.shape[:2]
    inner = d * (1 - 2 * margin)
    sc = inner / max(h, w)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    s = 4
    m = Image.new("L", (d * s, d * s), 0)
    ImageDraw.Draw(m).ellipse((0, 0, d * s - 1, d * s - 1), fill=255)
    mask = np.asarray(m.resize((d, d), Image.LANCZOS))
    out = np.zeros((d, d, 4), np.uint8)
    out[..., :3] = disc
    out[..., 3] = 255
    blit(out, np.clip(small[..., [2, 1, 0, 3]], 0, 255).astype(np.uint8), (d - nw) / 2, (d - nh) / 2)
    out[..., 3] = mask
    return out


def avatar(name: str, k: int, d: int, assets: Path) -> np.ndarray:
    """A disc of diameter d: the owner's image assets/<name>.png (or .jpg) if present, contained
    whole with a margin (image_disc); else a coloured disc with initials, drawn here."""
    import cv2
    from PIL import Image, ImageDraw
    s = 4
    hit = [p for p in (Path(assets) / f"{n}{e}" for n in (name, name.lower()) for e in (".png", ".jpg", ".jpeg"))
           if p.exists()]
    if hit:
        img = cv2.imread(str(hit[0]), cv2.IMREAD_UNCHANGED)
        if img is not None:
            return image_disc(img, d)
    mask = Image.new("L", (d * s, d * s), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, d * s - 1, d * s - 1), fill=255)
    mask = np.asarray(mask.resize((d, d), Image.LANCZOS))
    col = AVATAR_COLOURS[k % len(AVATAR_COLOURS)]
    out = np.zeros((d, d, 4), np.uint8)
    out[..., :3] = col
    out[..., 3] = mask
    t = text_sprite(initials(name), int(d * 0.38), bold=True)
    blit(out, t, (d - t.shape[1]) / 2, (d - t.shape[0]) / 2)
    return out


# --------------------------------------------------------------------------- static frame


def strip_boxes(L: Layout, n: int) -> list[tuple[int, int, int, int]]:
    x, y, w, h = L.px(L.strip)
    th = h
    tw = int(round(th * L.strip_aspect))
    gap = int(round(L.strip_gap * L.W))
    n_fit = max(1, min(n, (w + gap) // (tw + gap)))
    x0 = x + (w - (n_fit * tw + (n_fit - 1) * gap)) // 2
    return [(x0 + k * (tw + gap), y, tw, th) for k in range(n_fit)]


def background(cfg: Config, L: Layout, names: dict[str, str]) -> np.ndarray:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (L.W, L.H), BG)
    d = ImageDraw.Draw(img)
    x, y, w, h = L.px(L.topbar)
    d.rectangle((x, y, x + w, y + h), fill=BAR)
    d.rounded_rectangle((16, y + h // 2 - 11, 38, y + h // 2 + 11), radius=6, fill=RING)
    d.rectangle((22, y + h // 2 - 5, 32, y + h // 2 + 5), fill=BAR)
    d.text((50, y + h // 2 - 11), cfg.title, font=C.font(17, True), fill=(235, 235, 235))
    out = np.asarray(img).copy()
    # student strip
    for k, (sx, sy, sw, sh) in enumerate(strip_boxes(L, len(cfg.students))):
        name = cfg.students[k]
        d.rounded_rectangle((sx, sy, sx + sw - 1, sy + sh - 1), radius=8, fill=TILE_BG)
    out = np.asarray(img).copy()
    for k, (sx, sy, sw, sh) in enumerate(strip_boxes(L, len(cfg.students))):
        name = cfg.students[k]
        av = avatar(name, k, int(sh * 0.56), Path(cfg.student_assets))
        blit(out, av, sx + (sw - av.shape[1]) / 2, sy + sh * 0.1)
        lab = pill([text_sprite(name, 10, bold=True)], 16, pad=5)
        blit(out, lab, sx + 4, sy + sh - lab.shape[0] - 4)
    # panel: topic
    px_, py_, pw, ph = L.px(L.panel)
    pimg = Image.fromarray(out)
    d = ImageDraw.Draw(pimg)
    d.rounded_rectangle((px_, py_, px_ + pw - 1, py_ + ph - 1), radius=14, fill=PANEL)
    yy = py_ + 18
    d.text((px_ + 22, yy), "D E B A T E   T O P I C", font=C.font(12, True), fill=DIM)
    yy += 26
    for row in wrap(cfg.topic_title, C.font(26, True), pw - 44)[:2]:
        d.text((px_ + 22, yy), row, font=C.font(26, True), fill=(245, 245, 245))
        yy += 34
    yy += 4
    for para in cfg.topic_lines:
        for row in wrap(para, C.font(16), pw - 44)[:3]:
            d.text((px_ + 22, yy), row, font=C.font(16), fill=(205, 208, 214))
            yy += 22
    yy += 12
    d.line((px_ + 22, yy, px_ + pw - 22, yy), fill=(64, 68, 78), width=1)
    yy += 12
    d.text((px_ + 22, yy), "L I V E   C A P T I O N S", font=C.font(12, True), fill=DIM)
    cap_y = yy + 26
    # debater tiles
    for p, box in L.debaters.items():
        tx, ty, tw, th = L.px(box, even=True)
        d.rounded_rectangle((tx, ty, tx + tw - 1, ty + th - 1), radius=12, fill=TILE_BG)
    # chat column
    cx, cy, cw, ch = L.px(L.chat)
    d.rounded_rectangle((cx, cy, cx + cw - 1, cy + ch - 1), radius=14, fill=PANEL)
    n_part = cfg.participants or (len(L.debaters) + len(cfg.students))
    d.text((cx + 14, cy + 12), "Chat", font=C.font(15, True), fill=(235, 235, 235))
    d.text((cx + cw - 14 - C.font(13).getlength(f"{n_part} in class"), cy + 14), f"{n_part} in class",
           font=C.font(13), fill=DIM)
    d.line((cx + 12, cy + 38, cx + cw - 12, cy + 38), fill=(60, 64, 74), width=1)
    out = np.asarray(pimg).copy()
    # call buttons at the bottom of the chat column
    by = cy + ch - 30
    for j, kind in enumerate(("mic", "cam", "hand", "leave")):
        bx = cx + cw // 2 + int((j - 1.5) * 50)
        b = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
        ImageDraw.Draw(b).ellipse((0, 0, 39, 39), fill=((220, 50, 47) if kind == "leave" else (60, 64, 74)) + (255,))
        blit(out, np.asarray(b), bx - 20, by - 20)
        icon = {"mic": mic_sprite(False), "cam": cam_sprite(), "hand": hand_sprite(26, bg=False),
                "leave": text_sprite("✕", 16, bold=True)}[kind]
        blit(out, icon, bx - icon.shape[1] / 2, by - icon.shape[0] / 2)
    return out, cap_y


def banner_strip(text: str, w: int, h: int) -> np.ndarray:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (w, h), BANNER_BG)
    d = ImageDraw.Draw(img)
    size = max(9, int(h * 0.58))
    f = C.font(size, True)
    while d.textlength(text, font=f) > w - 24 and size > 9:
        size -= 1
        f = C.font(size, True)
    l, t, r, b = f.getbbox(text)
    d.text(((w - (r - l)) / 2 - l, (h - (b - t)) / 2 - t), text, font=f, fill=BANNER_FG)
    return np.asarray(img).copy()


# --------------------------------------------------------------------------- tiles


class TileTrack:
    """What one tile shows at time t: the person's line clip during each of their lines (frame
    0 at the line's start), else their idle clip (back and forth)."""

    def __init__(self, person: str, lines: list[dict], spans, per_line: dict, idle: Path,
                 idle_segments: list[Path] | None = None, seg_starts: list[float] | None = None,
                 cycle: bool = False, periods: list[int] | None = None):
        """idle_segments (one clip per topic segment, starting at seg_starts) and cycle (play the
        idle clip round and round: a seamless loop source, whose frame at time t is also where
        each lip-synced line starts) are for the looped stage-video sources."""
        self.person = person
        self.own = [(s, e, per_line.get(ln["i"])) for ln, (s, e) in zip(lines, spans, strict=True)
                    if ln["speaker"] == person]
        self.clips: dict[Path, C.Clip] = {}
        self.idle = self._clip(idle)
        self.idle_segments = [self._clip(Path(p)) for p in idle_segments] if idle_segments else None
        self.seg_starts = seg_starts or [0.0]
        self.cycle = cycle
        self.periods = [int(v) for v in periods] if periods else None   # the loops' own periods

    def _clip(self, p: Path) -> C.Clip:
        if p not in self.clips:
            self.clips[p] = C.Clip(p)
        return self.clips[p]

    def source(self, t: float) -> tuple[str, np.ndarray]:
        for s, e, p in self.own:
            if s <= t < e and p is not None:
                c = self._clip(p)
                i = min(int(math.floor((t - s) * c.fps + 1e-6)), max(0, c.n - 1))
                return f"{p}:{i}", c.frame(i)
        c = self.idle
        seg = max([j for j, st in enumerate(self.seg_starts) if t >= st] or [0])
        if self.idle_segments:
            c = self.idle_segments[min(seg, len(self.idle_segments) - 1)]
        n = max(1, c.n)
        k = int(math.floor(t * c.fps + 1e-6))
        if self.cycle and n > 1:
            # the loop's own period, not the clip's length (a lip-synced idle clip can be a frame
            # short), so the idle footage stays on the clock the lines were planned with
            per = self.periods[min(seg, len(self.periods) - 1)] if self.periods else n
            k = min(k % max(1, per), n - 1)
            return f"idle:{id(c)}:{k}", c.frame(k)
        if n > 1:
            per = 2 * n - 2
            k = k % per
            k = k if k < n else per - k
        else:
            k = 0
        return f"idle:{k}", c.frame(k)

    def close(self):
        for c in self.clips.values():
            c.close()


def fit_face(img: np.ndarray, tw: int, th: int, interp: str) -> np.ndarray:
    """The face scaled to the tile's height, centred; the sides filled with a blurred, darker
    copy of the same frame (the usual look of a camera with another aspect ratio)."""
    import cv2
    it = {"cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4, "nearest": cv2.INTER_NEAREST,
          "linear": cv2.INTER_LINEAR}[interp]
    h, w = img.shape[:2]
    fw = int(round(w * th / h))
    if fw > tw:                                       # wider than the tile: centre crop
        cw = int(round(tw * h / th))
        img = img[:, (w - cw) // 2:(w - cw) // 2 + cw]
        fw = tw
    face = cv2.resize(np.ascontiguousarray(img), (fw, th), interpolation=it)
    if fw == tw:
        return face
    side = cv2.resize(np.ascontiguousarray(img), (tw, int(round(tw * h / max(1, img.shape[1])))),
                      interpolation=cv2.INTER_AREA)
    y0 = max(0, (side.shape[0] - th) // 2)
    side = cv2.resize(side, (tw, max(th, side.shape[0])))[y0:y0 + th]
    side = (cv2.GaussianBlur(side, (0, 0), 14) * 0.45).astype(np.float32)
    x0 = (tw - fw) // 2
    ramp = np.clip(np.minimum(np.arange(fw), np.arange(fw)[::-1]) / max(1.0, fw * 0.08), 0, 1)
    a = ramp[None, :, None].astype(np.float32)                # feathered edges, no seam
    side[:, x0:x0 + fw] = side[:, x0:x0 + fw] * (1 - a) + face.astype(np.float32) * a
    return (side + 0.5).astype(np.uint8)


def pixelate(img: np.ndarray, rects, block: int, shift: int = 0) -> np.ndarray:
    import cv2
    out = img.copy()
    for (x, y, w, h) in rects:
        sub = out[y:y + h, x:x + w]
        if not sub.size:
            continue
        small = cv2.resize(sub, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_AREA)
        small = (small // 24) * 24 + 12                       # coarse colours, like a lost frame
        big = cv2.resize(small, (sub.shape[1], sub.shape[0]), interpolation=cv2.INTER_NEAREST)
        out[y:y + h, x:x + w] = np.roll(big, shift, axis=1) if shift else big
    return out


# --------------------------------------------------------------------------- plan and render


@dataclass
class Plan:
    lines: list
    spans: list
    total: float
    events: dict
    hands: list
    reactions: list
    chat: list
    strip_events: list
    topics: list = field(default_factory=list)       # [(start s, poll question)]


AUTO_SIGNALS = (("laugh", 0.24), ("think", 0.2), ("clap", 0.16), ("smile", 0.16), ("heart", 0.1),
                ("wow", 0.09), ("sad", 0.05))
AUTO_METERS = (("agree", 0.6), ("disagree", 0.25), ("unsure", 0.15))


def hands_from_file(path: Path, lines: list[dict], spans, student: str = "brady") -> list[dict]:
    """Hand raises from the hand-token model's file (private/runs/live/final/hand_cand_seed<S>.json:
    per professor turn `raise` and `hand_up_after_s`), placed on this video's timeline: up at that
    line's start + hand_up_after_s, down 0.4 s after the student's next line starts."""
    d = json.loads(Path(path).read_text())
    out = []
    for t in d.get("turns", []):
        if not t.get("raise"):
            continue
        i = int(t["turn"])
        if not 0 <= i < len(spans):
            continue
        up = spans[i][0] + float(t.get("hand_up_after_s") or 0.0)
        nxt = next((spans[j][0] for j in range(i + 1, len(lines)) if lines[j]["speaker"] == student), None)
        down = (nxt + 0.4) if nxt is not None else spans[i][1] + 1.0
        if down > up:
            out.append({"t": round(up, 3), "dur": round(down - up, 3), "turn": i})
    return out


def topic_times(cfg: Config, lines: list[dict], spans) -> list[tuple[float, str]]:
    """The poll question of each segment: the config's topic from 0 s; a line's
    `segment_title`, or a topics_at entry {"line": i} / {"t": s}, starts a new one."""
    out = [(0.0, cfg.topic_title)]
    for ln, (s, _e) in zip(lines, spans, strict=True):
        if ln.get("segment_title"):
            out.append((max(0.0, s - cfg.gap_s / 2), str(ln["segment_title"])))
    for tp in cfg.topics_at:
        if "line" in tp and 0 <= int(tp["line"]) < len(spans):
            out.append((max(0.0, spans[int(tp["line"])][0] - cfg.gap_s / 2), str(tp["title"])))
        elif "t" in tp:
            out.append((float(tp["t"]), str(tp["title"])))
    out.sort(key=lambda x: x[0])
    first = spans[0][0] if spans else 0.0
    if any(t <= first for t, _ in out[1:]):              # a title at the very start replaces the default
        out = [(0.0, [ti for t, ti in out if t <= first][-1])] + [(t, ti) for t, ti in out if t > first]
    merged = []
    for t, ti in out:
        if not merged or ti != merged[-1][1]:
            merged.append((t, ti))
    return merged


def plan(cfg: Config, lines: list[dict], spans, total: float, extra_hands=(), extra_reacts=()) -> Plan:
    rng = np.random.default_rng(cfg.seed)
    if cfg.hands_file:
        extra_hands = list(extra_hands) + hands_from_file(Path(cfg.hands_file), lines, spans, cfg.student)
    L = cfg.lay()
    events = {}
    for p, box in L.debaters.items():
        _, _, tw, th = L.px(box, even=True)
        own = [sp for ln, sp in zip(lines, spans, strict=True) if ln["speaker"] == p]
        events[p] = effect_events(cfg, cfg.speaker(p), own, total, rng, tw, th)
    hands = [dict(h) for h in cfg.hands] + [dict(h) for h in extra_hands]
    reactions = [dict(r) for r in cfg.reactions] + [dict(r) for r in extra_reacts]
    for ln, (s, _e) in zip(lines, spans, strict=True):
        if ln.get("hand") and ln["speaker"] == cfg.student:
            hands.append({"t": max(0.0, s - cfg.hand_lead_s), "dur": cfg.hand_lead_s + 0.4})
        for r in ln.get("react", []) or []:
            r = {"kind": r} if isinstance(r, str) else dict(r)
            reactions.append({"t": s + float(r.get("at", 0.6)), "kind": r.get("kind", "heart")})
    for h in hands:
        h.setdefault("dur", 3.0)
    for r in reactions:
        r["x"] = float(rng.uniform(0.15, 0.85))
    chat = [dict(c) for c in cfg.chat]
    if not chat and cfg.chat_auto and cfg.students:
        t = float(rng.uniform(2.5, 4.5))
        while t < total - 1.0:
            chat.append({"t": round(t, 2), "who": str(rng.choice(list(cfg.students))),
                         "text": str(rng.choice(list(CHAT_POOL)))})
            t += float(rng.uniform(5.0, 10.0))
    strip_events = []
    n_tiles = len(L.student_boxes(len(cfg.students)))
    n_ev = rng.poisson(cfg.strip_events_per_min * total / 60.0) if cfg.strip_events_per_min > 0 else 0
    pool = ["heart", "smile", "plus1", "star", "check", "laugh"] if cfg.style == "call" else \
        ["laugh", "think", "clap", "smile", "heart", "wow"]
    for t in np.sort(rng.uniform(1.0, max(1.5, total - 2.0), n_ev)):
        kind = "hand" if rng.random() < 0.3 else str(rng.choice(pool))
        strip_events.append({"t": float(t), "dur": 2.6, "tile": int(rng.integers(0, n_tiles)), "kind": kind})
    if cfg.style == "classroom":            # subtle seeded class signals during the debate
        kinds, w = zip(*AUTO_SIGNALS)
        mk, mw = zip(*AUTO_METERS)
        for (s, e) in spans:
            for _ in range(rng.poisson(cfg.auto_signals_per_line)):
                reactions.append({"t": float(rng.uniform(s + 0.3, max(s + 0.4, e))), "auto": True,
                                  "kind": str(rng.choice(kinds, p=np.array(w) / sum(w))), "x": 0.5})
            if rng.random() < cfg.auto_meters_per_line:
                reactions.append({"t": float(e + rng.uniform(0.1, 0.5)), "auto": True,
                                  "kind": str(rng.choice(mk, p=np.array(mw) / sum(mw))), "x": 0.5})
    reactions.sort(key=lambda r: r["t"])
    return Plan(lines, spans, total, events, hands, reactions, sorted(chat, key=lambda c: c["t"]), strip_events,
                topic_times(cfg, lines, spans))


def render_frames(cfg: Config, pl: Plan, tracks: dict[str, TileTrack], f0: int = 0, f1: int | None = None):
    """Yields RGB frames f0 .. f1 - 1 of the layout's size, in the configured style."""
    if cfg.style == "classroom":
        from .classroom import render
        yield from render(cfg, pl, tracks, f0, f1)
        return
    yield from render_call(cfg, pl, tracks, f0, f1)


def render_call(cfg: Config, pl: Plan, tracks: dict[str, TileTrack], f0: int = 0, f1: int | None = None):
    """The `call` style: a generic dark video call."""
    import cv2
    L = cfg.lay()
    people = list(L.debaters)
    sp = {p: cfg.speaker(p) for p in people}
    names = {p: sp[p].name for p in people}
    bg, cap_y = background(cfg, L, names)
    bx, by, bw, bh = L.px(L.banner)
    banner = banner_strip(cfg.banner, bw, bh)
    box = {p: L.px(L.debaters[p], even=True) for p in people}
    sig = {p: signal_sprite(sp[p].signal) for p in people}
    nm = {(p, on): pill([mic_sprite(on, on), text_sprite(names[p], 15, bold=True)], 28) for p in people
          for on in (True, False)}
    hand = hand_sprite(44)
    toast = toast_sprite()
    react = {k: reaction_sprite(k) for k in REACTIONS}
    react_small = {k: reaction_sprite(k, 26) for k in REACTIONS}
    hand_small = hand_sprite(26)
    corner = {p: round_mask(box[p][2], box[p][3], 12) for p in people}
    sboxes = strip_boxes(L, len(cfg.students))
    px_, py_, pw, ph = L.px(L.panel)
    cx, cy, cw, ch = L.px(L.chat)
    chat_top, chat_bottom = cy + 46, cy + int(ch * 0.58)
    react_top, react_bottom = chat_bottom + 10, cy + ch - 62
    student_colour = {n: AVATAR_COLOURS[k % len(AVATAR_COLOURS)] for k, n in enumerate(cfg.students)}
    chat_sprites = []
    for m in pl.chat:
        from PIL import Image, ImageDraw
        who, text = str(m["who"]), str(m["text"])
        f, fb = C.font(13), C.font(13, True)
        rows = wrap(text, f, cw - 28 - int(fb.getlength(who + "  ")))
        img = Image.new("RGBA", (cw - 20, 20 * len(rows) + 8), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.text((6, 3), who, font=fb, fill=tuple(min(255, c + 60) for c in student_colour.get(who, (150, 150, 150))))
        x0 = 6 + fb.getlength(who + "  ")
        for k, r in enumerate(rows):
            d.text((x0, 3 + 20 * k), r, font=f, fill=(225, 228, 232))
        chat_sprites.append(np.asarray(img).copy())
    cap_cache: dict = {}
    clock_cache: dict = {}
    tile_cache: dict = {}
    n_frames = int(math.ceil(pl.total * cfg.fps - 1e-9))
    cap_font, cap_bold, prev_font = C.font(21), C.font(21, True), C.font(16)
    cap_w = pw - 44

    def line_at(t: float) -> tuple[int, bool]:
        """(index of the current or last finished line, still speaking)."""
        last = -1
        for k, (s, e) in enumerate(pl.spans):
            if s <= t < e:
                return k, True
            if t >= e:
                last = k
        return last, False

    def caption(k: int, n_words: int) -> np.ndarray:
        key = (k, n_words)
        if key not in cap_cache:
            from PIL import Image, ImageDraw
            img = Image.new("RGBA", (pw - 20, py_ + ph - cap_y - 14), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            y = 0
            if k > 0:
                pv = pl.lines[k - 1]
                rows = wrap(f"{names[pv['speaker']]}: {pv['text']}", prev_font, cap_w)
                for r in rows[-2:]:
                    d.text((12, y), r, font=prev_font, fill=(130, 134, 142))
                    y += 22
                y += 10
            ln = pl.lines[k]
            words = ln["text"].split()[:n_words]
            head = names[ln["speaker"]] + ":  "
            rows = wrap(" ".join(words), cap_font, cap_w - int(cap_bold.getlength(head)))
            max_rows = max(1, (img.height - y) // 30)
            rows = rows[-max_rows:]
            d.text((12, y), head, font=cap_bold, fill=RING)
            x0 = 12 + cap_bold.getlength(head)
            for r in rows:
                d.text((x0, y), r, font=cap_font, fill=(255, 255, 255))
                y += 30
            cap_cache[key] = np.asarray(img).copy()
        return cap_cache[key]

    def tile_image(p: str, t: float) -> np.ndarray:
        s, ev = sp[p], pl.events[p]
        _, _, tw, th = box[p]
        tq = math.floor(t * s.fps + 1e-6) / s.fps                 # frames held: lower frame rate
        for a, b in ev["freezes"]:
            if a <= t < b:
                tq = math.floor(a * s.fps + 1e-6) / s.fps
                break
        key, src = tracks[p].source(tq)
        cached = tile_cache.get(p)
        if cached and cached[0] == key:
            img = cached[1]
        else:
            img = fit_face(src, tw, th, s.interp)
            if s.blur > 0:
                img = cv2.GaussianBlur(img, (0, 0), s.blur * th / 240)
            tile_cache[p] = (key, img)
        for bl in ev["blocks"]:
            if bl["t0"] <= t < bl["t1"]:
                img = pixelate(img, bl["rects"], bl["block"], int(((t - bl["t0"]) * cfg.fps) % 3) * 3)
        return img

    for j in range(f0, n_frames if f1 is None else min(f1, n_frames)):
        t = j / cfg.fps
        fr = bg.copy()
        k_line, speaking = line_at(t)
        who = pl.lines[k_line]["speaker"] if speaking else None
        # debaters
        for p in people:
            x, y, tw, th = box[p]
            reg = fr[y:y + th, x:x + tw]
            reg[...] = tile_image(p, t)
            reg[corner[p]] = bg[y:y + th, x:x + tw][corner[p]]
            blit(fr, sig[p], x + 10, y + 10)
            lab = nm[(p, who == p)]
            blit(fr, lab, x + 10, y + th - lab.shape[0] - 10)
            if p == cfg.student:
                for h in pl.hands:
                    if h["t"] <= t < h["t"] + h["dur"]:
                        a = min(1.0, (t - h["t"]) / 0.15, (h["t"] + h["dur"] - t) / 0.15)
                        blit(fr, hand, x + tw - hand.shape[1] - 10, y + 10, a)
                        break
            for tt in pl.events[p]["toasts"]:
                if tt <= t < tt + 2.6:
                    a = min(1.0, (t - tt) / 0.2, (tt + 2.6 - t) / 0.3)
                    blit(fr, toast, x + (tw - toast.shape[1]) / 2, y + 50, a)
            if who == p:
                cv2.rectangle(fr, (x + 1, y + 1), (x + tw - 2, y + th - 2), RING, 4, lineType=cv2.LINE_AA)
        # strip events
        for ev in pl.strip_events:
            if ev["t"] <= t < ev["t"] + ev["dur"] and ev["tile"] < len(sboxes):
                sx, sy, sw, sh = sboxes[ev["tile"]]
                a = min(1.0, (t - ev["t"]) / 0.2, (ev["t"] + ev["dur"] - t) / 0.4)
                spr = hand_small if ev["kind"] == "hand" else react_small.get(ev["kind"], react_small["heart"])
                blit(fr, spr, sx + sw - spr.shape[1] - 4, sy + 4, a)
        # captions (running: words appear in proportion to the line's audio)
        if k_line >= 0:
            s, e = pl.spans[k_line]
            words = pl.lines[k_line]["text"].split()
            if speaking:
                cum = np.cumsum([len(w) + 1 for w in words])
                n_w = int(np.searchsorted(cum, (t - s) / max(1e-6, (e - s) * 0.92) * cum[-1], side="right")) + 1
            else:
                n_w = len(words)
            blit(fr, caption(k_line, min(len(words), n_w)), px_ + 10, cap_y)
        # chat: newest at the bottom, sliding in
        yb = chat_bottom
        shown = [(m, spr) for m, spr in zip(pl.chat, chat_sprites, strict=True) if m["t"] <= t]
        for m, spr in reversed(shown):
            off = (1 - min(1.0, (t - m["t"]) / 0.25)) * spr.shape[0]
            yy = yb - spr.shape[0] + off
            if yy < chat_top:
                break
            blit(fr, spr, cx + 10, yy, min(1.0, (t - m["t"]) / 0.25))
            yb -= spr.shape[0] + 4
        # reactions float up in the lower part of the chat column
        for r in pl.reactions:
            dt = t - r["t"]
            if 0 <= dt < 2.4:
                spr = react.get(r["kind"], react["heart"])
                scale = min(1.0, 0.55 + dt / 0.15 * 0.45)
                if scale < 1.0:
                    s2 = max(8, int(spr.shape[0] * scale))
                    spr = cv2.resize(spr, (s2, s2), interpolation=cv2.INTER_AREA)
                yy = react_bottom - spr.shape[0] - (react_bottom - react_top - spr.shape[0]) * min(1.0, dt / 2.4)
                xx = cx + 12 + r["x"] * (cw - 24 - spr.shape[1]) + 6 * math.sin(dt * 5 + r["x"] * 9)
                blit(fr, spr, xx, yy, min(1.0, (2.4 - dt) / 0.7))
        # timer
        sec = int(t)
        if sec not in clock_cache:
            clock_cache[sec] = text_sprite(f"{sec // 60:02d}:{sec % 60:02d}", 16, (210, 210, 210), bold=True)
        ck = clock_cache[sec]
        tx, ty, tw_, th_ = L.px(L.topbar)
        blit(fr, ck, tx + tw_ - 24 - ck.shape[1], ty + (th_ - ck.shape[0]) / 2)
        # the disclosure banner last: nothing covers it
        fr[by:by + bh, bx:bx + bw] = banner
        yield fr


def check_private(path: Path) -> None:
    """Refuse to write a video inside the public code folders of the repo."""
    p = Path(path).resolve()
    repo = C.P3.parent.resolve()
    if p.is_relative_to(repo) and "private" not in p.relative_to(repo).parts:
        raise SystemExit(f"refusing to write {p}: videos go under pipeline3/private/")


def grab(path: Path, t: float, W: int, H: int) -> np.ndarray:
    import subprocess
    r = subprocess.run([C.ffmpeg_bin(), "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.uint8).reshape(H, W, 3)


def verify(path: Path, cfg: Config, total: float, n_samples: int = 5) -> dict:
    """The written file: duration, metadata, and the banner visible at several times."""
    L = cfg.lay()
    bx, by, bw, bh = L.px(L.banner)
    tags = C.ffprobe_tags(path)
    dur = C.ffprobe_duration(path)
    checks = []
    for t in np.linspace(0.05, max(0.1, total - 0.15), n_samples):
        band = grab(path, t, L.W, L.H)[by + 2:by + bh - 2, bx:bx + bw].astype(np.float32)
        bg_share = float((np.abs(band - np.array(BANNER_BG)).max(2) < 40).mean())
        dark = float((band.max(2) < 90).mean())
        checks.append({"t": round(float(t), 2), "banner_bg_share": round(bg_share, 3), "text_share": round(dark, 3)})
    ok = all(c["banner_bg_share"] > 0.6 and c["text_share"] > 0.02 for c in checks)
    return {"duration_s": round(dur, 3), "audio_s": round(total, 3), "duration_ok": abs(dur - total) < 0.15,
            "label_visible": ok, "label_frames": checks,
            "metadata_ok": "ai-generated" in (tags.get("comment", "") + tags.get("title", "")).lower(),
            "tags": {k: tags[k] for k in ("title", "comment") if k in tags}}


def make_tracks(cfg: Config, pl: Plan, lines, spans, per_line, idle_src, people) -> dict:
    starts = [t for t, _ in pl.topics] or [0.0]
    return {p: TileTrack(p, lines, spans, per_line, idle_src[p], cfg.idle_segments.get(p), starts, cfg.idle_cycle,
                         cfg.idle_periods.get(p)) for p in people}


class StripTrack:
    """Our own face for a strip tile over the whole timeline (talk.stage_a2f strip): codes per
    frame, decoded on demand with the stage autoencoder; or an .npz of frames (tests)."""

    def __init__(self, path: Path):
        z = np.load(path)
        self.meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
        self.fps = float(self.meta.get("fps", C.FPS))
        self.face = None
        if "codes" in z.files:
            self.data = z["codes"]
            self.face = C.Face(self.meta["ae"], runs=Path(self.meta["runs_dir"]))
            self.person = self.meta["person"]
        else:
            self.data = z["frames"]
        self.n = len(self.data)
        self._last: tuple = (None, None)

    def frame(self, t: float) -> tuple[int, np.ndarray]:
        i = min(max(0, int(math.floor(t * self.fps + 1e-6))), self.n - 1)
        if self._last[0] != i:
            img = (self.face.decode(self.data[i:i + 1].astype(np.float32), self.person)[0]
                   if self.face is not None else self.data[i])
            self._last = (i, img)
        return i, self._last[1]


def periods_from_plan(plan_path: Path) -> dict:
    """{person: [loop period of the source of each topic segment]} from a lip-sync plan."""
    pl_ = json.loads(Path(plan_path).read_text())
    per = {it["source"]: int(it["period"]) for it in pl_["items"] if "period" in it}
    return {p: [per[v] for v in srcs if v in per] for p, srcs in pl_.get("sources", {}).items()}


LOOP_FPS = 25


def lipsync_plan(script: Path, cfg: Config, wav_dir: Path | None, sources: dict[str, list[str]], out: Path,
                 wav_line=None, wav_person=None, sources_dir: Path | None = None) -> dict:
    """The plan for the pod: for every line, the person's source of that topic segment and the
    loop frame (25 fps) at which the line starts, i.e. where the listener footage is at that
    moment; plus a silent idle item for every source that shows the person speaking."""
    from .lipsync import IN
    sources_dir = Path(sources_dir or IN)
    lines = read_script(script)
    wavs = find_line_wavs(lines, wav_dir, wav_line or {}, wav_person or {})
    _track, spans, total = build_audio(wavs, cfg)
    topics = topic_times(cfg, lines, spans)
    starts = [t for t, _ in topics]

    def meta(p, v):
        return json.loads((sources_dir / p / v / "meta.json").read_text())
    items = []
    for ln, (s, e), w in zip(lines, spans, wavs, strict=True):
        p = ln["speaker"]
        seg = max(j for j, st in enumerate(starts) if s >= st)
        lst = sources[p]
        v = lst[min(seg, len(lst) - 1)]
        P = int(meta(p, v)["period"])
        items.append({"line": ln["i"], "person": p, "wav": Path(w).name, "source": v, "segment": seg,
                      "start_s": round(s, 4), "dur_s": round(e - s, 4), "offset": int(round(s * LOOP_FPS)) % P,
                      "period": P})
    for p, lst in sources.items():
        for v in dict.fromkeys(lst):
            m = meta(p, v)
            if not m.get("listening", True):
                items.append({"idle": True, "person": p, "source": v, "offset": 0, "period": int(m["period"]),
                              "dur_s": round(int(m["period"]) / LOOP_FPS, 4)})
    plan_ = {"script": Path(script).name, "total_s": round(total, 3), "topics": topics, "fps": LOOP_FPS,
             "sources": sources, "items": items}
    Path(out).write_text(json.dumps(plan_, indent=1))
    return plan_


def part_path(out: Path, k: int, n: int) -> Path:
    return Path(out).with_name(f"{Path(out).stem}.part{k + 1}of{n}.mp4")


def assemble(script: Path, out: Path, cfg: Config, wav_dir: Path | None = None, wav_line=None,
             wav_person=None, faces=None, idle=None, hands=(), reacts=(), part: tuple[int, int] | None = None,
             join: int = 0) -> dict:
    """The whole video in one run; or, for long debates on a shared Mac, part k of n
    (`part=(k, n)`, frames k/n .. (k+1)/n of the timeline, video only, labelled frames) and then
    `join=n`, which concatenates the parts without re-encoding and adds the audio, the metadata,
    the checks and the sidecar. The plan is seeded, so the parts match exactly."""
    from voices import audio as VA
    check_private(out)
    L = cfg.lay()
    people = tuple(L.debaters)
    lines = read_script(script)
    wavs = find_line_wavs(lines, wav_dir, wav_line or {}, wav_person or {})
    per_line, idle_src = face_sources(lines, faces or {}, idle or {}, people)
    track, spans, total = build_audio(wavs, cfg)
    pl = plan(cfg, lines, spans, total, hands, reacts)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(math.ceil(total * cfg.fps - 1e-9))
    meta = {"ai_label": cfg.banner, "seed": cfg.seed}
    comment = f"{cfg.banner}. {C.AI_COMMENT}"
    if part is not None:
        k, n = part
        f0, f1 = k * n_frames // n, (k + 1) * n_frames // n
        tracks = make_tracks(cfg, pl, lines, spans, per_line, idle_src, people)
        try:
            C.write_video(part_path(out, k, n), render_frames(cfg, pl, tracks, f0, f1), cfg.fps,
                          title=f"debate, {Path(script).stem}, part {k + 1} of {n}", crf=cfg.crf,
                          comment=comment, extra_meta=meta)
        finally:
            for tr in tracks.values():
                tr.close()
        return {"part": k + 1, "of": n, "frames": f1 - f0, "file": part_path(out, k, n).name}
    wav = out.with_name(out.stem + ".audio.tmp.wav")
    VA.write_wav(wav, track, cfg.sr, VA.ai_info("debate audio track", "voices cloned with consent"))
    try:
        if join:
            parts = [part_path(out, k, join) for k in range(join)]
            missing = [p.name for p in parts if not p.exists()]
            if missing:
                raise SystemExit(f"missing parts: {missing}")
            lst = out.with_name(out.stem + ".parts.txt")
            lst.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
            import subprocess
            tmp = out.with_name(out.stem + ".part.mp4")
            cmd = [C.ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                   "-i", str(lst), "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                   "-b:a", "160k", "-movflags", "+faststart+use_metadata_tags",
                   "-metadata", f"title=[AI-GENERATED] debate, {Path(script).stem}", "-metadata", f"comment={comment}",
                   "-metadata", f"description={comment}", "-metadata", "ai_generated=true"]
            for kk, vv in meta.items():
                cmd += ["-metadata", f"{kk}={vv}"]
            subprocess.run(cmd + [str(tmp)], check=True)
            tmp.replace(out)
            lst.unlink(missing_ok=True)
        else:
            tracks = make_tracks(cfg, pl, lines, spans, per_line, idle_src, people)
            try:
                C.write_video(out, render_frames(cfg, pl, tracks), cfg.fps, audio=wav,
                              title=f"debate, {Path(script).stem}", crf=cfg.crf, comment=comment, extra_meta=meta)
            finally:
                for tr in tracks.values():
                    tr.close()
    finally:
        wav.unlink(missing_ok=True)
    rep = verify(out, cfg, total)
    if join and rep["label_visible"] and rep["metadata_ok"] and rep["duration_ok"]:
        for k in range(join):
            part_path(out, k, join).unlink(missing_ok=True)
    side = {"video": out.name, "script": Path(script).name, "ai_generated": True, "label": cfg.banner,
            "config": asdict(cfg), "layout": asdict(L), "seed": cfg.seed, "total_s": round(total, 3),
            "frames": n_frames, "parts": join or 1, "topics": pl.topics,
            "lines": [{"i": ln["i"], "speaker": ln["speaker"], "start_s": round(s, 3), "end_s": round(e, 3),
                       "wav": Path(w).name, "face": str(per_line.get(ln["i"]) or idle_src[ln["speaker"]])}
                      for ln, (s, e), w in zip(lines, spans, wavs, strict=True)],
            "idle": {p: str(v) for p, v in idle_src.items()}, "events": pl.events, "hands": pl.hands,
            "reactions": pl.reactions, "chat": pl.chat, "strip_events": pl.strip_events, "verify": rep}
    out.with_suffix(".json").write_text(json.dumps(side, indent=1, default=str))
    return rep


def _kv(items: list[str], key=str) -> dict:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if not v:
            raise SystemExit(f"expected KEY=VALUE, got {it!r}")
        out[key(k)] = Path(v)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--script", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--wav-dir", type=Path, help="voices/tts.py speak output (AIGEN_line_<iii>_<person>.wav)")
    ap.add_argument("--wav", action="append", default=[], help="I=PATH: the WAV of line I")
    ap.add_argument("--wav-person", action="append", default=[], help="PERSON=PATH: every line of PERSON (a test)")
    ap.add_argument("--faces", action="append", default=[], help="PERSON=DIR_OR_FILE")
    ap.add_argument("--idle", action="append", default=[], help="PERSON=FILE: shown outside their lines")
    ap.add_argument("--hand", action="append", default=[], help="T[:DUR] seconds: raised hand on the student's tile")
    ap.add_argument("--react", action="append", default=[], help="T:KIND, kinds: " + ", ".join(REACTIONS))
    ap.add_argument("--signal", action="append", default=[], help="PERSON=BARS (0-3; 3 = no effects)")
    ap.add_argument("--topic", default=None, help="the debate topic (the poll question)")
    ap.add_argument("--topic-at", action="append", default=[],
                    help="LINE:TITLE (from that line on) or 12.5s:TITLE: another segment's poll question")
    ap.add_argument("--part", default=None, help="K/N: render part K of N only (video, no audio)")
    ap.add_argument("--join", type=int, default=0, help="N: join the N parts, add audio, metadata, checks")
    ap.add_argument("--hands-file", default=None, help="hand_cand_seed<S>.json: raises per professor turn")
    ap.add_argument("--plan-out", type=Path, default=None,
                    help="write the lip-sync plan for the pod (no video): needs --sources")
    ap.add_argument("--sources", action="append", default=[],
                    help="PERSON=SRC1,SRC2,SRC3: loop source per topic segment (talk.lipsync loop)")
    ap.add_argument("--idle-segments", action="append", default=[],
                    help="PERSON=CLIP1,CLIP2,CLIP3: idle footage per topic segment (seamless loops, played round)")
    ap.add_argument("--strip-ours", action="append", default=[],
                    help="PERSON=STRIP.npz (talk.stage_a2f strip): our own face on that person's strip tile")
    ap.add_argument("--plan", type=Path, default=None,
                    help="the lip-sync plan the main tiles were made from: idle loops keep its periods")
    ap.add_argument("--style", choices=["classroom", "call"], default=None)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args(argv)
    C.threads(2)
    cfg = Config.load(a.config)
    if a.seed is not None:
        cfg.seed = a.seed
    if a.topic:
        cfg.topic_title = a.topic
    if a.style:
        cfg.style = a.style
    for ta in a.topic_at:
        when, _, title = ta.partition(":")
        cfg.topics_at.append({"t": float(when[:-1]), "title": title} if when.endswith("s")
                             else {"line": int(when), "title": title})
    for k, v in _kv(a.signal).items():
        cfg.speakers.setdefault(k, {})["signal"] = int(str(v))
    hands = []
    for h in a.hand:
        t, _, d = h.partition(":")
        hands.append({"t": float(t), "dur": float(d) if d else 3.0})
    reacts = []
    for r in a.react:
        t, _, k = r.partition(":")
        reacts.append({"t": float(t), "kind": k or "heart"})
    if a.hands_file:
        cfg.hands_file = a.hands_file
    if a.idle_segments:
        cfg.idle_cycle = True
        for it in a.idle_segments:
            k, _, v = it.partition("=")
            cfg.idle_segments[k] = [x for x in v.split(",") if x]
    for k, v in _kv(a.strip_ours).items():
        cfg.strip_ours[k] = str(v)
    if a.plan:
        cfg.idle_periods.update(periods_from_plan(a.plan))
    if a.plan_out:
        src = {k: [x for x in v.split(",") if x] for k, _, v in (it.partition("=") for it in a.sources)}
        pl_ = lipsync_plan(a.script, cfg, a.wav_dir, src, a.plan_out, _kv(a.wav, int), _kv(a.wav_person))
        print(f"plan: {len(pl_['items'])} items, {len(pl_['topics'])} segments, {pl_['total_s']} s -> {a.plan_out}")
        return 0
    part = None
    if a.part:
        k, _, n = a.part.partition("/")
        part = (int(k) - 1, int(n))
    if a.out is None:
        raise SystemExit("--out is required (except with --plan-out)")
    rep = assemble(a.script, a.out, cfg, a.wav_dir, _kv(a.wav, int), _kv(a.wav_person), _kv(a.faces),
                   _kv(a.idle), hands, reacts, part=part, join=a.join)
    print(json.dumps(rep, indent=1))
    if part is not None:
        return 0
    print(f"wrote {a.out}")
    return 0 if rep["label_visible"] and rep["metadata_ok"] and rep["duration_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
