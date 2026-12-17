"""The `classroom` style of the assembler: a look-alike of the online class interface, drawn
entirely by this code (no copied pixels, no product logo or wordmark), at 1920 x 1080.

Measured from a capture of the real interface (1834 x 1040), as fractions of the frame:
  page          black
  top bar       y 0.021-0.067: a plain white ring (our own mark), the session title (white sans),
                a circled X at the right end of the main column
  strip         y 0.067-0.210, eight 5:4 tiles across the main column (x 0.015-0.833), 3 px gaps,
                square corners. Camera-off tiles: near black with a round avatar (0.64 of the
                tile height) a little above the middle; the name centred along the bottom in
                white bold sans; the professor's name starts with a star; a warning triangle
                after a name marks a poor connection; the active speaker gets a blue bottom line
  AI notice     an amber strip across the top of the white area (ours, always readable)
  white area    y 0.210-0.995: it IS the poll: the question in a Georgia-like serif (#333, from
                x 0.219, y 0.271, wrapping at 0.409 of the width); our live captions below it in
                the same serif, smaller and lighter; the two debater tiles stacked to the
                right (Brady-GPT on top); a white countdown pill with green text bottom right
  gutter        x 0.833-0.851: three small grey icons at mid height
  sidebar       x 0.851-1.0, #1e1e1e: "Class Signals" (reaction emoji with counts that tick up
                when reactions fire; the hand lights while the student's hand is up), three
                meters, "Class Chat" with the AI students' lines, and the comment box
The AI "students" in the strip are models with plain avatars (a coloured disc with initials, or
private/talk/assets/students/<name>.png). The first strip tile mirrors the professor's video, as
the real interface does when the professor is also on the main stage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import common as C

WHITE = (255, 255, 255)
SIDEBAR = (24, 24, 24)
TILE_OFF = (26, 26, 26)
BLUE = (45, 140, 255)
GREEN = (58, 167, 109)
TEXT = (51, 51, 51)


def square_stack(people, size=(1920, 1080), top=0.226, right=0.8307, gap_px=8, margin_px=12) -> dict:
    """Fractions (x, y, w, h) of len(people) squares stacked from `top` to the frame bottom,
    their right edge `margin_px` left of `right` (the gutter)."""
    W, H = size
    y0 = top * H + gap_px
    side = int((H - y0 - gap_px * len(people)) // len(people))
    side -= side % 2
    x0 = right * W - margin_px - side
    return {p: (x0 / W, (y0 + k * (side + gap_px)) / H, side / W, side / H) for k, p in enumerate(people)}


@dataclass
class ClassLayout:
    """Boxes as fractions of the frame (x, y, w, h), measured on redacted 1920 x 1080 frames of
    the class recordings (talk/refframes.py) and the owner's screenshot."""
    size: tuple = (1920, 1080)
    topbar: tuple = (0.0, 0.0, 0.8307, 0.0398)          # black; ring at x 24, title at x 48
    title_x: float = 0.025
    title_font: float = 0.0148
    strip: tuple = (0.0016, 0.0472, 0.8297, 0.1454)    # eight 5:4 tiles, 3 px gaps
    strip_n: int = 8
    strip_gap: float = 0.0016
    white: tuple = (0.0, 0.196, 0.8307, 0.804)          # the poll page
    banner: tuple = (0.0, 0.196, 0.8307, 0.030)         # our AI notice, top of the page
    poll: tuple = (0.2068, 0.2464, 0.4167)              # x, y, wrap width
    poll_font: float = 0.0167                           # 18 px serif at 1080
    poll_line: float = 0.0222                           # 24 px pitch
    caption_font: float = 0.0148
    # two stacked squares from just under the banner to the bottom of the frame, right-aligned
    # against the gutter: side = (page height below the banner - 3 gaps) / 2 (406 px at 1080)
    debaters: dict = field(default_factory=lambda: square_stack(("brady", "watson")))
    countdown: tuple = (0.7484, 0.9546, 0.0771, 0.0333)
    gutter: tuple = (0.8307, 0.0, 0.0182, 1.0)
    gutter_icons: tuple = (0.4407, 0.475, 0.5083)
    sidebar: tuple = (0.849, 0.0, 0.151, 1.0)
    signals_y: float = 0.0102
    emoji_rows: tuple = ((0.05, 0.0297, 5), (0.1065, 0.0406, 4))   # centre y, first centre x
    emoji_step: float = 0.0229                                      # (from the sidebar's left), n
    emoji_d: float = 0.0296
    meters_y: tuple = (0.1657, 0.1898, 0.2139)
    chat_title_y: float = 0.2528
    input_box: tuple = (0.8531, 0.9417, 0.1427, 0.0444)
    ours_tiles: int = 0                                  # strip tiles showing our own faces (set by Config)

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

    def fs(self, frac: float) -> int:
        return max(8, int(round(frac * self.H)))

    def strip_tiles(self) -> list[tuple[int, int, int, int]]:
        x, y, w, h = self.px(self.strip)
        gap = max(1, int(round(self.strip_gap * self.W)))
        tw = (w - gap * (self.strip_n - 1)) // self.strip_n
        return [(x + k * (tw + gap), y, tw, h) for k in range(self.strip_n)]

    def student_boxes(self, n: int) -> list[tuple[int, int, int, int]]:
        k = self.ours_tiles or 1                         # tile 0 mirrors the professor, or our faces
        return self.strip_tiles()[k:k + n]


# --------------------------------------------------------------------------- small drawings


def _ss(w: int, h: int, s: int = 4):
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (w * s, h * s), (0, 0, 0, 0))

    def done():
        return np.asarray(img.resize((w, h), Image.LANCZOS)).copy()
    return img, ImageDraw.Draw(img), done, s


def star(size: int, colour=(255, 255, 255)) -> np.ndarray:
    img, d, done, s = _ss(size, size)
    c, R, r = size * s / 2, size * s / 2, size * s / 5
    pts = [(c + (R if k % 2 == 0 else r) * math.sin(k * math.pi / 5), c - (R if k % 2 == 0 else r) * math.cos(k * math.pi / 5))
           for k in range(10)]
    d.polygon(pts, fill=(*colour, 255))
    return done()


def warn_triangle(size: int) -> np.ndarray:
    img, d, done, s = _ss(size, size)
    S = size * s
    d.polygon([(S / 2, S * 0.06), (S * 0.97, S * 0.92), (S * 0.03, S * 0.92)], fill=(255, 255, 255, 255))
    d.rectangle((S * 0.45, S * 0.34, S * 0.55, S * 0.66), fill=(20, 20, 20, 255))
    d.ellipse((S * 0.44, S * 0.72, S * 0.56, S * 0.84), fill=(20, 20, 20, 255))
    return done()


def ring_logo(size: int) -> np.ndarray:
    img, d, done, s = _ss(size, size)
    S = size * s
    d.ellipse((S * 0.08, S * 0.08, S * 0.92, S * 0.92), outline=(255, 255, 255, 255), width=int(S * 0.12))
    return done()


def close_button(size: int) -> np.ndarray:
    img, d, done, s = _ss(size, size)
    S = size * s
    g = (150, 150, 150, 255)
    d.ellipse((S * 0.05, S * 0.05, S * 0.95, S * 0.95), outline=g, width=max(1, int(S * 0.05)))
    d.line((S * 0.34, S * 0.34, S * 0.66, S * 0.66), fill=g, width=max(1, int(S * 0.06)))
    d.line((S * 0.66, S * 0.34, S * 0.34, S * 0.66), fill=g, width=max(1, int(S * 0.06)))
    return done()


def gutter_icon(kind: str, size: int) -> np.ndarray:
    img, d, done, s = _ss(size, size)
    S = size * s
    g = (138, 138, 138, 255)
    w = max(1, int(S * 0.08))
    if kind == "chat":
        d.rounded_rectangle((S * 0.08, S * 0.12, S * 0.92, S * 0.7), radius=S * 0.15, outline=g, width=w)
        d.polygon([(S * 0.28, S * 0.68), (S * 0.28, S * 0.92), (S * 0.5, S * 0.68)], fill=g)
    elif kind == "list":
        for k, y in enumerate((0.2, 0.5, 0.8)):
            d.ellipse((S * 0.06, S * (y - 0.07), S * 0.2, S * (y + 0.07)), fill=g)
            d.line((S * 0.32, S * y, S * 0.94, S * y), fill=g, width=w)
    else:
        d.polygon([(S * 0.06, S * 0.2), (S * 0.4, S * 0.2), (S * 0.5, S * 0.32), (S * 0.94, S * 0.32),
                   (S * 0.94, S * 0.85), (S * 0.06, S * 0.85)], outline=g, width=w)
    return done()


def meter_icon(kind: str, size: int) -> np.ndarray:
    img, d, done, s = _ss(size, size)
    S = size * s
    col = {"check": (58, 167, 109), "x": (214, 69, 65), "pie": (140, 140, 140)}[kind]
    d.ellipse((0, 0, S - 1, S - 1), fill=(*col, 255))
    w = max(1, int(S * 0.12))
    if kind == "check":
        d.line((S * 0.25, S * 0.52, S * 0.43, S * 0.7, S * 0.76, S * 0.32), fill=(255, 255, 255, 255), width=w)
    elif kind == "x":
        d.line((S * 0.3, S * 0.3, S * 0.7, S * 0.7), fill=(255, 255, 255, 255), width=w)
        d.line((S * 0.7, S * 0.3, S * 0.3, S * 0.7), fill=(255, 255, 255, 255), width=w)
    else:
        d.pieslice((S * 0.18, S * 0.18, S * 0.82, S * 0.82), -90, 135, fill=(230, 230, 230, 255))
    return done()


# The class's nine signals, in panel order (row 1: five, row 2: four), each a flat disc with a
# simple glyph in a lighter tint of the disc (the heart is white). Drawn here as vectors.
SIGNALS = (("smile", (67, 160, 71)), ("sad", (233, 170, 35)), ("point", (240, 125, 40)),
           ("think", (125, 128, 134)), ("laugh", (214, 51, 108)),
           ("wow", (58, 118, 214)), ("heart", (220, 48, 56)), ("clap", (34, 150, 160)),
           ("hand", (148, 158, 48)))
SIGNAL_COLOUR = dict(SIGNALS)
SIGNAL_ALIAS = {"plus1": "smile", "star": "wow", "question": "think", "smile": "smile", "laugh": "laugh",
                "wow": "wow", "heart": "heart", "clap": "clap", "hand": "hand", "sad": "sad",
                "point": "point", "think": "think", "yourturn": "point"}
METER_ALIAS = {"check": 0, "agree": 0, "x": 1, "disagree": 1, "pie": 2, "unsure": 2}


def _face_base(d, S, tint, eyes="dots"):
    w = max(1, int(S * 0.06))
    if eyes == "dots":
        for ex in (0.36, 0.64):
            d.ellipse((S * (ex - 0.055), S * 0.34, S * (ex + 0.055), S * 0.46), fill=tint)
    elif eyes == "squint":
        for ex in (0.36, 0.64):
            d.arc((S * (ex - 0.09), S * 0.33, S * (ex + 0.09), S * 0.47), 200, 340, fill=tint, width=w)
    elif eyes == "round":
        for ex in (0.36, 0.64):
            d.ellipse((S * (ex - 0.075), S * 0.30, S * (ex + 0.075), S * 0.46), outline=tint, width=w)
    return w


def _hand(d, S, tint, x0, y0, sc, fingers=4, point=False):
    """An open palm (or a pointing hand) of scale sc (fraction of S), top-left at (x0, y0)."""
    u = S * sc
    if point:
        d.rounded_rectangle((x0 + u * 0.05, y0 + u * 0.40, x0 + u * 0.70, y0 + u * 0.80), radius=u * 0.14, fill=tint)
        d.rounded_rectangle((x0 + u * 0.55, y0 + u * 0.40, x0 + u * 1.00, y0 + u * 0.55), radius=u * 0.07, fill=tint)
        d.rounded_rectangle((x0 + u * 0.10, y0 + u * 0.18, x0 + u * 0.30, y0 + u * 0.50), radius=u * 0.09, fill=tint)
        return
    fw = u * 0.15
    for k in range(fingers):
        fx = x0 + u * (0.18 + k * 0.17)
        top = y0 + u * (0.12 if k in (1, 2) else 0.2)
        d.rounded_rectangle((fx, top, fx + fw, y0 + u * 0.6), radius=fw / 2, fill=tint)
    d.rounded_rectangle((x0 + u * 0.15, y0 + u * 0.45, x0 + u * 0.85, y0 + u * 0.95), radius=u * 0.2, fill=tint)
    d.polygon([(x0 + u * 0.18, y0 + u * 0.75), (x0, y0 + u * 0.42), (x0 + u * 0.1, y0 + u * 0.38),
               (x0 + u * 0.32, y0 + u * 0.6)], fill=tint)


def signal_disc(kind: str, size: int, lit: float = 0.0) -> np.ndarray:
    """One class signal: a flat coloured disc with a lighter glyph (vector drawing). lit = 1
    brightens it while it fires."""
    col = np.array(SIGNAL_COLOUR[kind], np.float32)
    col = col * (0.86 + 0.14 * lit) + 255 * 0.10 * lit
    disc = tuple(int(v) for v in np.clip(col, 0, 255))
    tint = tuple(int(v) for v in np.clip(col + (255 - col) * 0.62, 0, 255)) + (255,)
    img, d, done, s = _ss(size, size)
    S = size * s
    d.ellipse((0, 0, S - 1, S - 1), fill=disc + (255,))
    if kind == "smile":
        w = _face_base(d, S, tint)
        d.arc((S * 0.28, S * 0.36, S * 0.72, S * 0.74), 20, 160, fill=tint, width=w)
    elif kind == "sad":
        w = _face_base(d, S, tint)
        d.arc((S * 0.30, S * 0.58, S * 0.70, S * 0.86), 200, 340, fill=tint, width=w)
    elif kind == "laugh":
        _face_base(d, S, tint, "squint")
        d.chord((S * 0.27, S * 0.46, S * 0.73, S * 0.80), 0, 180, fill=tint)
    elif kind == "wow":
        w = _face_base(d, S, tint, "round")
        d.ellipse((S * 0.42, S * 0.56, S * 0.58, S * 0.76), outline=tint, width=w)
        for ex in (0.36, 0.64):
            d.line((S * (ex - 0.08), S * 0.24, S * (ex + 0.08), S * 0.21), fill=tint, width=w)
    elif kind == "think":
        w = _face_base(d, S, tint)
        d.line((S * 0.36, S * 0.62, S * 0.60, S * 0.58), fill=tint, width=w)
        d.rounded_rectangle((S * 0.52, S * 0.66, S * 0.80, S * 0.82), radius=S * 0.07, fill=tint)
        d.rounded_rectangle((S * 0.55, S * 0.52, S * 0.64, S * 0.72), radius=S * 0.04, fill=tint)
    elif kind == "heart":
        wh = (255, 255, 255, 255)
        d.ellipse((S * 0.24, S * 0.30, S * 0.52, S * 0.56), fill=wh)
        d.ellipse((S * 0.48, S * 0.30, S * 0.76, S * 0.56), fill=wh)
        d.polygon([(S * 0.255, S * 0.48), (S * 0.745, S * 0.48), (S * 0.5, S * 0.78)], fill=wh)
    elif kind == "clap":
        from PIL import Image, ImageDraw
        for (ax, ang) in ((0.22, 24), (0.45, -24)):          # two palms leaning together
            pad = Image.new("RGBA", (int(S * 0.30), int(S * 0.50)), (0, 0, 0, 0))
            pd_ = ImageDraw.Draw(pad)
            pd_.rounded_rectangle((0, 0, pad.width - 1, pad.height - 1), radius=pad.width * 0.45, fill=tint,
                                  outline=disc + (255,), width=max(2, int(S * 0.035)))
            for fx in (0.3, 0.5, 0.7):                       # finger grooves
                pd_.line((pad.width * fx, pad.height * 0.06, pad.width * fx, pad.height * 0.4),
                         fill=disc + (255,), width=max(1, int(S * 0.02)))
            pad = pad.rotate(ang, expand=True, resample=Image.BICUBIC)
            img.alpha_composite(pad, (int(S * ax), int(S * 0.26)))
        w = max(1, int(S * 0.04))
        for (x1, y1, x2, y2) in ((0.24, 0.22, 0.18, 0.14), (0.5, 0.15, 0.5, 0.06), (0.76, 0.22, 0.82, 0.14)):
            d.line((S * x1, S * y1, S * x2, S * y2), fill=tint, width=w)
    elif kind == "hand":
        _hand(d, S, tint, S * 0.2, S * 0.14, 0.62)
    elif kind == "point":
        _hand(d, S, tint, S * 0.18, S * 0.2, 0.64, point=True)
    return done()


def square_face(img: np.ndarray, side: int, interp: str = "cubic") -> np.ndarray:
    """A square centred on the face: the face sources are face-centred crops (the 48 x 48 model
    output, or a frame with its face_rect applied), so a centre square, scaled, never stretched."""
    import cv2
    h, w = img.shape[:2]
    m = min(h, w)
    sq = np.ascontiguousarray(img[(h - m) // 2:(h - m) // 2 + m, (w - m) // 2:(w - m) // 2 + m])
    it = {"cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4, "nearest": cv2.INTER_NEAREST,
          "linear": cv2.INTER_LINEAR}[interp]
    if m < side // 4 and interp == "cubic":                 # two steps: softer, no ringing
        sq = cv2.resize(sq, (side // 2, side // 2), interpolation=cv2.INTER_CUBIC)
    return cv2.resize(sq, (side, side), interpolation=it)


def gradient_bar(w: int, h: int, alpha: float = 0.62) -> np.ndarray:
    a = (np.linspace(0, 1, h) ** 1.4 * alpha * 255).astype(np.uint8)
    out = np.zeros((h, w, 4), np.uint8)
    out[..., 3] = a[:, None]
    return out


def name_label(name: str, size: int, prof: bool = False, warn: bool = False) -> np.ndarray:
    """White bold sans name, optionally after a star and before a warning triangle."""
    from . import assemble as A
    txt = _text(name, C.font(size, True, "sans"), (255, 255, 255))
    parts = []
    if prof:
        parts.append(star(int(size * 0.95)))
    parts.append(txt)
    if warn:
        parts.append(warn_triangle(int(size * 1.0)))
    gap = max(3, size // 3)
    h = max(p.shape[0] for p in parts)
    w = sum(p.shape[1] for p in parts) + gap * (len(parts) - 1)
    out = np.zeros((h, w, 4), np.uint8)
    x = 0
    for p in parts:
        A.blit(out, p, x, (h - p.shape[0]) // 2)
        x += p.shape[1] + gap
    return out


def _text(text: str, f, colour, bg=None) -> np.ndarray:
    from PIL import Image, ImageDraw
    l, t, r, b = f.getbbox(text)
    asc, desc = f.getmetrics()
    w, h = int(r - min(0, l)) + 2, asc + desc
    img = Image.new("RGBA", (max(1, w), max(1, h)), (0, 0, 0, 0) if bg is None else bg)
    ImageDraw.Draw(img).text((0, 0), text, font=f, fill=colour)
    return np.asarray(img).copy()


# --------------------------------------------------------------------------- static frame


def background(cfg, L: ClassLayout, sp: dict) -> tuple[np.ndarray, dict]:
    from PIL import Image, ImageDraw

    from . import assemble as A
    img = Image.new("RGB", (L.W, L.H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    geo = {}
    # white area, sidebar
    wx, wy, ww, wh = L.px(L.white)
    d.rectangle((wx, wy, wx + ww - 1, wy + wh - 1), fill=WHITE)
    sx, sy, sw, sh = L.px(L.sidebar)
    d.rectangle((sx, sy, sx + sw - 1, sy + sh - 1), fill=SIDEBAR)
    # strip tiles (camera off for the students)
    tiles = L.strip_tiles()
    for (tx, ty, tw, th) in tiles:
        d.rectangle((tx, ty, tx + tw - 1, ty + th - 1), fill=TILE_OFF)
    # poll question geometry (the text itself is drawn per segment in render)
    px_, py_, pwrap = L.poll
    x0, y0, wrapw = int(px_ * L.W), int(py_ * L.H), int(pwrap * L.W)
    tiles_x = min(L.px(b)[0] for b in L.debaters.values())
    wrapw = min(wrapw, tiles_x - int(0.02 * L.W) - x0)          # wrap left of the debater tiles
    geo["poll"] = (x0, y0, wrapw)
    # sidebar headings, meters' tracks, comment box
    f17 = C.font(L.fs(0.0167), False, "sans")
    d.text((sx + int(0.0047 * L.W), int(L.signals_y * L.H)), "Class Signals", font=f17, fill=WHITE)
    d.text((sx + int(0.0047 * L.W), int(L.chat_title_y * L.H)), "Class Chat", font=f17, fill=WHITE)
    bx0, bw_ = sx + int(0.0167 * L.W), int(0.116 * L.W)
    bh = max(6, int(0.0077 * L.H))
    geo["meters"] = []
    for yc in L.meters_y:
        yy = int(yc * L.H)
        d.rounded_rectangle((bx0, yy - bh // 2, bx0 + bw_, yy + bh // 2), radius=bh // 2,
                            outline=(150, 150, 150), width=1)            # an outline-only track
        geo["meters"].append((bx0, yy, bw_, bh))
    ix, iy, iw, ih = L.px(L.input_box)
    d.rectangle((ix, iy, ix + iw, iy + ih), fill=(59, 59, 59), outline=(84, 84, 84), width=1)
    fi = C.font(L.fs(0.0125), False, "sans")
    d.text((ix + 10, iy + (ih - L.fs(0.0125)) // 2 - 1), "Type your comment here", font=fi, fill=(138, 138, 138))
    geo["chat"] = (sx + int(0.0047 * L.W), int((L.chat_title_y + 0.03) * L.H), sw - int(0.0125 * L.W),
                   iy - int(0.012 * L.H))
    out = np.asarray(img).copy()
    # top bar
    tx, ty, tw, th = L.px(L.topbar)
    rs = int(th * 0.74)
    A.blit(out, ring_logo(rs), int(0.0125 * L.W) - rs // 2, ty + (th - rs) // 2)
    title = _text(cfg.title, C.font(L.fs(L.title_font), False, "sans"), (255, 255, 255))
    A.blit(out, title, int(L.title_x * L.W), ty + (th - title.shape[0]) // 2)
    cb = close_button(int(th * 0.5))
    A.blit(out, cb, tx + tw - cb.shape[1] - 6, ty + (th - cb.shape[0]) // 2)
    # gutter icons
    gx, _, gw, _ = L.px(L.gutter)
    gs = int(0.019 * L.H)
    for k, yc in zip(("chat", "list", "folder"), L.gutter_icons, strict=True):
        A.blit(out, gutter_icon(k, gs), gx + (gw - gs) // 2, int(yc * L.H) - gs // 2)
    # student tiles: avatars and names
    warn = set(getattr(cfg, "strip_warn", ()) or ())
    red = set(getattr(cfg, "strip_red", ()) or ())
    for k, (bx, by_, bw, bh2) in enumerate(L.student_boxes(len(cfg.students))):
        name = cfg.students[k]
        av = A.avatar(name, k, int(bh2 * 0.62), A.Path(cfg.student_assets))
        A.blit(out, av, bx + (bw - av.shape[1]) / 2, by_ + bh2 * 0.43 - av.shape[0] / 2)
        lab = name_label(name, L.fs(0.0118), warn=name in warn)
        if name in red:
            out[by_ + bh2 - int(bh2 * 0.2):by_ + bh2, bx:bx + bw] = (200, 40, 40)
        A.blit(out, lab, bx + (bw - lab.shape[1]) / 2, by_ + bh2 - int(0.095 * bh2) - lab.shape[0] + 3)
    # the nine class signals (drawn per frame): row 1 five, row 2 four under row 1's gaps
    names = [k for k, _ in SIGNALS]
    rows = (names[:5], names[5:])
    es = int(L.emoji_d * L.H)
    geo["emoji"] = []
    for kinds, (yc, x0f, _n) in zip(rows, L.emoji_rows, strict=True):
        for j, kind in enumerate(kinds):
            cx = sx + int((x0f + j * L.emoji_step) * L.W)
            geo["emoji"].append((kind, cx, int(yc * L.H), es))
    return out, geo


# --------------------------------------------------------------------------- frames


def render(cfg, pl, tracks, f0: int = 0, f1: int | None = None):
    """Yields RGB frames f0 .. f1 - 1 (1920 x 1080 by default)."""
    import cv2

    from . import assemble as A
    L: ClassLayout = cfg.lay()
    people = list(L.debaters)
    sp = {p: cfg.speaker(p) for p in people}
    names = {p: sp[p].name for p in people}
    bg, geo = background(cfg, L, sp)
    bx, by, bw, bh = L.px(L.banner)
    banner = A.banner_strip(cfg.banner, bw, bh)
    box = {p: L.px(L.debaters[p], even=True) for p in people}
    sig = {p: A.signal_sprite(sp[p].signal) for p in people}
    big_name = {p: name_label(names[p], L.fs(0.0165), prof=(p != cfg.student), warn=sp[p].signal < 3) for p in people}
    grad = {p: gradient_bar(box[p][2], int(box[p][3] * 0.3)) for p in people}
    hand = A.hand_sprite(int(0.045 * L.H))
    toast = A.toast_sprite()
    tiles = L.strip_tiles()
    sboxes = L.student_boxes(len(cfg.students))
    prof = next((p for p in people if p != cfg.student), people[-1])
    mtx, mty, mtw, mth = tiles[0]
    mirror_name = name_label(names[prof], L.fs(0.0118), prof=True, warn=sp[prof].signal < 3)
    mirror_grad = gradient_bar(mtw, int(mth * 0.32))
    # our own faces on the first strip tiles (professor first), each with a small tag line
    ours = [q for q in (prof, cfg.student) if q in (getattr(cfg, "strip_ours", None) or {})]
    strip_tr = {q: A.StripTrack(Path(cfg.strip_ours[q])) for q in ours}
    ours_box = {q: tiles[k] for k, q in enumerate(ours)}
    ours_name = {q: name_label(names[q], L.fs(0.0118), prof=(q == prof), warn=sp[q].signal < 3) for q in ours}
    # the same connection bars on the strip tiles with our own faces (smaller), when cfg.strip_signal
    ours_sig = ({q: cv2.resize(sig[q], None, fx=0.72, fy=0.72, interpolation=cv2.INTER_AREA) for q in ours}
                if getattr(cfg, "strip_signal", True) else {})
    tag_s = (_text(cfg.strip_tag, C.font(L.fs(0.0111), False, "sans"), (235, 235, 235))
             if ours and getattr(cfg, "strip_tag", "") else None)
    tag_m = (_text(cfg.main_tag, C.font(L.fs(0.0120), False, "sans"), (232, 232, 232))
             if ours and getattr(cfg, "main_tag", "") else None)
    strip_cache: dict = {}
    small_sig = {k: signal_disc(k, int(0.026 * L.H)) for k, _ in SIGNALS}
    emo = {(k, lit): signal_disc(k, es, lit) for (k, _cx, _cy, es) in geo["emoji"] for lit in (0.0, 1.0)}
    cnt_font = C.font(L.fs(0.0105), False, "sans")
    digits: dict = {}
    m_icon = {k: meter_icon(k, int(0.016 * L.H)) for k in ("check", "x", "pie")}
    # sidebar counters: scripted and seeded reactions, strip reactions, the student's hand
    sig_events, meter_events = [], []
    for t_, k_ in [(r["t"], r["kind"]) for r in pl.reactions] + [(e["t"], e["kind"]) for e in pl.strip_events] \
            + [(h["t"], "hand") for h in pl.hands]:
        if k_ in METER_ALIAS:
            meter_events.append((t_, METER_ALIAS[k_]))
        elif k_ in SIGNAL_ALIAS:
            sig_events.append((t_, SIGNAL_ALIAS[k_]))
    sig_events.sort()
    meter_events.sort()
    meters0 = list(getattr(cfg, "meters", (0, 0, 1)))
    class_size = max(1, len(cfg.students) + len(people))
    # chat sprites
    cx_, cy_, cw_, cb_ = geo["chat"]
    fch, fchb = C.font(L.fs(0.0125), False, "sans"), C.font(L.fs(0.0125), True, "sans")
    col = {n: A.AVATAR_COLOURS[k % len(A.AVATAR_COLOURS)] for k, n in enumerate(cfg.students)}
    chat_sprites = []
    for m in pl.chat:
        from PIL import Image, ImageDraw
        who, text = str(m["who"]), str(m["text"])
        lh = int(L.fs(0.0125) * 1.35)
        rows = A.wrap(text, fch, cw_ - 8)
        img = Image.new("RGBA", (cw_, lh * (len(rows) + 1) + 6), (0, 0, 0, 0))
        dd = ImageDraw.Draw(img)
        dd.text((0, 0), who, font=fchb, fill=tuple(min(255, c + 70) for c in col.get(who, (160, 160, 160))))
        for k, r in enumerate(rows):
            dd.text((0, lh * (k + 1)), r, font=fch, fill=(220, 220, 220))
        chat_sprites.append(np.asarray(img).copy())
    cap_font, cap_bold = C.font(L.fs(L.caption_font), False, "serif"), C.font(L.fs(L.caption_font), True, "serif")
    prev_font = C.font(L.fs(L.caption_font * 0.9), False, "serif")
    x0, y0, wrapw = geo["poll"]
    cap_h = int(0.40 * L.H)
    cap_cache: dict = {}
    tile_cache: dict = {}
    clock: dict = {}
    n_frames = int(math.ceil(pl.total * cfg.fps - 1e-9))
    f1 = n_frames if f1 is None else min(f1, n_frames)
    # the poll question of each segment, and where its captions start
    fq = C.font(L.fs(L.poll_font), False, "serif")
    polls = []
    for (_ts, title) in pl.topics:
        from PIL import Image, ImageDraw
        rows = A.wrap(title, fq, wrapw)
        lh = int(L.poll_line * L.H)
        img = Image.new("RGBA", (wrapw + 20, lh * len(rows) + 8), (0, 0, 0, 0))
        dd = ImageDraw.Draw(img)
        for k, r in enumerate(rows):
            dd.text((0, k * lh), r, font=fq, fill=TEXT)
        polls.append((np.asarray(img).copy(), y0 + lh * len(rows) + int(0.03 * L.H)))

    def segment_at(t):
        k = 0
        for j, (ts, _title) in enumerate(pl.topics):
            if t >= ts:
                k = j
        return k
    cdx, cdy, cdw, cdh = L.px(L.countdown)
    cdx = min(cdx, min(b[0] for b in box.values()) - int(0.011 * L.W) - cdw)   # left of the tiles
    countdown_s = float(getattr(cfg, "countdown_s", 347))

    def line_at(t):
        last = -1
        for k, (s, e) in enumerate(pl.spans):
            if s <= t < e:
                return k, True
            if t >= e:
                last = k
        return last, False

    def caption(k, n_words):
        key = (k, n_words)
        if key not in cap_cache and any(kk[0] != k for kk in cap_cache):
            cap_cache.clear()                     # one line's sprites at a time: bounded memory
        if key not in cap_cache:
            from PIL import Image, ImageDraw
            img = Image.new("RGBA", (wrapw + 20, cap_h), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            lh = int(L.fs(L.caption_font) * 1.45)
            y = 0
            if k > 0 and segment_at(pl.spans[k - 1][0]) == segment_at(pl.spans[k][0]):
                pv = pl.lines[k - 1]
                rows = A.wrap(f"{names[pv['speaker']]}: {pv['text']}", prev_font, wrapw)
                for r in rows[-2:]:
                    d.text((0, y), r, font=prev_font, fill=(165, 165, 165))
                    y += int(lh * 0.92)
                y += lh // 2
            ln = pl.lines[k]
            head = names[ln["speaker"]] + ": "
            words = ln["text"].split()[:n_words]
            first_w = wrapw - int(cap_bold.getlength(head))
            rows = A.wrap(" ".join(words), cap_font, first_w)
            # re-wrap after the first row at the full width
            if len(rows) > 1:
                rest = " ".join(" ".join(rows[1:]).split())
                rows = rows[:1] + A.wrap(rest, cap_font, wrapw)
            max_rows = max(1, (cap_h - y) // lh)
            if len(rows) > max_rows:
                rows = rows[-max_rows:]
                head = ""
            d.text((0, y), head, font=cap_bold, fill=(68, 68, 68))
            xh = cap_bold.getlength(head)
            for j, r in enumerate(rows):
                d.text((xh if j == 0 else 0, y), r, font=cap_font, fill=(102, 102, 102))
                y += lh
            cap_cache[key] = np.asarray(img).copy()
        return cap_cache[key]

    def tq_of(p, t):
        """The time whose picture the tile shows: the connection's frame rate and freezes."""
        s = sp[p]
        tq = math.floor(t * s.fps + 1e-6) / s.fps
        for a, b in pl.events[p]["freezes"]:
            if a <= t < b:
                return math.floor(a * s.fps + 1e-6) / s.fps
        return tq

    def tile_image(p, t):
        s, ev = sp[p], pl.events[p]
        _, _, tw, th = box[p]
        tq = tq_of(p, t)
        key, src = tracks[p].source(tq)
        cached = tile_cache.get(p)
        if cached and cached[0] == key:
            img = cached[1]
        else:
            img = A.fit_face(src, tw, th, s.interp) if tw != th else square_face(src, tw, s.interp)
            if s.blur > 0:
                img = cv2.GaussianBlur(img, (0, 0), s.blur * th / 240)
            tile_cache[p] = (key, img)
        for bl in ev["blocks"]:
            if bl["t0"] <= t < bl["t1"]:
                img = A.pixelate(img, bl["rects"], bl["block"], int(((t - bl["t0"]) * cfg.fps) % 3) * 3)
        return img

    def digit(n: int, lit: bool) -> np.ndarray:
        key = (n, lit)
        if key not in digits:
            digits[key] = _text(str(n), cnt_font, (235, 235, 235) if lit else (170, 170, 170))
        return digits[key]

    for j in range(f0, f1):
        t = j / cfg.fps
        fr = bg.copy()
        k_line, speaking = line_at(t)
        seg = segment_at(t)
        poll_img, cap_y = polls[seg]
        A.blit(fr, poll_img, x0, y0)
        who = pl.lines[k_line]["speaker"] if speaking else None
        # debater tiles
        prof_img = None
        for p in people:
            x, y, tw, th = box[p]
            img = tile_image(p, t)
            if p == prof:
                prof_img = img
            fr[y:y + th, x:x + tw] = img
            g = grad[p]
            A.blit(fr, g, x, y + th - g.shape[0])
            A.blit(fr, sig[p], x + 10, y + 10)
            nl = big_name[p]
            ny = y + th - int(0.06 * th) - nl.shape[0]
            A.blit(fr, nl, x + (tw - nl.shape[1]) / 2, ny)
            if tag_m is not None:
                A.blit(fr, tag_m, x + (tw - tag_m.shape[1]) / 2, ny - tag_m.shape[0] - 1, 0.92)
            if p == cfg.student:
                for h in pl.hands:
                    if h["t"] <= t < h["t"] + h["dur"]:
                        a = min(1.0, (t - h["t"]) / 0.15, (h["t"] + h["dur"] - t) / 0.15)
                        A.blit(fr, hand, x + tw - hand.shape[1] - 10, y + 10, a)
                        break
            for tt in pl.events[p]["toasts"]:
                if tt <= t < tt + 2.6:
                    a = min(1.0, (t - tt) / 0.2, (tt + 2.6 - t) / 0.3)
                    A.blit(fr, toast, x + (tw - toast.shape[1]) / 2, y + 52, a)
            if who == p:
                fr[y + th - 5:y + th, x:x + tw] = BLUE
        # the first strip tiles: our own faces; else tile 0 mirrors the professor
        for q in ours:
            sx0, sy0, sw0, sh0 = ours_box[q]
            i_, img96 = strip_tr[q].frame(tq_of(q, t))
            if strip_cache.get(q, (None,))[0] != i_:
                strip_cache[q] = (i_, A.fit_face(img96, sw0, sh0, "cubic"))
            fr[sy0:sy0 + sh0, sx0:sx0 + sw0] = strip_cache[q][1]
            if q in ours_sig:
                A.blit(fr, ours_sig[q], sx0 + 6, sy0 + 6)
            A.blit(fr, mirror_grad, sx0, sy0 + sh0 - mirror_grad.shape[0])
            nm = ours_name[q]
            nmy = sy0 + sh0 - int(0.095 * sh0) - nm.shape[0] + 3
            A.blit(fr, nm, sx0 + (sw0 - nm.shape[1]) / 2, nmy)
            if tag_s is not None:
                A.blit(fr, tag_s, sx0 + (sw0 - tag_s.shape[1]) / 2, nmy - tag_s.shape[0], 0.92)
            if who == q:
                fr[sy0 + sh0 - 3:sy0 + sh0, sx0:sx0 + sw0] = BLUE
        if prof_img is not None and not ours:
            mini = cv2.resize(prof_img, (mtw, mth), interpolation=cv2.INTER_AREA)
            fr[mty:mty + mth, mtx:mtx + mtw] = mini
            A.blit(fr, mirror_grad, mtx, mty + mth - mirror_grad.shape[0])
            A.blit(fr, mirror_name, mtx + (mtw - mirror_name.shape[1]) / 2,
                   mty + mth - int(0.095 * mth) - mirror_name.shape[0] + 3)
            if who == prof:
                fr[mty + mth - 3:mty + mth, mtx:mtx + mtw] = BLUE
        # strip events on student tiles
        for ev in pl.strip_events:
            if ev["t"] <= t < ev["t"] + ev["dur"] and ev["tile"] < len(sboxes):
                sx_, sy_, sw_, sh_ = sboxes[ev["tile"]]
                a = min(1.0, (t - ev["t"]) / 0.2, (ev["t"] + ev["dur"] - t) / 0.4)
                spr = small_sig.get(SIGNAL_ALIAS.get(ev["kind"], "smile"), small_sig["smile"])
                A.blit(fr, spr, sx_ + sw_ - spr.shape[1] - 5, sy_ + 5, a)
        # captions under the poll question
        if k_line >= 0:
            s, e = pl.spans[k_line]
            words = pl.lines[k_line]["text"].split()
            if speaking:
                cum = np.cumsum([len(w) + 1 for w in words])
                n_w = int(np.searchsorted(cum, (t - s) / max(1e-6, (e - s) * 0.92) * cum[-1], side="right")) + 1
            else:
                n_w = len(words)
            A.blit(fr, caption(k_line, min(len(words), n_w)), x0, cap_y)
        # countdown pill
        rem = max(0, int(countdown_s - t))
        key = ("cd", rem)
        if key not in clock:
            from PIL import Image, ImageDraw
            pill = Image.new("RGBA", (cdw + 12, cdh + 12), (0, 0, 0, 0))
            dd = ImageDraw.Draw(pill)
            dd.rounded_rectangle((6, 8, cdw + 6, cdh + 8), radius=cdh // 2, fill=(0, 0, 0, 40))
            dd.rounded_rectangle((6, 6, cdw + 5, cdh + 5), radius=cdh // 2, fill=(255, 255, 255, 255),
                                 outline=(225, 225, 225, 255))
            fb = C.font(L.fs(0.0135), True, "sans")
            txt = f"{rem // 60}:{rem % 60:02d} remaining"
            tl = dd.textlength(txt, font=fb)
            dd.text((6 + (cdw - tl) / 2, 6 + (cdh - L.fs(0.0135)) / 2 - 1), txt, font=fb, fill=GREEN)
            clock[key] = np.asarray(pill).copy()
        A.blit(fr, clock[key], cdx - 6, cdy - 6)
        # sidebar: the nine signals with their counts, then the three meters
        past = [k for (te, k) in sig_events if te <= t]
        recent = {k for (te, k) in sig_events if 0 <= t - te < 0.6}
        hand_up = any(h["t"] <= t < h["t"] + h["dur"] for h in pl.hands)
        for (kind, cx, cy, es) in geo["emoji"]:
            lit = kind in recent or (kind == "hand" and hand_up)
            spr = emo[(kind, 1.0 if lit else 0.0)]
            if kind in recent:
                s2 = int(es * 1.18)
                spr = cv2.resize(spr, (s2, s2), interpolation=cv2.INTER_LINEAR)
            A.blit(fr, spr, cx - spr.shape[1] / 2, cy - spr.shape[0] / 2)
            dg = digit(past.count(kind), True)
            A.blit(fr, dg, cx - dg.shape[1] / 2, cy + es / 2 + 3)
        counts = list(meters0)
        for (te, mk) in meter_events:
            if te <= t:
                counts[mk] += 1
        tot = class_size                        # a meter fills with its share of the class
        for (mx, my, mw, mh), c, ic in zip(geo["meters"], counts, ("check", "x", "pie"), strict=True):
            icon = m_icon[ic]
            A.blit(fr, icon, mx - icon.shape[1] - 8, my - icon.shape[0] / 2)
            fill = int((mw - 2) * min(1.0, c / tot))
            if fill > 2:
                cv2.rectangle(fr, (mx + 1, my - mh // 2 + 1), (mx + fill, my + mh // 2 - 1), (200, 200, 200), -1)
            dg = digit(c, True)
            A.blit(fr, dg, mx + mw + 8, my - dg.shape[0] / 2)
        # chat: newest at the bottom, sliding in
        yb = cb_
        shown = [(m, spr) for m, spr in zip(pl.chat, chat_sprites, strict=True) if m["t"] <= t]
        for m, spr in reversed(shown):
            off = (1 - min(1.0, (t - m["t"]) / 0.25)) * spr.shape[0]
            yy = yb - spr.shape[0] + off
            if yy < cy_:
                break
            A.blit(fr, spr, cx_, yy, min(1.0, (t - m["t"]) / 0.25))
            yb -= spr.shape[0] + 6
        # the AI notice last: nothing covers it
        fr[by:by + bh, bx:bx + bw] = banner
        yield fr
