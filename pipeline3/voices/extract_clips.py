"""Clean reference speech of exactly two people, Brady and Watson, cut from Forum class recordings.

Selection (numbers in `Config`; README.md explains each):

1. Own speech. Brady: his own logged microphone events in the main room that carry words
   (`role == "me"`, `room_main`, `word_bearing`). Watson: the professor's turns inferred from
   the transcript (`role == "prof"`, `inferred`; Forum never logs the professor's microphone).
   Each event or turn is trimmed by `edge_trim_s` at both ends.
2. Nobody else. Every other voice event of the class (any room, any role, logged or inferred)
   and every word attributed to anyone else is removed with `margin_s` on both sides; so are
   breakouts. For Brady that removes the professor's inferred turns too.
3. Clips. The person's own words left inside the clean time are grouped at pauses into clips of
   `min_s`-`max_s` seconds (aiming at `target_s`), cut at word boundaries with `pad_s` of
   silence, never reaching a neighbouring word. A clip needs `min_words` words, mean word
   confidence >= `min_conf`, few low-confidence words, a normal speaking rate, no pause over
   `max_inner_pause_s`, and no masked name in its transcript.
4. Classes. Watson: CS156 (section 13536) classes whose main room was detected correctly.
   Brady: the same classes first (same room, same microphone), then his other recent classes.
   A fixed set of classes is held out (`heldout_n` clips, at most `heldout_max_per_class` each);
   the reference set (about `ref_target_s` seconds, at least `ref_min_classes` classes) comes
   only from the others.
5. Audio. Candidates are cut (ffmpeg seeks into the signed lowres URL, audio only, decoded to
   48 kHz mono in memory), measured (level, clipping, an SNR estimate from the quietest frames,
   speech continuity, energy-vs-word-time alignment), filtered and ranked by SNR. A model-free
   voice check (MFCC statistics, per clip and per 3 s window, robust z-score against the
   person's other clips) drops outliers. Kept clips are written as 24 kHz mono 16-bit WAV.

Output (git-ignored): pipeline3/private/voices/clips/{brady,watson}/{ref,heldout}/*.wav and
pipeline3/private/voices/clips/index.parquet (+ index.jsonl): class id, times, duration, words,
confidence, quality numbers and the transcript text of every clip (the reference text some
cloning models need). Rejected audio is never written.

    .venv/bin/python pipeline3/voices/extract_clips.py plan                 # counts only, no audio
    .venv/bin/python pipeline3/voices/extract_clips.py cut                  # both people (~5-8 min)
    .venv/bin/python pipeline3/voices/extract_clips.py cut --person brady   # one person
    .venv/bin/python pipeline3/voices/extract_clips.py check                # numbers of what was kept
    .venv/bin/python pipeline3/voices/extract_clips.py ft-plan|ft-cut|ft-status|ft-finish   # see ft_data.py

Printed: counts, durations, scores and class ids only. Never transcript text, names other than
Brady and Watson, the cookie or signed URLs.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P3 = HERE.parent
REPO = P3.parent
P1_DIR = REPO / "pipeline1"
TABLES_DIR = P1_DIR / "data" / "tables"
OUT_DIR = P3 / "private" / "voices" / "clips"
if str(P3) not in sys.path:
    sys.path.insert(0, str(P3))

from voices import audio  # noqa: E402

BRADY, WATSON = "brady", "watson"
PEOPLE = (BRADY, WATSON)
REF, HELDOUT = "ref", "heldout"
WATSON_COURSE, WATSON_SECTION = "CS156", 13536
# CS156 classes held in a second room: the main room was mis-detected and speaker timing is unreliable
BAD_ROOM = frozenset({104726, 105086, 105090, 105147})
MASK_RE = re.compile(r"\[(?:name|me)\]", re.IGNORECASE)
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"

WORD_COLS = ["class_id", "w_idx", "start_s", "end_s", "text_masked", "conf", "filler", "role",
             "role_event_start_s"]
VOICE_COLS = ["class_id", "role", "start_s", "end_s", "room_main", "inferred", "word_bearing"]


@dataclass(frozen=True)
class Config:
    # who is speaking
    margin_s: float = 1.0            # no other speaker's event or word within this of a clip
    edge_trim_s: float = 0.3         # clips stay this far inside the person's own event or turn
    # clip shape: the words span min_s .. max_s - 2 lead_max_s, so with the leads the clip is min_s .. max_s
    min_s: float = 6.0
    max_s: float = 15.0
    target_s: float = 9.5            # aim for words spanning this long
    lead_s: float = 0.15             # preferred silence before the first and after the last word
    lead_max_s: float = 0.5          # the cut may move at most this far from the first / last word
    min_pause_s: float = 0.2         # clips start and end only at pauses at least this long
    max_inner_pause_s: float = 1.5
    edge_frame_s: float = 0.02       # cut edges: the quietest 20 ms frame near the planned edge ...
    max_edge_rel_db: float = -20.0   # ... must be this far below the clip's speech level
    # transcript
    min_words: int = 12
    min_conf: float = 0.90           # mean word confidence
    low_conf: float = 0.60
    max_low_share: float = 0.10      # share of words below low_conf
    rate_min: float = 1.8            # words per second of speech (first word start to last word end)
    rate_max: float = 4.2
    rate_rel: tuple[float, float] = (0.75, 1.30)   # ... and within this factor of the person's median
    # sets
    ref_target_s: float = 180.0
    ref_min_classes: int = 5
    ref_max_per_class: int = 4
    heldout_n: int = 10
    heldout_classes: int = 5         # held-out clips are spread round-robin over this many classes ...
    heldout_max_per_class: int = 3   # ... (2 each; a 3rd only where a class runs short)
    heldout_every: int = 3           # every 3rd eligible class (preference order) is held out
    heldout_pool: float = 2.5        # ... and more classes until they hold 2.5 candidates per clip needed
    heldout_max_classes: int = 8
    cut_factor: float = 1.8          # candidates cut per clip needed (the rest is the quality ranking)
    # audio
    cut_sr: int = 48000              # decode rate (the source is AAC 48 kHz)
    out_sr: int = 24000              # stored rate
    min_snr_db: float = 15.0         # on snr_open_db (frames where the noise gate is open)
    snr_cap_db: float = 35.0         # ranking: more SNR than this counts the same
    max_clip_share: float = 0.0005
    min_active_dbfs: float = -45.0
    min_sec_active: float = 0.80
    max_gap_s: float = 1.6
    min_align_r0: float = 0.10       # energy must follow the words as cut (a gross check; the
                                     # quiet-edge check is the fine one)
    voice_z_max: float = 3.5         # robust z of a clip's MFCC distance to the person's median
    window_z_max: float = 4.0        # ... and of its worst 3 s window


CFG = Config()


# --------------------------------------------------------------------------- spans


def merge_spans(spans: Iterable[tuple[float, float]], gap: float = 0.0) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted((float(a), float(b)) for a, b in spans):
        if b <= a:
            continue
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def subtract_spans(spans: Iterable[tuple[float, float]], cut: Iterable[tuple[float, float]]
                   ) -> list[tuple[float, float]]:
    cut = merge_spans(cut)
    out = []
    for a, b in merge_spans(spans):
        cur = a
        for c, d in cut:
            if d <= cur or c >= b:
                continue
            if c > cur:
                out.append((cur, c))
            cur = max(cur, d)
        if cur < b:
            out.append((cur, b))
    return out


def short_error(exc: BaseException | str, limit: int = 160) -> str:
    """Error text safe to print: URLs removed, then truncated."""
    text = exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
    text = re.sub(r"(?:https?|s3)://\S+", "<url>", text)
    return text[:limit]


# --------------------------------------------------------------------------- who is who


def own_events(voice: pd.DataFrame, person: str) -> pd.DataFrame:
    if not len(voice):
        return voice
    if person == BRADY:
        m = (voice["role"] == "me") & voice["room_main"].astype(bool) & voice["word_bearing"].astype(bool) \
            & ~voice["inferred"].astype(bool)
    elif person == WATSON:
        m = (voice["role"] == "prof") & voice["inferred"].astype(bool)
    else:
        raise ValueError(person)
    return voice[m.to_numpy()]


def other_events(voice: pd.DataFrame, person: str) -> pd.DataFrame:
    """Everyone else's events, in any room. Brady's own events outside the main room are
    neither (he cannot overlap himself)."""
    if not len(voice):
        return voice
    if person == BRADY:
        m = voice["role"] != "me"
    else:
        m = ~((voice["role"] == "prof") & voice["inferred"].astype(bool))
    return voice[m.to_numpy()]


def own_word_mask(words: pd.DataFrame, person: str) -> np.ndarray:
    if not len(words):
        return np.zeros(0, bool)
    if person == BRADY:
        return (words["role"] == "me").to_numpy()
    return ((words["role"] == "prof") & words["role_event_start_s"].isna()).to_numpy()


def breakout_spans(segments: pd.DataFrame | None, T_end: float) -> list[tuple[float, float]]:
    """[start, next segment start) of every breakout segment (pipeline 1's rule)."""
    if segments is None or not len(segments):
        return []
    s = segments.sort_values("start_s")
    starts = s["start_s"].to_numpy(float)
    ends = np.r_[starts[1:], T_end]
    return [(float(a), float(b)) for a, b, k in zip(starts, ends, s["seg_type"], strict=True) if k == "breakout"]


def blocked_spans(voice: pd.DataFrame, words: pd.DataFrame, person: str, cfg: Config = CFG,
                  breakouts: Sequence[tuple[float, float]] = ()) -> list[tuple[float, float]]:
    """Time no clip may touch: every other speaker's events (any room, any role) and every word
    attributed to anyone else, widened by margin_s on both sides; and breakouts."""
    oth = other_events(voice, person)
    m = cfg.margin_s
    bad = [(a - m, b + m) for a, b in zip(oth["start_s"], oth["end_s"], strict=True)]
    if len(words):
        ow = words[~own_word_mask(words, person)]
        bad += [(a - m, b + m) for a, b in zip(ow["start_s"], ow["end_s"], strict=True)]
    bad += list(breakouts)
    return merge_spans(bad)


def clean_spans(voice: pd.DataFrame, words: pd.DataFrame, person: str, cfg: Config = CFG,
                breakouts: Sequence[tuple[float, float]] = ()) -> list[tuple[float, float]]:
    """Time where only `person` speaks: own events/turns trimmed by edge_trim_s at both ends,
    minus `blocked_spans`."""
    own = own_events(voice, person)
    t = cfg.edge_trim_s
    mine = [(a + t, b - t) for a, b in zip(own["start_s"], own["end_s"], strict=True) if b - a > 2 * t]
    return subtract_spans(mine, blocked_spans(voice, words, person, cfg, breakouts))


# --------------------------------------------------------------------------- clips from words


@dataclass
class Clip:
    """One planned clip. Times are on the master clock (audio pts minus the audio start).
    [lo_s, hi_s] is the widest window the cut may use: outside every blocked span, never
    reaching a word outside the clip, at most lead_max_s beyond the first / last word.
    [start_s, end_s] is the cut: planned with lead_s, then moved to the quietest point in the
    window once the audio is read."""
    class_id: int
    person: str
    lo_s: float
    hi_s: float
    start_s: float
    end_s: float
    speech_start_s: float            # first word start
    speech_end_s: float              # last word end
    n_words: int
    mean_conf: float
    low_share: float
    rate_wps: float
    filler_share: float
    max_pause_s: float
    has_mask: bool
    text: str = field(repr=False)
    words_abs: list[tuple[float, float]] = field(default_factory=list, repr=False)

    @property
    def dur_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def speech_s(self) -> float:
        return self.speech_end_s - self.speech_start_s

    def word_times(self) -> list[tuple[float, float]]:
        """Word times relative to the cut start."""
        return [(round(a - self.start_s, 3), round(b - self.start_s, 3)) for a, b in self.words_abs]


def _chunk_end(starts: np.ndarray, ends: np.ndarray, gap_after: np.ndarray, i: int, j_max: int,
               cfg: Config) -> int | None:
    """The word j (i <= j <= j_max) ending the clip that starts at word i: a pause of at least
    min_pause_s follows j (against the next word of anyone in the class), the words span
    min_s .. max_s - 2 lead_max_s, and the span is closest to target_s."""
    best, best_d = None, math.inf
    hi = cfg.max_s - 2 * cfg.lead_max_s
    for j in range(i, j_max + 1):
        span = ends[j] - starts[i]
        if span > hi:
            break
        if span >= cfg.min_s and gap_after[j] >= cfg.min_pause_s and abs(span - cfg.target_s) < best_d:
            best, best_d = j, abs(span - cfg.target_s)
    return best


def _around(t: float, spans_a: np.ndarray, spans_b: np.ndarray) -> tuple[float, float]:
    """(end of the last blocked span before t, start of the first one after t)."""
    k = np.searchsorted(spans_a, t, side="right") - 1
    before = float(spans_b[k]) if k >= 0 else -math.inf
    after = float(spans_a[k + 1]) if k + 1 < len(spans_a) else math.inf
    return before, after


def clips_from_words(words: pd.DataFrame, clean: Sequence[tuple[float, float]], person: str,
                     class_id: int, cfg: Config = CFG, blocked: Sequence[tuple[float, float]] = ()
                     ) -> list[Clip]:
    """Cut the person's words that lie wholly inside `clean` into clips at pauses. `words` are
    all of the class's words (anyone's): a clip starts after and ends before a pause of at least
    min_pause_s, and its window never reaches a word outside it or a `blocked` span."""
    if not len(words) or not clean:
        return []
    w = words.sort_values(["start_s", "w_idx"], kind="stable").reset_index(drop=True)
    ws, we = w["start_s"].to_numpy(float), w["end_s"].to_numpy(float)
    prev_end = np.r_[-math.inf, np.maximum.accumulate(we)[:-1]]     # latest end of any earlier word
    next_start = np.r_[ws[1:], math.inf]
    gap_before, gap_after = ws - prev_end, next_start - we
    mine = own_word_mask(w, person)
    ca = np.array([a for a, _ in clean])
    cb = np.array([b for _, b in clean])
    k = np.searchsorted(ca, ws, side="right") - 1
    inside = (k >= 0) & (we <= cb[np.clip(k, 0, None)]) & mine
    blk = merge_spans(blocked)
    ba = np.array([a for a, _ in blk])
    bb = np.array([b for _, b in blk])
    out: list[Clip] = []
    idx = np.flatnonzero(inside)
    if not len(idx):
        return out
    # runs: consecutive class words (no foreign word between), same clean span, short pauses
    runs, cur = [], [idx[0]]
    for a, b in zip(idx[:-1], idx[1:], strict=True):
        if b == a + 1 and k[a] == k[b] and ws[b] - we[a] <= cfg.max_inner_pause_s:
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    texts = w["text_masked"].astype(str).to_numpy()
    conf = w["conf"].to_numpy(float)
    filler = w["filler"].fillna(False).astype(bool).to_numpy()
    for run in runs:
        r = np.array(run)
        s, e, ga = ws[r], we[r], gap_after[r]
        i = 0
        while i < len(r):
            j = _chunk_end(s, e, ga, i, len(r) - 1, cfg) if gap_before[r[i]] >= cfg.min_pause_s else None
            if j is None:
                i += 1                                   # no clip can start at this word
                continue
            sel = r[i:j + 1]
            gi, gj = sel[0], sel[-1]
            blk_before, _ = _around(ws[gi], ba, bb)
            _, blk_after = _around(we[gj], ba, bb)
            # the window, rounded inward to the millisecond so rounding never moves it closer
            # to anything it must avoid
            lo = math.ceil(max(ws[gi] - cfg.lead_max_s, blk_before, prev_end[gi]) * 1000) / 1000
            hi = math.floor(min(we[gj] + cfg.lead_max_s, blk_after, next_start[gj]) * 1000) / 1000
            a = math.ceil(max(ws[gi] - cfg.lead_s, (prev_end[gi] + ws[gi]) / 2, lo) * 1000) / 1000
            b = math.floor(min(we[gj] + cfg.lead_s, (we[gj] + next_start[gj]) / 2, hi) * 1000) / 1000
            c = conf[sel]
            pauses = ws[sel[1:]] - we[sel[:-1]]
            text = " ".join(texts[sel])
            speech = we[gj] - ws[gi]
            out.append(Clip(
                class_id=int(class_id), person=person, lo_s=float(lo), hi_s=float(hi),
                start_s=float(a), end_s=float(b),
                speech_start_s=float(ws[gi]), speech_end_s=float(we[gj]), n_words=int(len(sel)),
                mean_conf=round(float(np.nanmean(c)), 4), low_share=round(float(np.mean(c < cfg.low_conf)), 4),
                rate_wps=round(len(sel) / max(speech, 1e-6), 3), filler_share=round(float(filler[sel].mean()), 4),
                max_pause_s=round(float(pauses.max()) if len(pauses) else 0.0, 3),
                has_mask=bool(MASK_RE.search(text)), text=text,
                words_abs=[(float(ws[x]), float(we[x])) for x in sel]))
            i = j + 1
    return out


def transcript_ok(c: Clip, cfg: Config = CFG) -> str:
    """'' when the clip passes the transcript rules, else the first reason it fails."""
    if c.has_mask:
        return "masked name"
    if not (cfg.min_s - 1e-6 <= c.speech_s <= cfg.max_s - 2 * cfg.lead_max_s + 1e-6):
        return "length"
    if c.n_words < cfg.min_words:
        return "few words"
    if c.mean_conf < cfg.min_conf:
        return "confidence"
    if c.low_share > cfg.max_low_share:
        return "low-confidence words"
    if not (cfg.rate_min <= c.rate_wps <= cfg.rate_max):
        return "rate"
    if c.max_pause_s > cfg.max_inner_pause_s:
        return "pause"
    return ""


def class_candidates(class_id: int, voice: pd.DataFrame, words: pd.DataFrame, person: str,
                     cfg: Config = CFG, segments: pd.DataFrame | None = None, T_end: float = math.inf
                     ) -> list[Clip]:
    """Every clip of one class that passes the transcript rules (before the rate check against
    the person's median, which needs all classes)."""
    brk = breakout_spans(segments, T_end)
    clean = clean_spans(voice, words, person, cfg, brk)
    blocked = blocked_spans(voice, words, person, cfg, brk)
    return [c for c in clips_from_words(words, clean, person, class_id, cfg, blocked) if not transcript_ok(c, cfg)]


def rate_filter(clips: list[Clip], cfg: Config = CFG) -> list[Clip]:
    """Keep clips whose speaking rate is within cfg.rate_rel of the person's median."""
    if not clips:
        return clips
    med = float(np.median([c.rate_wps for c in clips]))
    lo, hi = cfg.rate_rel
    return [c for c in clips if lo * med <= c.rate_wps <= hi * med]


# --------------------------------------------------------------------------- sets


def split_classes(order: Sequence[int], counts: dict[int, int], cfg: Config = CFG) -> tuple[list[int], list[int]]:
    """(reference classes, held-out classes), disjoint. `order` is the preference order (best
    first). Held out: every `heldout_every`-th class with at least 2 candidates, counted from
    the second, until there are `heldout_classes` and they hold heldout_pool candidates per
    held-out clip needed (at most heldout_max_classes). If that would leave fewer than
    ref_min_classes reference classes, held-out classes are taken from the end of `order`
    instead."""
    usable = [c for c in order if counts.get(c, 0) >= 1]
    need = max(cfg.heldout_classes, math.ceil(cfg.heldout_n / cfg.heldout_max_per_class))
    pool = [c for c in usable if counts.get(c, 0) >= 2] or usable
    held: list[int] = []

    def enough() -> bool:
        return len(held) >= cfg.heldout_max_classes or (
            len(held) >= need and sum(counts.get(c, 0) for c in held) >= cfg.heldout_pool * cfg.heldout_n)

    for i, c in enumerate(pool):
        if enough():
            break
        if i % cfg.heldout_every == 1:
            held.append(c)
    for c in reversed(pool):                         # the stride ran out: least preferred classes next
        if enough():
            break
        if c not in held:
            held.append(c)
    ref = [c for c in usable if c not in held]
    if len(ref) < cfg.ref_min_classes:
        held = [c for c in reversed(usable)][:need]
        ref = [c for c in usable if c not in held]
    return ref, held


def pick(items: list, tiers: Sequence[Sequence[int]], max_per_class: int, total_s: float | None = None,
         n: int | None = None, key: Callable = lambda c: -c.mean_conf,
         clip_of: Callable = lambda x: x) -> list:
    """Fill tier by tier (a tier is a list of classes, best first): within a tier, round-robin
    over its classes taking each class's best item by `key`, at most max_per_class per class;
    the next tier is opened only when the current one is used up. Stops at total_s seconds or
    n items. `clip_of(item)` gives the item's Clip."""
    out: list = []
    got = 0.0

    def full() -> bool:
        return (n is not None and len(out) >= n) or (total_s is not None and got >= total_s)

    for tier in tiers:
        by = {c: sorted([x for x in items if clip_of(x).class_id == c], key=key) for c in tier}
        for r in range(max_per_class):
            for c in tier:
                if full():
                    return out
                if len(by[c]) > r:
                    out.append(by[c][r])
                    got += clip_of(by[c][r]).dur_s
    return out


def tiers_within(tiers: Sequence[Sequence[int]], keep: Iterable[int]) -> list[list[int]]:
    keep = set(keep)
    return [[c for c in t if c in keep] for t in tiers]


# --------------------------------------------------------------------------- tables


def class_table(tables_dir: Path = TABLES_DIR) -> pd.DataFrame:
    return pd.read_parquet(tables_dir / "classes.parquet",
                           columns=["class_id", "section_id", "course_code", "term", "semester_idx", "date",
                                    "T_end_s", "eps_F_s", "cal_status"])


def eligible_tiers(classes: pd.DataFrame, person: str, voice_counts: dict[int, int], brady_terms: int = 1,
                   watson_courses: tuple[str, ...] = ()) -> list[list[int]]:
    """Classes in preference tiers, most recent first within each. Watson: one tier, CS156
    section 13536 with the main room detected. Brady: the same CS156 classes (same room and
    microphone as Watson's), then his other classes of that term, then the term before."""
    c = classes[classes["class_id"].isin(list(voice_counts)) & ~classes["class_id"].isin(list(BAD_ROOM))]
    c = c[c["cal_status"].isin(["ok", "piecewise"])]
    cs = c[(c["course_code"] == WATSON_COURSE) & (c["section_id"] == WATSON_SECTION)]
    first = cs.sort_values("date", ascending=False)["class_id"].astype(int).tolist()
    if person == WATSON:                       # optionally his other course(s) as a second tier
        more = [c[c["course_code"] == k].sort_values("date", ascending=False)["class_id"].astype(int).tolist()
                for k in watson_courses]
        return [first] + [t for t in more if t]
    rest = c[~c["class_id"].isin(first)]
    tiers = [first]
    for sem in sorted(rest["semester_idx"].dropna().unique(), reverse=True)[:brady_terms]:
        tiers.append(rest[rest["semester_idx"] == sem].sort_values("date", ascending=False)["class_id"]
                     .astype(int).tolist())
    return [t for t in tiers if t]


def read_filtered(path: Path, columns: Sequence[str], class_ids: Sequence[int]) -> pd.DataFrame:
    """Rows of the given classes, one row group at a time (keeps memory low on the big tables)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    f = pq.ParquetFile(path)
    want = pa.array([int(c) for c in class_ids], pa.int64())
    parts = []
    for i in range(f.num_row_groups):
        m = pc.is_in(f.read_row_group(i, columns=["class_id"]).column(0), value_set=want)
        if not pc.any(m).as_py():
            continue
        for batch in f.iter_batches(batch_size=65536, row_groups=[i], columns=list(columns)):
            keep = pc.is_in(batch.column(batch.schema.get_field_index("class_id")), value_set=want)
            if pc.any(keep).as_py():
                parts.append(pa.Table.from_batches([batch]).filter(keep))
    if not parts:
        return f.schema_arrow.empty_table().select(list(columns)).to_pandas()
    return pa.concat_tables(parts).to_pandas()


def load(class_ids: Sequence[int], tables_dir: Path = TABLES_DIR, word_cols: Sequence[str] = WORD_COLS
         ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ids = [int(c) for c in class_ids]
    voice = read_filtered(tables_dir / "voice.parquet", VOICE_COLS, ids)
    words = read_filtered(tables_dir / "words.parquet", word_cols, ids)
    segs = read_filtered(tables_dir / "segments.parquet", ["class_id", "start_s", "seg_type"], ids)
    return voice, words, segs


def candidates(person: str, cfg: Config = CFG, tables_dir: Path = TABLES_DIR, brady_terms: int = 1,
               watson_courses: tuple[str, ...] = ()) -> tuple[list[Clip], list[list[int]]]:
    """All candidate clips of a person, and the classes in preference tiers (Brady: his CS156
    classes, then `brady_terms` terms of his other classes, newest first)."""
    classes = class_table(tables_dir)
    v = pd.read_parquet(tables_dir / "voice.parquet", columns=["class_id", "role", "room_main", "inferred"])
    if person == BRADY:
        v = v[(v["role"] == "me") & v["room_main"].astype(bool)]
    else:
        v = v[(v["role"] == "prof") & v["inferred"].astype(bool)]
    counts = v.groupby("class_id").size().to_dict()
    del v
    tiers = eligible_tiers(classes, person, counts, brady_terms, watson_courses)
    order = [c for t in tiers for c in t]
    out: list[Clip] = []
    T = classes.set_index("class_id")["T_end_s"].to_dict()
    for i in range(0, len(order), 12):                 # a dozen classes at a time (memory)
        part = order[i:i + 12]
        voice, words, segs = load(part, tables_dir)
        for cid in part:
            out += class_candidates(cid, voice[voice["class_id"] == cid], words[words["class_id"] == cid],
                                    person, cfg, segs[segs["class_id"] == cid], float(T.get(cid) or math.inf))
        del voice, words, segs
    return rate_filter(out, cfg), tiers


# --------------------------------------------------------------------------- audio from Forum


class Recording:
    """One class's lowres recording: signed URL fetched fresh (reused for at most reuse_s),
    probed once for the audio start. Nothing here prints or stores the URL."""

    def __init__(self, class_id: int, client, reuse_s: float = 120.0):
        self.class_id, self.client, self.reuse_s = int(class_id), client, reuse_s
        self._url, self._at = None, -math.inf
        self.media: dict | None = None

    def url(self) -> str:
        if self._url is None or time.monotonic() - self._at > self.reuse_s:
            u = self.client.recording_urls(self.class_id).get("lowres")
            if not u:
                raise RuntimeError(f"class {self.class_id}: no lowres recording")
            self._url, self._at = u, time.monotonic()
        return self._url

    def probe(self) -> dict:
        if self.media is None:
            hands = _hands()
            self.media = hands.probe(self.url())
        return self.media

    def seek_for(self, t: float) -> float:
        """Input seek position for master-clock time t (pipeline 1: pts = t + a_start, and an
        input -ss is relative to the container's start time)."""
        m = self.probe()
        a = float(m.get("a_start") or 0.0)
        f = m.get("fmt_start")
        return t + a - (a if f is None else float(f))

    def cut(self, t0: float, dur: float, sr: int = 48000, timeout_s: float = 90.0) -> np.ndarray:
        seek = self.seek_for(t0)
        if seek < 0:
            raise RuntimeError("clip before the recording start")
        url = self.url()
        cmd = [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error",
               "-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "10", "-rw_timeout", "30000000",
               "-ss", f"{seek:.3f}", "-t", f"{dur:.3f}", "-i", url,
               "-map", "0:a:0", "-vn", "-sn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            raise RuntimeError("ffmpeg timed out") from None
        if proc.returncode != 0:
            raise RuntimeError(short_error(f"ffmpeg exit {proc.returncode}: "
                                           + proc.stderr.decode("utf-8", "replace").replace(url, "<url>")[-200:]))
        x = np.frombuffer(proc.stdout, "<i2").astype(np.float32) / 32768.0
        if len(x) < 0.9 * dur * sr:
            raise RuntimeError(f"short read ({len(x) / sr:.2f} of {dur:.2f} s)")
        return x


    def download_audio(self, dest: Path, timeout_s: float = 900.0) -> "LocalAudio":
        """The class's audio track only (stream copy, no re-encode) into `dest`. Output times start
        at 0 = the audio stream's first sample = the master clock's 0."""
        url = self.url()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        cmd = [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
               "-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "10", "-rw_timeout", "30000000",
               "-i", url, "-map", "0:a:0", "-vn", "-sn", "-c:a", "copy", "-f", "mp4", str(tmp)]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            tmp.unlink(missing_ok=True)
            raise RuntimeError("audio download timed out") from None
        if proc.returncode != 0:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(short_error(f"ffmpeg exit {proc.returncode}: "
                                           + proc.stderr.decode("utf-8", "replace").replace(url, "<url>")[-200:]))
        tmp.replace(dest)
        return LocalAudio(dest)


class LocalAudio:
    """A downloaded audio track; cut() mirrors Recording.cut on the same clock."""

    def __init__(self, path: Path, offset_s: float = 0.0):
        self.path, self.offset_s = Path(path), offset_s

    def cut(self, t0: float, dur: float, sr: int = 48000, timeout_s: float = 60.0) -> np.ndarray:
        seek = t0 + self.offset_s
        if seek < 0:
            raise RuntimeError("clip before the recording start")
        cmd = [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-ss", f"{seek:.3f}", "-t", f"{dur:.3f}",
               "-i", str(self.path), "-map", "0:a:0", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-acodec",
               "pcm_s16le", "pipe:1"]
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_s, check=False)
        if proc.returncode != 0:
            raise RuntimeError(short_error(proc.stderr.decode("utf-8", "replace")[-200:]))
        x = np.frombuffer(proc.stdout, "<i2").astype(np.float32) / 32768.0
        if len(x) < 0.9 * dur * sr:
            raise RuntimeError(f"short read ({len(x) / sr:.2f} of {dur:.2f} s)")
        return x


def _hands():
    if str(P1_DIR) not in sys.path:
        sys.path.insert(0, str(P1_DIR))
    from oncue import hands
    return hands


def forum_client():
    """ForumClient with the cookie loaded the way pipeline 1 does it (pipeline1/.env, which links
    to ~/.minerva/.env). The cookie only ever goes to forum.minerva.edu."""
    return _hands()._forum_client()


# --------------------------------------------------------------------------- checks on cut audio


def refine_edges(x: np.ndarray, sr: int, speech_a: float, speech_b: float, cfg: Config = CFG
                 ) -> tuple[float, float]:
    """Cut points (s, relative to x) in the quietest place before the first word and after the
    last one. x spans the clip's allowed window; speech_a / speech_b are the first word's start
    and the last word's end relative to it. Among 20 ms frames within 3 dB of the quietest one,
    the one nearest lead_s from the speech is chosen."""
    f = cfg.edge_frame_s
    hop = 0.005
    p = audio.db(audio.frame_power(x, sr, f, hop))
    centre = np.arange(len(p)) * hop + f / 2

    def best(mask: np.ndarray, target: float, default: float) -> float:
        k = np.flatnonzero(mask)
        if not len(k):
            return default
        near = k[p[k] <= p[k].min() + 3.0]
        return float(centre[near[np.argmin(np.abs(centre[near] - target))]])

    a = best(centre <= speech_a, speech_a - cfg.lead_s, 0.0)
    b = best((centre >= speech_b) & (centre <= len(x) / sr - f / 2), speech_b + cfg.lead_s, len(x) / sr)
    return a, b


def audio_ok(q: dict, cfg: Config = CFG) -> str:
    if not (cfg.min_s - 1e-6 <= q["dur_s"] <= cfg.max_s + 1e-6):
        return "length after cut"
    if q["clip_share"] > cfg.max_clip_share:
        return "clipping"
    if not q["active_dbfs"] >= cfg.min_active_dbfs:
        return "quiet"
    if not q["edge_rel_db"] <= cfg.max_edge_rel_db:
        return "cut inside speech"
    if q["snr_open_db"] < cfg.min_snr_db:
        return "snr"
    if q["sec_active"] < cfg.min_sec_active:
        return "speech does not continue"
    if q["max_gap_s"] > cfg.max_gap_s:
        return "long silence"
    if not q.get("align_r0", 1.0) >= cfg.min_align_r0:
        return "energy does not follow the words"
    return ""


def quality_key(q: dict, c: Clip, cfg: Config = CFG) -> tuple[float, float]:
    """Ranking among clips that passed every check (smaller is better): the SNR with the gate
    open, capped at snr_cap_db and rounded to 1 dB, then the transcript's mean confidence."""
    return (-round(min(q["snr_open_db"], cfg.snr_cap_db)), -c.mean_conf)


def robust_z(d: np.ndarray) -> np.ndarray:
    med = np.median(d)
    mad = np.median(np.abs(d - med)) * 1.4826
    return (d - med) / max(mad, 1e-9)


def voice_outliers(clip_feats: np.ndarray, window_feats: list[np.ndarray], cfg: Config = CFG
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Model-free voice check within one person's clips. Features are standardised over the
    person's clips; each clip's distance to the median clip, and its worst 3 s window's distance,
    become robust z-scores. Returns (clip z, worst-window z, outlier mask)."""
    X = np.asarray(clip_feats, np.float64)
    mu, sd = np.nanmedian(X, 0), np.nanstd(X, 0) + 1e-9
    Z = (X - mu) / sd
    d = np.sqrt(np.nansum(Z ** 2, 1))
    wd = [np.sqrt(np.nansum(((W - mu) / sd) ** 2, 1)) for W in window_feats]
    flat = np.concatenate(wd) if wd else np.zeros(0)
    med, mad = (np.median(flat), np.median(np.abs(flat - np.median(flat))) * 1.4826) if len(flat) else (0.0, 1.0)
    wz = np.array([float(((w - med) / max(mad, 1e-9)).max()) for w in wd]) if wd else np.zeros(len(d))
    cz = robust_z(d) if len(d) > 2 else np.zeros(len(d))
    return cz, wz, (cz > cfg.voice_z_max) | (wz > cfg.window_z_max)


# --------------------------------------------------------------------------- the run


def clip_id(c: Clip) -> str:
    return f"{c.person}_{c.class_id}_{int(round(c.start_s * 1000)):08d}"


def measure_clip(src, c: Clip, cfg: Config = CFG) -> dict:
    """Read the clip's allowed window from `src` (anything with .cut(t0, dur, sr)), move the edges
    to the quietest points (refine_edges), measure, and keep the audio (24 kHz, 10 ms fades) if
    every audio check passes. Returns {"clip", "audio", "q", "reason"} ('' when kept)."""
    sr = cfg.cut_sr
    r = {"clip": c, "audio": None, "q": {}, "reason": ""}
    try:
        win = src.cut(c.lo_s, c.hi_s - c.lo_s, sr)
        a, b = refine_edges(win, sr, c.speech_start_s - c.lo_s, c.speech_end_s - c.lo_s, cfg)
        c.start_s = min(math.ceil((c.lo_s + a) * 1000) / 1000, c.hi_s)
        c.end_s = max(math.floor((c.lo_s + b) * 1000) / 1000, c.start_s)
        x48 = win[int(round(a * sr)):int(round(b * sr))]
        q = audio.quality(x48, sr, c.word_times())
        r["q"] = q
        r["reason"] = audio_ok(q, cfg)
        if not r["reason"]:
            r["audio"] = audio.fade(audio.resample(x48, sr, cfg.out_sr), cfg.out_sr, 10)
    except Exception as exc:  # noqa: BLE001 - one clip must not stop the run
        r["reason"] = "cut failed: " + short_error(exc, 120)
    return r


def cut_and_measure(clips: list[Clip], client, cfg: Config = CFG, log=print,
                    deadline: float = math.inf) -> list[dict]:
    """measure_clip for every clip, grouped by class, seeking into the class's signed URL."""
    out = []
    by_class: dict[int, list[Clip]] = {}
    for c in clips:
        by_class.setdefault(c.class_id, []).append(c)
    for cid, cs in by_class.items():
        if time.monotonic() > deadline:
            log(f"  time budget reached; {len(cs)} clips of class {cid} and later classes not cut")
            break
        rec = Recording(cid, client)
        t0 = time.monotonic()
        recs = [measure_clip(rec, c, cfg) for c in cs]
        out += recs
        log(f"  class {cid}: cut {len(cs)}, {sum(not r['reason'] for r in recs)} pass the audio checks "
            f"({time.monotonic() - t0:.0f} s)")
    return out


def index_row(r: dict, split: str, cfg: Config = CFG) -> dict:
    c: Clip = r["clip"]
    q = r["q"]
    return {"clip_id": clip_id(c), "person": c.person, "split": split, "class_id": c.class_id,
            "file": f"{c.person}/{split}/{clip_id(c)}.wav", "sr": cfg.out_sr,
            "start_s": c.start_s, "end_s": c.end_s, "dur_s": round(c.dur_s, 3),
            "speech_start_s": round(c.speech_start_s, 3), "speech_end_s": round(c.speech_end_s, 3),
            "n_words": c.n_words, "mean_conf": c.mean_conf, "low_share": c.low_share, "rate_wps": c.rate_wps,
            "filler_share": c.filler_share, "max_pause_s": c.max_pause_s,
            **{k: q.get(k) for k in ("rms_dbfs", "active_dbfs", "peak_dbfs", "clip_share", "noise_dbfs", "snr_db",
                                     "snr_open_db", "gate_share", "active_share", "sec_active", "max_gap_s",
                                     "edge_rel_db", "rolloff99_hz", "hf_share_12k",
                                     "align_r0", "align_rmax", "align_lag_s")},
            "voice_z": r.get("voice_z"), "window_z": r.get("window_z"), "p_watson": r.get("p_watson"),
            "text": c.text}


def measure_person(person: str, client, cfg: Config = CFG, log=print, budget_s: float = 420.0) -> dict:
    """Select one person's candidates, cut more than needed, run the audio checks and the
    within-person voice check. Audio stays in memory; nothing is written."""
    t_start = time.monotonic()
    clips, tiers = candidates(person, cfg)
    order = [c for t in tiers for c in t]
    counts = {c: sum(1 for x in clips if x.class_id == c) for c in order}
    ref_classes, held_classes = split_classes(order, counts, cfg)
    log(f"{person}: {len(clips)} candidate clips in {sum(1 for v in counts.values() if v)} classes; "
        f"held-out classes {len(held_classes)}, reference classes {len(ref_classes)}")
    rank = lambda c: -c.mean_conf  # noqa: E731
    want_ref = pick(clips, tiers_within(tiers, ref_classes), cfg.ref_max_per_class + 2,
                    total_s=cfg.ref_target_s * cfg.cut_factor, key=rank)
    want_held = pick(clips, [held_classes], cfg.heldout_max_per_class + 1,
                     n=int(math.ceil(cfg.heldout_n * cfg.heldout_pool)), key=rank)
    log(f"{person}: cutting {len(want_ref)} reference and {len(want_held)} held-out candidates")
    recs = cut_and_measure(want_ref + want_held, client, cfg, log, t_start + budget_s)
    ok = [r for r in recs if not r["reason"]]
    if len(ok) >= 5:                                 # model-free voice check within the person
        feats = np.stack([audio.mfcc_stats(r["audio"], cfg.out_sr) for r in ok])
        wins = [audio.window_stats(r["audio"], cfg.out_sr) for r in ok]
        cz, wz, bad = voice_outliers(feats, wins, cfg)
        for r, z1, z2, f, x in zip(ok, cz, wz, bad, feats, strict=True):
            r["voice_z"], r["window_z"], r["feat"] = round(float(z1), 3), round(float(z2), 3), x
            if f:
                r["reason"], r["audio"] = "voice outlier", None
    return {"person": person, "candidates": len(clips), "tiers": tiers, "ref_classes": ref_classes,
            "held_classes": held_classes, "recs": recs, "t_start": t_start}


def who_check(states: list[dict], cfg: Config = CFG) -> dict:
    """Brady against Watson on every clip that passed so far: logistic regression on MFCC
    statistics, leave-one-class-out (a clip is scored by a model that never saw its class). A
    clip scored as the other person is dropped. Model-free and crude (channel and content leak
    in), so it is a filter, not a proof; the pod repeats the check with a speaker-verification
    model."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    recs = [r for st in states for r in st["recs"] if not r["reason"] and r.get("feat") is not None]
    y = np.array([int(r["clip"].person == WATSON) for r in recs])
    if len(set(y)) < 2 or len(recs) < 10:
        return {"n": len(recs), "skipped": "needs both people"}
    X = np.stack([r["feat"] for r in recs])
    grp = np.array([r["clip"].class_id for r in recs])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    pr = cross_val_predict(model, X, y, groups=grp, cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]
    wrong = 0
    for r, p, t in zip(recs, pr, y, strict=True):
        r["p_watson"] = round(float(p), 4)
        if (p >= 0.5) != bool(t):
            r["reason"], r["audio"] = "who-check", None
            wrong += 1
    return {"n": int(len(recs)), "accuracy": round(1 - wrong / len(recs), 4), "dropped": wrong}


def finish_person(st: dict, cfg: Config = CFG, out_dir: Path = OUT_DIR) -> dict:
    """Pick the final sets from the clips that passed everything, write them, summarise."""
    person, recs = st["person"], st["recs"]
    ok = [r for r in recs if not r["reason"]]
    qkey = lambda r: quality_key(r["q"], r["clip"], cfg)  # noqa: E731
    clip_of = lambda r: r["clip"]  # noqa: E731
    held = pick([r for r in ok if r["clip"].class_id in st["held_classes"]], [st["held_classes"]],
                cfg.heldout_max_per_class, n=cfg.heldout_n, key=qkey, clip_of=clip_of)
    ref = pick([r for r in ok if r["clip"].class_id in st["ref_classes"]],
               tiers_within(st["tiers"], st["ref_classes"]), cfg.ref_max_per_class,
               total_s=cfg.ref_target_s, key=qkey, clip_of=clip_of)
    clear_person(person, out_dir)
    rows = []
    for split, rs in ((REF, ref), (HELDOUT, held)):
        (out_dir / person / split).mkdir(parents=True, exist_ok=True)
        for r in rs:
            row = index_row(r, split, cfg)
            audio.write_wav(out_dir / row["file"], r["audio"], cfg.out_sr)
            rows.append(row)
    reasons: dict[str, int] = {}
    for r in recs:
        if r["reason"]:
            k = r["reason"].split(":")[0]
            reasons[k] = reasons.get(k, 0) + 1
    kept = {id(r) for r in ref + held}
    summary = {"person": person, "candidates": st["candidates"], "cut": len(recs), "dropped": reasons,
               "passed_not_needed": sum(1 for r in ok if id(r) not in kept),
               "ref": {"clips": len(ref), "seconds": round(sum(r["clip"].dur_s for r in ref), 1),
                       "classes": len({r["clip"].class_id for r in ref})},
               "heldout": {"clips": len(held), "seconds": round(sum(r["clip"].dur_s for r in held), 1),
                           "classes": len({r["clip"].class_id for r in held})},
               "ref_classes_planned": st["ref_classes"], "heldout_classes_planned": st["held_classes"],
               "wall_s": round(time.monotonic() - st["t_start"], 1)}
    return {"rows": rows, "summary": summary}


def write_index(rows: list[dict], person: str, out_dir: Path = OUT_DIR) -> Path:
    """Replace this person's rows in index.parquet / index.jsonl (other person's rows kept)."""
    p = out_dir / "index.parquet"
    df = pd.DataFrame(rows)
    if p.exists():
        old = pd.read_parquet(p)
        old = old[old["person"] != person]
        df = pd.concat([old, df], ignore_index=True) if len(old) else df
    df = df.sort_values(["person", "split", "class_id", "start_s"]).reset_index(drop=True)
    tmp = p.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(p)
    with open(out_dir / "index.jsonl", "w") as f:
        for r in df.to_dict("records"):
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
    return p


def clear_person(person: str, out_dir: Path = OUT_DIR) -> None:
    d = out_dir / person
    if d.exists():
        shutil.rmtree(d)


# --------------------------------------------------------------------------- summaries (numbers only)


def describe(df: pd.DataFrame) -> dict:
    out = {}
    for (person, split), g in df.groupby(["person", "split"]):
        out[f"{person}/{split}"] = {
            "clips": int(len(g)), "minutes": round(float(g["dur_s"].sum()) / 60, 2),
            "classes": int(g["class_id"].nunique()),
            "dur_s": [round(float(g["dur_s"].min()), 1), round(float(g["dur_s"].max()), 1)],
            "words": [int(g["n_words"].min()), int(g["n_words"].max())],
            "mean_conf": [round(float(g["mean_conf"].min()), 3), round(float(g["mean_conf"].max()), 3)],
            "rate_wps": [round(float(g["rate_wps"].min()), 2), round(float(g["rate_wps"].max()), 2)],
            "snr_db": [round(float(g["snr_db"].min()), 1), round(float(g["snr_db"].max()), 1)],
            "snr_open_db": [round(float(g["snr_open_db"].min()), 1), round(float(g["snr_open_db"].max()), 1)],
            "gate_share": [round(float(g["gate_share"].min()), 3), round(float(g["gate_share"].max()), 3)],
            "edge_rel_db_max": round(float(g["edge_rel_db"].max()), 1),
            "active_dbfs": [round(float(g["active_dbfs"].min()), 1), round(float(g["active_dbfs"].max()), 1)],
            "peak_dbfs": [round(float(g["peak_dbfs"].min()), 1), round(float(g["peak_dbfs"].max()), 1)],
            "clip_share_max": float(g["clip_share"].max()),
            "rolloff99_hz": [round(float(g["rolloff99_hz"].min())), round(float(g["rolloff99_hz"].max()))],
            "hf_share_12k_max": round(float(g["hf_share_12k"].max()), 5),
            "align_lag_s": [round(float(g["align_lag_s"].min()), 2), round(float(g["align_lag_s"].max()), 2)],
            "voice_z_max": round(float(g["voice_z"].max()), 2), "window_z_max": round(float(g["window_z"].max()), 2),
            "p_watson": [round(float(g["p_watson"].min()), 3), round(float(g["p_watson"].max()), 3)]
            if g["p_watson"].notna().any() else None,
        }
    return out


def nearest_other(df: pd.DataFrame, cfg: Config = CFG, tables_dir: Path = TABLES_DIR) -> dict:
    """For every indexed clip, the distance (s) from [start_s, end_s] to the nearest other
    speaker's voice event or word, recomputed from Pipeline 1's tables. Also the number of the
    person's own words inside the clip that are not in the clip's transcript (0 expected)."""
    dists, stray = [], 0
    cols = [c for c in WORD_COLS if c not in ("text_masked", "conf", "filler")]
    for cid, g in df.groupby("class_id"):
        voice, words, segs = load([int(cid)], tables_dir, cols)
        for r in g.itertuples():
            oth = other_events(voice, r.person)
            ow = words[~own_word_mask(words, r.person)]
            sa = np.r_[oth["start_s"].to_numpy(float), ow["start_s"].to_numpy(float)]
            sb = np.r_[oth["end_s"].to_numpy(float), ow["end_s"].to_numpy(float)]
            gap = np.maximum(sa - r.end_s, r.start_s - sb)       # <0 means overlap
            dists.append(float(gap.min()) if len(gap) else math.inf)
            own = words[own_word_mask(words, r.person)]
            inside = ((own["start_s"] < r.end_s) & (own["end_s"] > r.start_s)).sum()
            stray += int(inside) - int(r.n_words)
        del voice, words, segs
    d = np.array(dists)
    return {"min": round(float(d.min()), 3) if len(d) else None, "median": round(float(np.median(d)), 3) if len(d) else None,
            "n_below_margin": int((d < cfg.margin_s - 1e-6).sum()), "own_words_not_in_transcript": stray}


def check_index(out_dir: Path = OUT_DIR, cfg: Config = CFG) -> dict:
    """Re-read the written clips: files present, rates and durations as indexed, the held-out
    classes disjoint from the reference classes, and a model-free Brady-vs-Watson check
    (leave-one-class-out logistic regression on MFCC statistics). Numbers only."""
    df = pd.read_parquet(out_dir / "index.parquet")
    res: dict = {"sets": describe(df), "problems": []}
    res["nearest_other_speaker_s"] = nearest_other(df, cfg)
    if res["nearest_other_speaker_s"]["min"] < cfg.margin_s - 1e-6:
        res["problems"].append("a clip comes closer than margin_s to another speaker")
    for person, g in df.groupby("person"):
        ref = set(g.loc[g["split"] == REF, "class_id"])
        held = set(g.loc[g["split"] == HELDOUT, "class_id"])
        if ref & held:
            res["problems"].append(f"{person}: held-out classes overlap the reference set")
    feats, ys, groups = [], [], []
    for r in df.itertuples():
        p = out_dir / r.file
        if not p.exists():
            res["problems"].append(f"missing file for {r.clip_id}")
            continue
        x, sr = audio.read_wav(p)
        if sr != cfg.out_sr or abs(len(x) / sr - r.dur_s) > 0.05:
            res["problems"].append(f"{r.clip_id}: rate or length differs from the index")
        feats.append(audio.mfcc_stats(x, sr))
        ys.append(int(r.person == WATSON))
        groups.append(int(r.class_id))
    if len(set(ys)) == 2 and len(feats) >= 10:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X, y, grp = np.stack(feats), np.array(ys), np.array(groups)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
        pr = cross_val_predict(model, X, y, groups=grp, cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]
        wrong = np.flatnonzero((pr >= 0.5) != (y == 1))
        res["who_check_kept"] = {"accuracy": round(float(1 - len(wrong) / len(y)), 4), "n": int(len(y)),
                                 "misattributed": [str(df["clip_id"].iloc[i]) for i in wrong]}
    return res


# --------------------------------------------------------------------------- CLI


def cmd_plan(args, cfg: Config) -> int:
    for person in args.person:
        clips, tiers = candidates(person, cfg)
        order = [c for t in tiers for c in t]
        counts = {c: sum(1 for x in clips if x.class_id == c) for c in order}
        secs = {c: round(sum(x.dur_s for x in clips if x.class_id == c), 1) for c in order}
        ref, held = split_classes(order, counts, cfg)
        print(f"{person}: {len(clips)} candidate clips, {sum(x.dur_s for x in clips) / 60:.1f} min, "
              f"in {sum(1 for v in counts.values() if v)} of {len(order)} classes "
              f"(tiers of {[len(t) for t in tiers]} classes)")
        for k, t in enumerate(tiers):
            tr = [c for c in t if c in ref]
            print(f"  tier {k}: reference {sum(counts[c] for c in tr)} clips / {sum(secs[c] for c in tr):.0f} s "
                  f"in {sum(1 for c in tr if counts[c])} classes; held-out "
                  f"{[(c, counts[c], secs[c]) for c in t if c in held]}")
        want = pick(clips, tiers_within(tiers, ref), cfg.ref_max_per_class + 2,
                    total_s=cfg.ref_target_s * cfg.cut_factor)
        print(f"  would cut {len(want)} reference candidates ({sum(c.dur_s for c in want):.0f} s) from "
              f"{len({c.class_id for c in want})} classes")
        if clips:
            d = np.array([x.dur_s for x in clips])
            print(f"  clip length {d.min():.1f}-{d.max():.1f} s (median {np.median(d):.1f}); "
                  f"conf {min(x.mean_conf for x in clips):.3f}-{max(x.mean_conf for x in clips):.3f}; "
                  f"rate {min(x.rate_wps for x in clips):.2f}-{max(x.rate_wps for x in clips):.2f} words/s")
    return 0


def cmd_cut(args, cfg: Config) -> int:
    client = forum_client()
    args.out.mkdir(parents=True, exist_ok=True)
    states = [measure_person(p, client, cfg, budget_s=args.budget) for p in args.person]
    who = who_check(states, cfg)
    print(f"who-check (MFCC, leave-one-class-out): {json.dumps(who)}")
    for st in states:
        res = finish_person(st, cfg, args.out)
        write_index(res["rows"], st["person"], args.out)
        s = {**res["summary"], "who_check": who}
        (args.out / f"summary_{st['person']}.json").write_text(json.dumps(s, indent=1))
        print(json.dumps({k: v for k, v in s.items() if not k.endswith("_planned")}, indent=1))
    del states                                       # free the audio before the check reads the tables
    res = check_index(args.out, cfg)
    (args.out / "check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0 if not res["problems"] else 1


# --------------------------------------------------------------------------- phrase clips ("hey man")

PHRASE_CFG = Config(min_s=6.0, max_s=12.0, target_s=8.0, min_words=8)


def phrase_clips(person: str, phrase: tuple[str, ...], class_ids: Sequence[int], cfg: Config = PHRASE_CFG,
                 back_s: float = 4.0, tables_dir: Path = TABLES_DIR) -> list[Clip]:
    """Clips of the person's own speech that hold the phrase near their start: they begin at the
    last pause at most back_s before the phrase (Deepgram's word times rarely leave a pause right
    before it) and run 6-12 s to a pause, through the whole phrase, inside clean time (the same
    rule as everywhere: no other speaker's event or word within margin_s, breakouts excluded)."""
    out: list[Clip] = []
    T = class_table(tables_dir).set_index("class_id")["T_end_s"].to_dict()
    for cid in class_ids:
        voice, words, segs = load([cid], tables_dir)
        if not len(words):
            continue
        brk = breakout_spans(segs, float(T.get(cid) or math.inf))
        clean = clean_spans(voice, words, person, cfg, brk)
        blk = merge_spans(blocked_spans(voice, words, person, cfg, brk))
        w = words.sort_values(["start_s", "w_idx"], kind="stable").reset_index(drop=True)
        ws, we = w["start_s"].to_numpy(float), w["end_s"].to_numpy(float)
        norm = w["text_masked"].astype(str).str.lower().str.strip(".,!?;:\"'").to_numpy()
        mine = own_word_mask(w, person)
        prev_end = np.r_[-math.inf, np.maximum.accumulate(we)[:-1]]
        next_start = np.r_[ws[1:], math.inf]
        gap_before, gap_after = ws - prev_end, next_start - we
        ca, cb = np.array([a for a, _ in clean] or [0.0]), np.array([b for _, b in clean] or [0.0])
        k = np.searchsorted(ca, ws, side="right") - 1
        inside = (k >= 0) & (we <= cb[np.clip(k, 0, None)]) & mine & (len(clean) > 0)
        ba, bb = np.array([a for a, _ in blk]), np.array([b for _, b in blk])
        texts, conf = w["text_masked"].astype(str).to_numpy(), w["conf"].to_numpy(float)
        filler = w["filler"].fillna(False).astype(bool).to_numpy()
        n, L = len(w), len(phrase)
        for i in range(n - L + 1):
            if not all(norm[i + t] == phrase[t] and inside[i + t] for t in range(L)):
                continue
            s0 = None
            for c0 in range(i, -1, -1):
                if not inside[c0] or k[c0] != k[i] or ws[i] - ws[c0] > back_s:
                    break
                if gap_before[c0] >= cfg.min_pause_s:
                    s0 = c0
                    break
            if s0 is None:
                continue
            run = [s0]
            while run[-1] + 1 < n and inside[run[-1] + 1] and k[run[-1] + 1] == k[s0] \
                    and ws[run[-1] + 1] - we[run[-1]] <= cfg.max_inner_pause_s:
                run.append(run[-1] + 1)
            r = np.array(run)
            j = _chunk_end(ws[r], we[r], gap_after[r], 0, len(r) - 1, cfg)
            if j is None or r[j] < i + L - 1:                   # the clip must hold the whole phrase
                continue
            sel = r[:j + 1]
            gi, gj = sel[0], sel[-1]
            blk_before, _ = _around(ws[gi], ba, bb)
            _, blk_after = _around(we[gj], ba, bb)
            lo = math.ceil(max(ws[gi] - cfg.lead_max_s, blk_before, prev_end[gi]) * 1000) / 1000
            hi = math.floor(min(we[gj] + cfg.lead_max_s, blk_after, next_start[gj]) * 1000) / 1000
            a = math.ceil(max(ws[gi] - cfg.lead_s, (prev_end[gi] + ws[gi]) / 2, lo) * 1000) / 1000
            b = math.floor(min(we[gj] + cfg.lead_s, (we[gj] + next_start[gj]) / 2, hi) * 1000) / 1000
            c = conf[sel]
            pauses = ws[sel[1:]] - we[sel[:-1]]
            text = " ".join(texts[sel])
            out.append(Clip(class_id=int(cid), person=person, lo_s=lo, hi_s=hi, start_s=a, end_s=b,
                            speech_start_s=float(ws[gi]), speech_end_s=float(we[gj]), n_words=int(len(sel)),
                            mean_conf=round(float(np.nanmean(c)), 4), low_share=round(float(np.mean(c < cfg.low_conf)), 4),
                            rate_wps=round(len(sel) / max(we[gj] - ws[gi], 1e-6), 3),
                            filler_share=round(float(filler[sel].mean()), 4),
                            max_pause_s=round(float(pauses.max()) if len(pauses) else 0.0, 3),
                            has_mask=bool(MASK_RE.search(text)), text=text,
                            words_abs=[(float(ws[x]), float(we[x])) for x in sel]))
        del voice, words, segs
    return out


def add_split_rows(rows: list[dict], person: str, split: str, out_dir: Path = OUT_DIR) -> Path:
    """Replace only this person's rows of one split in index.parquet / index.jsonl."""
    p = out_dir / "index.parquet"
    old = pd.read_parquet(p)
    old = old[~((old["person"] == person) & (old["split"] == split))]
    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
    df = df.sort_values(["person", "split", "class_id", "start_s"]).reset_index(drop=True)
    tmp = p.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(p)
    with open(out_dir / "index.jsonl", "w") as f:
        for r in df.to_dict("records"):
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
    return p


def _phrase_set(person: str, split: str, classes: list[int], pcfg: Config, idx: pd.DataFrame, out: Path,
                limit: int | None = None) -> dict:
    """Cut, check and write one set of phrase clips (split `split`); numbers only back."""
    cands = [c for c in phrase_clips(person, ("hey", "man"), classes, pcfg) if not transcript_ok(c, pcfg)]
    recs = cut_and_measure(cands, forum_client(), pcfg, log=print)
    ok = [r for r in recs if not r["reason"]]
    if ok:                       # voice checks against the person's existing clips
        known = idx[idx["split"].isin([REF, HELDOUT])]
        kf = np.stack([audio.mfcc_stats(audio.read_wav(out / f)[0], pcfg.out_sr) for f in known["file"]])
        ky = (known["person"] == person).to_numpy().astype(int)
        nf = np.stack([audio.mfcc_stats(r["audio"], pcfg.out_sr) for r in ok])
        own = ky == 1
        cz, wz, bad = voice_outliers(np.vstack([kf[own], nf]),
                                     [np.atleast_2d(x) for x in kf[own]] + [audio.window_stats(r["audio"], pcfg.out_sr) for r in ok],
                                     pcfg)
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        pw = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(kf, ky).predict_proba(nf)[:, 1]
        m = int(own.sum())
        for r, z1, z2, bd, p_ in zip(ok, cz[m:], wz[m:], bad[m:], pw, strict=True):
            r["voice_z"], r["window_z"], r["p_watson"] = round(float(z1), 3), round(float(z2), 3), round(float(p_), 4)
            if bd:
                r["reason"] = "voice outlier"
            elif p_ < 0.5:
                r["reason"] = "who-check"
    keep = sorted([r for r in recs if not r["reason"]], key=lambda r: quality_key(r["q"], r["clip"], pcfg))
    keep = keep[:limit] if limit else keep
    d = out / person / split
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    rows = []
    for r in keep:
        row = index_row(r, split, pcfg)
        audio.write_wav(out / row["file"], r["audio"], pcfg.out_sr)
        rows.append(row)
    add_split_rows(rows, person, split, out)
    reasons: dict[str, int] = {}
    for r in recs:
        if r["reason"]:
            reasons[r["reason"].split(":")[0]] = reasons.get(r["reason"].split(":")[0], 0) + 1
    return {"candidates": len(cands), "cut": len(recs), "kept": len(rows),
            "classes": len({r["class_id"] for r in rows}), "seconds": round(sum(r["dur_s"] for r in rows), 1),
            "dur_s": [min((r["dur_s"] for r in rows), default=0), max((r["dur_s"] for r in rows), default=0)],
            "dropped": reasons, "nearest_other_speaker_s": nearest_other(pd.DataFrame(rows), pcfg) if rows else {}}


def cmd_heyman(args, cfg: Config) -> int:
    """Watson saying "hey man". Two sets, both from his non-test CS156 classes (main room
    detected), both under the single-speaker rule:
      heyman       reference clips for the `heyman` variant: 6-12 s (--min-s to lower), the phrase
                   near the start (from the last pause at most 4 s before it)
      heyman_real  up to 3 short real clips (2-12 s) of him saying it, for the comparison folder
                   only (kept on the Mac: `export` leaves them out)."""
    person = WATSON
    idx = pd.read_parquet(args.out / "index.parquet")
    test = set(idx.loc[(idx["person"] == person) & (idx["split"] == HELDOUT), "class_id"].astype(int))
    tiers = eligible_tiers(class_table(), person, {c: 1 for c in class_table()["class_id"]})
    classes = [c for t in tiers for c in t if c not in test]
    ref_cfg = Config(**{**asdict(PHRASE_CFG), "margin_s": cfg.margin_s, "min_s": args.min_s})
    real_cfg = Config(**{**asdict(PHRASE_CFG), "margin_s": cfg.margin_s, "min_s": 2.0, "min_words": 4})
    res = {"classes_searched": len(classes), "test_classes_excluded": len(test),
           "heyman": _phrase_set(person, "heyman", classes, ref_cfg, idx, args.out),
           "heyman_real": _phrase_set(person, "heyman_real", classes, real_cfg,
                                      pd.read_parquet(args.out / "index.parquet"), args.out, limit=3)}
    (args.out / "summary_heyman.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


POD_COLS = ["clip_id", "person", "split", "file", "dur_s", "n_words", "mean_conf", "snr_open_db", "text"]


def export_for_pod(out_dir: Path, dest: Path) -> dict:
    """The index the pod needs (POD_COLS only: no class ids, times or quality columns), after
    checking that every file exists and no transcript carries a masked name."""
    df = pd.read_parquet(out_dir / "index.parquet")
    missing = [f for f in df["file"] if not (out_dir / f).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} indexed clips are missing: run `cut` again")
    if df["text"].astype(str).str.contains(MASK_RE).any():
        raise SystemExit("a transcript carries a masked name: refusing to export")
    dest.mkdir(parents=True, exist_ok=True)
    df = df[df["split"] != "heyman_real"]                       # listening-only clips stay on the Mac
    with open(dest / "index.jsonl", "w") as f:
        for r in df[POD_COLS].to_dict("records"):
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
    return {"clips": int(len(df)), "minutes": round(float(df["dur_s"].sum()) / 60, 2),
            "by_set": {f"{k[0]}/{k[1]}": int(v) for k, v in df.groupby(["person", "split"]).size().items()}}


def cmd_export(args, cfg: Config) -> int:
    if args.dest is None:
        raise SystemExit("export needs --dest DIR")
    print(json.dumps(export_for_pod(args.out, args.dest)))
    return 0


def cmd_check(args, cfg: Config) -> int:
    res = check_index(args.out, cfg)
    (args.out / "check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0 if not res["problems"] else 1


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0].startswith("ft-"):                # Brady's fine-tuning set: see ft_data.py
        from voices import ft_data
        return ft_data.main(argv[0], argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["plan", "cut", "check", "export", "heyman"])
    ap.add_argument("--person", choices=list(PEOPLE), action="append")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--dest", type=Path, help="export: folder for the pod's index.jsonl")
    ap.add_argument("--min-s", type=float, default=6.0, help="heyman: shortest reference clip (default 6 s)")
    ap.add_argument("--margin", type=float, default=CFG.margin_s)
    ap.add_argument("--budget", type=float, default=420.0, help="seconds of cutting per person before stopping")
    args = ap.parse_args(argv)
    args.person = args.person or list(PEOPLE)
    if args.margin < 0.5:
        ap.error("--margin below 0.5 s leaves neighbours touching")
    cfg = Config(margin_s=args.margin)
    return {"plan": cmd_plan, "cut": cmd_cut, "check": cmd_check, "export": cmd_export,
            "heyman": cmd_heyman}[args.command](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
