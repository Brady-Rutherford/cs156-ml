"""One class as a causal text stream, with one decision position per Pipeline 1 moment.

The stream is a list of items in the order they became known. A language model reads it
left to right, so the text before any position holds only what was known at that time.

    [minute 0]
    [segment] review of the reading (lecture)
    Professor: so what happens to the gradient when the step is too large …
    Student 2: it overshoots
    Brady: yeah like it bounces around ✋
    (chat) Student 4: can you share the slide

* Words come from Pipeline 1's `words` table (`text_norm`: lower case, no punctuation, names
  already removed). A word enters the stream once its text and its speaker are both known
  (`oncue.causal.prep_words`).
* Chat, polls and segments enter at their Forum time plus the class's timing margin.
* " ✋" is inserted when my hand is confirmed up by the live detector (a past raise is known).
* " …" is inserted at every 2-second moment in which nothing else arrived, so silence takes
  up positions and every moment has its own last token. None are inserted during breakouts
  (Pipeline 1's causal rules; in the last 15 s of a class its "end" rule ranks first, so a few
  pauses can appear inside a breakout there, where no moment counts).
* A call-on phrase ("go ahead", "i see your hand", ...) is removed, as in Pipeline 1. A word
  that could start one is held back until the next word settles it (or 1.5 s pass).

`decisions` maps each Pipeline 1 moment t to the last item known at t. The model's score for
that moment is read at that item's last token.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "pipeline1") not in sys.path:
    sys.path.insert(0, str(REPO / "pipeline1"))

from oncue import causal, config as p1, pcw as p1pcw, text as p1text  # noqa: E402

PAUSE = " …"                      # one token in the OLMo tokenizer
HAND = " ✋"                       # two tokens; the first one is read for the "now" score
DELTA_S = float(p1.DELTA_S)       # 2 s: Pipeline 1's decision stride
MINUTE_EVERY_S = 300.0
HOLD_S = 1.5                      # longest wait for the word that settles a call-on phrase
NO_PAUSE_REASONS = ("breakout", "break", "rec_gap")   # causal rules only
CHAT_MAX_WORDS = 40
POLL_MAX_WORDS = 50
LABEL = p1.y_col(p1.H_S, p1.G_S)  # y_H15_g2: my hand goes up between 2 and 15 s later

# Call-on phrases as token tuples. `tests/test_stream.py` checks them against CALLON_RE.
PHRASES = (("go", "ahead"), ("i", "see", "a", "hand"), ("i", "see", "your", "hand"),
           ("you're", "up"), ("youre", "up"), ("unmute",), ("take", "it", "away"))
_PREFIXES = frozenset(p[:k] for p in PHRASES for k in range(1, len(p)))
_COMPLETE = frozenset(PHRASES)
assert not (_PREFIXES & _COMPLETE), "a call-on phrase may not be the start of another"

# item kinds, and the order of items that become known at the same instant
KINDS = ("segment", "minute", "poll", "mypoll", "chat", "tag", "word", "hand", "pause")
_PRIO = {k: i for i, k in enumerate(KINDS)}


@dataclass
class Stream:
    """Items in emission order, plus the moment-to-item map."""

    class_id: int
    emit_s: np.ndarray        # float64, non-decreasing
    text: list                # exact text appended (leading space or newline included)
    kind: np.ndarray          # object: one of KINDS
    role: np.ndarray          # object: "prof" | "me" | "student" | "unk" | ""
    decisions: pd.DataFrame   # t_s, item (last item known at t; -1 if none), counted, y
    header: str = ""

    def __len__(self) -> int:
        return len(self.text)

    def joined(self) -> str:
        return "".join(self.text)

    def prefix(self, t: float) -> "Stream":
        """The stream as it stood at time t (used by the causality test)."""
        n = int(np.searchsorted(self.emit_s, t, side="right"))
        d = self.decisions[self.decisions["t_s"] <= t].reset_index(drop=True)
        return Stream(self.class_id, self.emit_s[:n], self.text[:n], self.kind[:n],
                      self.role[:n], d, self.header)


# --------------------------------------------------------------------------- call-on phrases


def callon_filter(tokens, avail, run) -> tuple[np.ndarray, np.ndarray]:
    """(keep, release time) per word, decided without looking ahead.

    A word that could begin or continue a call-on phrase is held. It is dropped if the phrase
    completes, released when the next word shows it was not one, and released after HOLD_S if
    nothing settles it. A change of speaker run settles it too. `avail` must not decrease.
    """
    n = len(tokens)
    keep = np.ones(n, bool)
    release = np.asarray(avail, float).copy()
    held: list[int] = []

    def let_go(idx, when):
        for j in idx:
            release[j] = max(release[j], when)

    for i in range(n):
        if held and (run[i] != run[held[-1]] or avail[i] - avail[held[-1]] > HOLD_S):
            let_go(held, min(avail[i], avail[held[-1]] + HOLD_S))
            held = []
        cand = held + [i]
        while cand:
            seq = tuple(tokens[j] for j in cand)
            if seq in _COMPLETE or seq in _PREFIXES:
                break
            let_go(cand[:1], avail[i])          # the oldest held word was not part of one
            cand = cand[1:]
        if tuple(tokens[j] for j in cand) in _COMPLETE:
            keep[cand] = False                  # the whole phrase goes; none of it was released
            held = []
        else:
            held = cand                         # empty, or still a possible start of a phrase
    if held:
        let_go(held, avail[held[-1]] + HOLD_S)
    return keep, release


# --------------------------------------------------------------------------- pieces


def _clip_words(text: str, n: int) -> str:
    words = text.split()
    return " ".join(words[:n])


def _norm(text) -> str:
    return p1text.normalise(text) if isinstance(text, str) and text else ""


class _Speakers:
    """Student N by first appearance in the stream (so the number is known when it is used)."""

    def __init__(self):
        self.n: dict[str, int] = {}

    def label(self, role: str, spk: str) -> str:
        if role == p1.ROLE_PROF:
            return "Professor"
        if role == p1.ROLE_ME:
            return "Brady"
        if role == p1.ROLE_STUDENT and spk:
            if spk not in self.n:
                self.n[spk] = len(self.n) + 1
            return f"Student {self.n[spk]}"
        return "Speaker"


def _word_rows(words: pd.DataFrame) -> list[tuple]:
    """(emit_s, prio, seq, kind, role, spk, text) for every word that reaches the stream."""
    if not len(words):
        return []
    W = causal.prep_words(words)
    avail = np.maximum(W.text_av, W.role_av)            # text and speaker both known
    ok = np.array([bool(t) for t in W.tok]) & np.isfinite(avail)
    idx = np.flatnonzero(ok)
    if not len(idx):
        return []
    tok, av = W.tok[idx], avail[idx]
    role, spk = W.role[idx], W.spk[idx]
    change = np.r_[True, (role[1:] != role[:-1]) | (spk[1:] != spk[:-1])]
    keep, release = callon_filter(list(tok), av, np.cumsum(change))
    return [(float(release[k]), _PRIO["word"], int(k), "word", str(role[k]), str(spk[k]),
             " " + str(tok[k])) for k in np.flatnonzero(keep) if np.isfinite(release[k])]


def _forum_rows(tables: dict, info, t_end: float) -> list[tuple]:
    rows = []
    seg = causal.table(tables, "segments")
    if len(seg):
        start, title, typ = (causal.floats(seg["start_s"]), causal.strs(seg["title_masked"]),
                             causal.strs(seg["seg_type"]))
        for k in range(len(seg)):
            label = " ".join(x for x in (_clip_words(_norm(title[k]), 12),
                                         f"({typ[k]})" if typ[k] else "") if x)
            rows.append((float(start[k]) + info.eps_f, _PRIO["segment"], k, "segment", "", "",
                         f"\n[segment] {label}".rstrip()))
    chat = causal.table(tables, "chat")
    if len(chat):
        t, body = causal.floats(chat["t_s"]), causal.strs(chat["text_masked"])
        role, spk = causal.strs(chat["role"], p1.ROLE_UNK), causal.strs(chat["spk_hash"])
        for k in range(len(chat)):
            said = _clip_words(_norm(body[k]), CHAT_MAX_WORDS)
            if said and np.isfinite(t[k]):
                rows.append((float(t[k]) + info.eps_f, _PRIO["chat"], k, "chat", str(role[k]),
                             str(spk[k]), " " + said))
    polls = causal.table(tables, "polls")
    if len(polls):
        opened, prompt = causal.floats(polls["open_s"]), causal.strs(polls["prompt_masked"])
        mine, mine_at = (causal.strs(polls["my_answer_text"]),
                         causal.floats(polls["my_answer_avail_s"]))
        for k in range(len(polls)):
            if np.isfinite(opened[k]):
                asked = _clip_words(_norm(prompt[k]), POLL_MAX_WORDS)
                rows.append((float(opened[k]) + info.eps_p, _PRIO["poll"], k, "poll", "", "",
                             f"\n[poll] {asked}".rstrip()))
            ans = _clip_words(_norm(mine[k]), POLL_MAX_WORDS)
            if ans and np.isfinite(mine_at[k]) and np.isfinite(opened[k]):
                # as in Pipeline 1: never before the poll itself is known
                rows.append((max(float(mine_at[k]), float(opened[k]) + info.eps_p),
                             _PRIO["mypoll"], k, "mypoll", p1.ROLE_ME, "",
                             f"\n[my poll answer] {ans}"))
    hf = causal.table(tables, "hand_frames")
    if len(hf):
        runs = causal.hand_runs(hf)
        for k, up in enumerate(runs.live_up_s):
            rows.append((float(up), _PRIO["hand"], k, "hand", p1.ROLE_ME, "", HAND))
    if np.isfinite(t_end):
        for k, m in enumerate(np.arange(0.0, t_end + 1e-9, MINUTE_EVERY_S)):
            rows.append((float(m), _PRIO["minute"], k, "minute", "", "",
                         f"\n[minute {int(m // 60)}]"))
    return rows


def header_text(class_row: dict | None, materials: dict | None = None,
                pcw_blocks: pd.DataFrame | None = None, *, guide_words: int = 120,
                pcw_words: int = 150, max_los: int = 6) -> str:
    """What was known before class: the course, the session, its outcomes, the study guide and
    my own pre-class answers."""
    row = class_row or {}
    lines = []
    course = row.get("course_code")
    if isinstance(course, str) and course:
        s = row.get("session_no")
        lines.append(f"Course: {course}" + (f", session {int(s)}" if pd.notna(s) else ""))
    mats = materials or {}
    los = [" ".join(str(x).split()) for x in (mats.get("learning_outcomes") or []) if x]
    if los:
        lines.append("Learning outcomes:")
        lines += [f"- {_clip_words(x, 40)}" for x in los[:max_los]]
    guide = " ".join(" ".join(str(p).split()) for p in (mats.get("study_guide") or []))
    if guide:
        lines.append("Study guide: " + _clip_words(guide, guide_words))
    if pcw_blocks is not None and len(pcw_blocks):
        b = pcw_blocks.sort_values("block_order") if "block_order" in pcw_blocks else pcw_blocks
        mine = " ".join(" ".join(str(a).split()) for a in b["answer_text"] if isinstance(a, str))
        if mine.strip():
            lines.append("Brady's pre-class work: " + _clip_words(mine, pcw_words))
    lines.append("Class transcript. Brady's hand is marked" + HAND + " when it goes up.")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the stream


def _assemble(rows: list[tuple], pts: pd.DataFrame):
    """Rows (emit_s, prio, seq, kind, role, spk, text) and the moments -> the stream's items:
    pause tokens, speaker tags, and the moment-to-item map. `pts` is sorted by t_s."""
    rows = sorted(rows, key=lambda r: (r[0], r[1], r[2]))
    grid = pts["t_s"].to_numpy(float)

    # pause tokens: a moment in which nothing arrived (never inside a breakout or a break)
    emits = np.array([r[0] for r in rows], float)
    if len(grid):
        lo = np.searchsorted(emits, grid - DELTA_S, side="right")
        hi = np.searchsorted(emits, grid, side="right")
        reason = pts["excl_reason"].astype("string").fillna("").to_numpy(str)
        quiet = (hi == lo) & ~np.isin(reason, NO_PAUSE_REASONS) & (grid > 0)
        rows += [(float(t), _PRIO["pause"], k, "pause", "", "", PAUSE)
                 for k, t in enumerate(grid[quiet])]
        rows.sort(key=lambda r: (r[0], r[1], r[2]))

    # speaker tags: a new line whenever the speaker changes or another line came in between
    who = _Speakers()
    emit, text, kind, role = [], [], [], []
    line = None                                    # ("speech" | "chat", label) of the open line

    def put(e, x, k, r):
        emit.append(e), text.append(x), kind.append(k), role.append(r)

    for e, _, _, k, r, spk, x in rows:
        if k in ("word", "chat"):
            label = who.label(r, spk)
            key = (k, label)
            if line != key:
                put(e, f"\n{label}:" if k == "word" else f"\n(chat) {label}:", "tag", r)
                line = key
            put(e, x, k, r)
            if k == "chat":
                line = None                        # a chat message is one line
        elif k in ("hand", "pause"):
            put(e, x, k, r)                        # inline: the open line stays open
        else:
            put(e, x, k, r)
            line = None

    emit_a = np.asarray(emit, float)
    item = np.searchsorted(emit_a, grid, side="right") - 1 if len(grid) else np.zeros(0, int)
    y = pts[LABEL].to_numpy(float) if LABEL in pts else np.full(len(grid), np.nan)
    counted = (pts["at_risk"].to_numpy(bool) & ~np.isnan(y)) if "at_risk" in pts \
        else ~np.isnan(y)
    dec = pd.DataFrame({"t_s": grid, "item": item.astype(np.int64), "counted": counted,
                        "y": np.where(np.isnan(y), -1, y).astype(np.int8)})
    return emit_a, text, np.asarray(kind, object), np.asarray(role, object), dec


def build(cid, tables: dict, points: pd.DataFrame, *, materials: dict | None = None) -> Stream:
    """The stream of one class from its Pipeline 1 tables and its `points` rows.

    `points` supplies the moments (t_s), the causal exclusion reason (to keep pause tokens out
    of breakouts) and the label. Nothing from `points` other than those causal reasons shapes
    the text.
    """
    tb = causal.class_tables(tables, cid)
    classes = causal.table(tb, "classes")
    info = causal.class_info(classes, cid)
    pts = points[points["class_id"] == int(cid)].sort_values("t_s").reset_index(drop=True)
    grid = pts["t_s"].to_numpy(float)
    t_end = float(grid.max()) if len(grid) else float("nan")

    rows = _word_rows(causal.table(tb, "words")) + _forum_rows(tb, info, t_end)
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    emit_a, text, kind, role, dec = _assemble(rows, pts)
    # my pre-class answers only when Pipeline 1 trusts their timestamp (written before class)
    pcw_b = causal.table(tb, "pcw_blocks")
    pcw_ok = len(pcw_b) and p1pcw.usable(info.row.get("pcw_status"))
    head = header_text(info.row, materials, pcw_b if pcw_ok else None)
    return Stream(int(cid), emit_a, text, kind, role, dec, head)


def materials_for(cid, raw_dir=None) -> dict | None:
    """Learning outcomes and study guide of a real class (None when the page is missing)."""
    try:
        page = p1pcw._read_raw(cid, "class_edit_page", raw_dir)
    except Exception:
        return None
    return p1pcw.class_materials(page) if page else None
