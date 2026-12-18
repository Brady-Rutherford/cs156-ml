"""Cut a class into overlapping windows, the same way for training and for scoring.

A window is the class header followed by a slice of the stream. Consecutive slices overlap by
half. Each window "owns" only the newer half of its slice (the first window owns all of its
slice), so every position of the stream is owned by exactly one window and is read with at
least half a slice of the class before it. Loss and scores come from owned positions only.

No dependency on Pipeline 1 or on torch: this module also runs on the GPU box.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Chunk:
    class_id: int
    start: int          # stream slice [start, end)
    end: int
    own: int            # owned positions [own, end)


def plan(class_id: int, n_tok: int, header_len: int, window: int) -> list[Chunk]:
    body = (window - header_len) // 2 * 2
    assert body >= 64, "window too small for this header"
    stride = body // 2
    out, k = [], 0
    while True:
        start = k * stride
        end = min(start + body, n_tok)
        out.append(Chunk(class_id, start, end, 0 if k == 0 else start + stride))
        if end >= n_tok:
            return out
        k += 1


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def assemble(a: dict, c: Chunk) -> dict:
    """One window as plain arrays. Positions are window positions (header included)."""
    h = len(a["header"])
    off = h - c.start                                   # stream index -> window position
    ids = np.concatenate([a["header"], a["ids"][c.start:c.end]]).astype(np.int64)
    # language-model targets: owned stream tokens, each predicted from the position before it
    tgt = np.arange(max(c.own, 1 if h == 0 else 0), c.end)
    lm_pos = tgt - 1 + off
    keep = lm_pos >= 0
    tgt, lm_pos = tgt[keep], lm_pos[keep]
    sel = (a["dec_pos"] >= c.own) & (a["dec_pos"] < c.end)
    hand = a["hand_pos"][(a["hand_pos"] >= c.own) & (a["hand_pos"] < c.end)]
    return {"class_id": c.class_id, "ids": ids,
            "lm_pos": lm_pos.astype(np.int64), "lm_tgt": a["ids"][tgt].astype(np.int64),
            "lm_wclass": a["wclass"][tgt], "lm_is_hand": np.isin(tgt, hand),
            "dec_pos": (a["dec_pos"][sel] + off).astype(np.int64),
            "dec_t": a["dec_t"][sel], "dec_y": a["dec_y"][sel].astype(np.int8),
            "dec_counted": a["dec_counted"][sel]}


def collate(windows: list[dict], pad_id: int) -> dict:
    """Pad to the longest window; index arrays get a batch column."""
    T = max(len(w["ids"]) for w in windows)
    B = len(windows)
    ids = np.full((B, T), pad_id, np.int64)
    mask = np.zeros((B, T), np.int64)
    for b, w in enumerate(windows):
        ids[b, : len(w["ids"])] = w["ids"]
        mask[b, : len(w["ids"])] = 1

    def cat(key, dtype=None):
        x = np.concatenate([w[key] for w in windows])
        return x.astype(dtype) if dtype else x

    def rows(key):
        return np.concatenate([np.full(len(w[key]), b, np.int64) for b, w in enumerate(windows)])

    return {"ids": ids, "mask": mask,
            "lm_b": rows("lm_pos"), "lm_pos": cat("lm_pos"), "lm_tgt": cat("lm_tgt"),
            "lm_wclass": cat("lm_wclass", np.int64), "lm_is_hand": cat("lm_is_hand"),
            "dec_b": rows("dec_pos"), "dec_pos": cat("dec_pos"), "dec_t": cat("dec_t"),
            "dec_y": cat("dec_y"), "dec_counted": cat("dec_counted"),
            "dec_class": np.concatenate([np.full(len(w["dec_pos"]), w["class_id"], np.int64)
                                         for w in windows])}


class Corpus:
    """The encoded classes of one run, cut into windows."""

    def __init__(self, root: Path, class_ids, window: int):
        self.root, self.window = Path(root), int(window)
        self.arrays = {int(c): load(self.root / "streams" / f"{int(c)}.npz") for c in class_ids}
        self.chunks = [c for cid, a in self.arrays.items()
                       for c in plan(cid, len(a["ids"]), len(a["header"]), self.window)]

    def __len__(self) -> int:
        return len(self.chunks)

    def window_at(self, i: int) -> dict:
        c = self.chunks[i]
        return assemble(self.arrays[c.class_id], c)

    def batches(self, batch: int, pad_id: int, order=None):
        order = range(len(self.chunks)) if order is None else order
        buf = []
        for i in order:
            buf.append(self.window_at(i))
            if len(buf) == batch:
                yield collate(buf, pad_id)
                buf = []
        if buf:
            yield collate(buf, pad_id)

    def n_tokens(self) -> int:
        return sum(len(self.arrays[c.class_id]["header"]) + c.end - c.start for c in self.chunks)
