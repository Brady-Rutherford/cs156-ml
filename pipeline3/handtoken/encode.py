"""Streams -> token arrays, one .npz per class. Runs on the Mac (needs Pipeline 1's tables).

    .venv/bin/python -m handtoken.encode --out pipeline3/private/data/handtoken        (from pipeline3/)

Per class: `ids` (the stream), `wclass` (whose token it is, for the loss weights), `emit`
(when each token became known), `dec_*` (one row per Pipeline 1 moment: its time, the token
it is read at, whether it counts, its label), `hand_pos` (first token of each hand marker) and
`header`. Every item is tokenised on its own, so no token spans two items and the stream up
to any item is exactly the tokens up to its last one.

Nothing here prints text. `manifest.parquet` holds counts only.
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd

WCLASS = ("struct", "prof", "student", "me", "pause", "hand")
_W = {k: i for i, k in enumerate(WCLASS)}
HEADER_MAX = 640                  # tokens
DEFAULT_TOKENIZER = "allenai/Olmo-3-1025-7B"


def item_wclass(kind: np.ndarray, role: np.ndarray) -> np.ndarray:
    out = np.full(len(kind), _W["struct"], np.uint8)
    spoken = np.isin(kind, ("word", "chat", "mypoll"))
    out[spoken & (role == "prof")] = _W["prof"]
    out[spoken & np.isin(role, ("student", "unk", ""))] = _W["student"]
    out[spoken & (role == "me")] = _W["me"]
    out[kind == "pause"] = _W["pause"]
    out[kind == "hand"] = _W["hand"]
    return out


def encode(st, tok, header_max: int = HEADER_MAX) -> dict[str, np.ndarray]:
    """Token arrays of one `stream.Stream`."""
    enc = tok(list(st.text), add_special_tokens=False)["input_ids"] if len(st) else []
    lens = np.array([len(e) for e in enc], np.int64)
    assert (lens > 0).all(), "an item produced no token"
    ids = np.fromiter(chain.from_iterable(enc), np.int32, count=int(lens.sum()))
    last = np.cumsum(lens) - 1                         # last token of each item
    first = last - lens + 1
    wclass = np.repeat(item_wclass(st.kind, st.role), lens)
    emit = np.repeat(st.emit_s.astype(np.float32), lens)
    d = st.decisions[st.decisions["item"] >= 0]
    # a long header is cut in its body; its last line (what the marker means) always stays
    body, _, tail = st.header.rstrip("\n").rpartition("\n")
    tail_ids = tok("\n" + tail + "\n", add_special_tokens=False)["input_ids"]
    head = tok(body, add_special_tokens=False)["input_ids"][: header_max - len(tail_ids)] + tail_ids
    if tok.bos_token_id is not None:
        head = [tok.bos_token_id] + head
    return {"ids": ids, "wclass": wclass, "emit": emit,
            "dec_t": d["t_s"].to_numpy(np.float64),
            "dec_pos": last[d["item"].to_numpy()].astype(np.int32),
            "dec_y": d["y"].to_numpy(np.int8),
            "dec_counted": d["counted"].to_numpy(bool),
            "hand_pos": first[st.kind == "hand"].astype(np.int32),
            "header": np.asarray(head, np.int32)}


def summary(cid: int, a: dict) -> dict:
    c = a["dec_counted"]
    return {"class_id": int(cid), "n_tok": int(len(a["ids"])), "header_tok": int(len(a["header"])),
            "n_moments": int(len(a["dec_t"])), "n_counted": int(c.sum()),
            "n_pos": int((a["dec_y"][c] == 1).sum()), "n_hand": int(len(a["hand_pos"])),
            "n_pause": int((a["wclass"] == _W["pause"]).sum()),
            "tok_me": int((a["wclass"] == _W["me"]).sum()),
            "distinct_counted_pos": int(len(np.unique(a["dec_pos"][c])))}


def marker_ids(tok) -> dict:
    """Token ids the model code needs: the first token of the hand marker, the pause token."""
    from .stream import HAND, PAUSE
    hand = tok(HAND, add_special_tokens=False)["input_ids"]
    pause = tok(PAUSE, add_special_tokens=False)["input_ids"]
    return {"hand_first": int(hand[0]), "hand_len": len(hand), "pause": [int(x) for x in pause],
            "pad": int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)}


# --------------------------------------------------------------------------- all classes

_COLS = {
    "words": ["class_id", "w_idx", "start_s", "end_s", "text_norm", "has_qmark", "filler",
              "spk_hash", "role", "role_avail_s"],
    "hand_frames": ["class_id", "t_s", "shape_ok", "raw_state", "raw_state_live"],
    "points": None, "classes": None, "segments": None, "chat": None, "polls": None,
    "pcw_blocks": None,
}


def load_p1(tables_dir: Path, class_ids) -> tuple[dict, pd.DataFrame]:
    """Pipeline 1's tables for a few classes. Rows of other classes are never loaded, so a
    batch of 40 classes stays well under 1 GB of memory."""
    import pyarrow.parquet as pq

    from .stream import LABEL
    want = [int(c) for c in class_ids]
    tables = {}
    for name, cols in _COLS.items():
        path = tables_dir / f"{name}.parquet"
        if not path.exists():
            continue
        if name == "points":
            cols = ["class_id", "t_s", "at_risk", "excl_reason", LABEL]
        tables[name] = pq.read_table(path, columns=cols,
                                     filters=[("class_id", "in", want)]).to_pandas()
    points = tables.pop("points")
    return tables, points


def main(argv=None) -> int:
    from transformers import AutoTokenizer

    from . import stream
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tables", type=Path, default=stream.REPO / "pipeline1/data/tables")
    ap.add_argument("--raw", type=Path, default=None, help="scribe/raw (default: Pipeline 1's)")
    ap.add_argument("--folds", type=Path,
                    default=stream.REPO / "pipeline1/data/results/cv5/pod/bge-large/outer_folds.csv",
                    help="the classes to build (Pipeline 2's five folds)")
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=40, help="classes loaded at a time")
    ap.add_argument("--points", type=Path, default=None,
                    help="moments and labels from this parquet instead of Pipeline 1's points table "
                         "(classes added after that table was last built)")
    args = ap.parse_args(argv)

    folds = pd.read_csv(args.folds)
    cids = sorted(int(c) for c in folds["class_id"])
    if args.limit:
        cids = cids[: args.limit]
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    (args.out / "streams").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    for lo in range(0, len(cids), args.batch):
        part = cids[lo: lo + args.batch]
        tables, points = load_p1(args.tables, part)
        if args.points is not None:
            extra = pd.read_parquet(args.points)
            points = extra[extra["class_id"].isin(part)].reset_index(drop=True)
        by = {n: dict(tuple(df.groupby("class_id", sort=False))) for n, df in tables.items()}
        pts = dict(tuple(points.groupby("class_id", sort=False)))
        for cid in part:
            tb = {n: g[cid] for n, g in by.items() if cid in g}
            st = stream.build(cid, tb, pts[cid], materials=stream.materials_for(cid, args.raw))
            a = encode(st, tok)
            np.savez_compressed(args.out / "streams" / f"{cid}.npz", **a)
            rows.append(summary(cid, a))
        del tables, points, by, pts
        print(f"{len(rows)}/{len(cids)} classes, {time.time() - t0:.0f} s", flush=True)
    man = pd.DataFrame(rows).merge(folds, on="class_id", how="left")
    man.to_parquet(args.out / "manifest.parquet", index=False)
    meta = {"tokenizer": args.tokenizer, "markers": marker_ids(tok), "label": stream.LABEL,
            "delta_s": stream.DELTA_S, "wclass": list(WCLASS), "header_max": HEADER_MAX,
            "n_classes": len(man), "n_tok": int(man["n_tok"].sum()),
            "n_counted": int(man["n_counted"].sum()), "n_pos": int(man["n_pos"].sum())}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "wclass"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
