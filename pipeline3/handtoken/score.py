"""Score classes with a trained hand token. Runs on the GPU box.

    python -m handtoken.score --data DIR --run DIR --classes test [--weights best.pt]

Writes `scores_<classes>.parquet` into --run: one row per moment (class_id, t_s, counted, y,
z = the hand row's logit, lp_now = log P(next token is the hand marker)). No text.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .chunks import Corpus
from .model import LossCfg, ModelCfg, build, to_device
from .train import autocast, pick_device


@torch.no_grad()
def score_corpus(model, corpus: Corpus, pad_id: int, device, batch: int = 4) -> pd.DataFrame:
    model.eval()
    parts = []
    for b in corpus.batches(batch, pad_id):
        with autocast(device):
            s = model.score(to_device(b, device))
        parts.append(pd.DataFrame({"class_id": b["dec_class"], "t_s": b["dec_t"],
                                   "counted": b["dec_counted"].astype(bool),
                                   "y": b["dec_y"], "z": s["z"], "lp_now": s["lp_now"]}))
    df = pd.concat(parts, ignore_index=True)
    return df.sort_values(["class_id", "t_s"]).reset_index(drop=True)


def run(data: Path, run_dir: Path, classes: str = "test", weights: str = "best.pt",
        batch: int = 4, device=None) -> dict:
    data, run_dir = Path(data), Path(run_dir)
    meta = json.loads((data / "meta.json").read_text())
    split = json.loads((data / "split.json").read_text())
    cfg = json.loads((run_dir / "config.json").read_text())
    ids = split[classes] if classes in split else [int(c) for c in classes.split(",")]
    device = device or pick_device()
    model = build(ModelCfg(**cfg["model"]), meta["markers"]["hand_first"], cfg["prior"], device)
    saved = torch.load(run_dir / weights, map_location="cpu", weights_only=False)
    model.load_trainable(saved["trainable"])
    corpus = Corpus(data, ids, cfg["train"]["window"])
    t0 = time.time()
    df = score_corpus(model, corpus, meta["markers"]["pad"], device, batch)
    name = classes if classes in split else "custom"
    out = run_dir / f"scores_{name}.parquet"
    df.to_parquet(out, index=False)
    per = df.groupby("class_id").size()
    return {"classes": int(len(per)), "moments": int(len(df)), "counted": int(df["counted"].sum()),
            "seconds": round(time.time() - t0, 1), "tok_per_s": round(corpus.n_tokens() / max(time.time() - t0, 1e-9)),
            "step": saved["st"]["step"], "out": str(out),
            "duplicate_moments": int(df.duplicated(["class_id", "t_s"]).sum())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--classes", default="test", help="a split name, or class ids with commas")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args(argv)
    print(json.dumps(run(a.data, a.run, a.classes, a.weights, a.batch)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
