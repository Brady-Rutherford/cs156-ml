"""On the rented GPU: rebuild the embedding-dependent tables with another encoder.

    pod_build.py prepare|embed|features|merge|vectors|compare  [--slices N] [--slice K]

The encoder comes from the environment, set by pod_run.sh BEFORE `oncue` is imported:
ONCUE_EMB, ONCUE_EMB_DIM, ONCUE_EMB_BATCH, ONCUE_EMB_DEVICE, ONCUE_WORK_DIR (the build folder,
pipeline1/data/work_<tag>) and ONCUE_GPU_GB (a hard cap on this process's GPU memory).

  prepare   link the staged tables into the build folder (frames.parquet is copied: embed rewrites it)
  embed     oncue.embed: one vector per transcript frame -> frames_emb.npy
  features  oncue.features for slice K of N (classes K, K+N, ...), in its own folder, sharing the cache
  merge     the slices -> features.parquet + features_emb.npy, emb_row renumbered
  vectors   the content store's items re-embedded -> vectors/embeddings.npy
  compare   the rebuilt features against the Mac's 18 Oct features (column by column)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
P1 = REPO / "pipeline1"
sys.path.insert(0, str(P1))

WORK = Path(os.environ["ONCUE_WORK_DIR"]).resolve()
ROOT = Path(os.environ.get("ONCUE_BUILD_ROOT", WORK)).resolve()     # the build folder (slices sit under it)
SRC = P1 / "data" / "tables_src"
REF = P1 / "data" / "ref"


def cap_gpu() -> None:
    gb = os.environ.get("ONCUE_GPU_GB")
    if not gb:
        return
    import torch

    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(gb) * 2 ** 30 / total))


def link_tables(dst: Path, src: Path, copy=()) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        t = dst / f.name
        if t.exists() or t.is_symlink():
            continue
        if f.name in copy:
            shutil.copy2(f, t)
        else:
            t.symlink_to(f.resolve())


def todo_classes() -> list[int]:
    classes = pd.read_parquet(SRC / "classes.parquet", columns=["class_id"])
    pts = set(pd.read_parquet(SRC / "points.parquet", columns=["class_id"])["class_id"].astype(int))
    return [int(c) for c in classes["class_id"].astype(int) if int(c) in pts]


def cmd_prepare(a) -> None:
    link_tables(ROOT / "tables", SRC, copy=("frames.parquet",))
    print("prepared", ROOT / "tables")


def cmd_embed(a) -> None:
    cap_gpu()
    from oncue import config, embed

    assert config.TABLES_DIR == ROOT / "tables", config.TABLES_DIR
    rc = embed.cli(SimpleNamespace(extra=["--model", config.EMB, "--batch", str(config.EMB_BATCH)]))
    meta = json.loads((config.TABLES_DIR / "frames_emb.json").read_text())
    assert rc == 0 and meta["model"] == config.EMB and meta["dim"] == config.EMB_DIM, meta
    print("embed ok:", meta)


def cmd_features(a) -> None:
    cap_gpu()
    ids = todo_classes()[a.slice::a.slices]
    link_tables(WORK / "tables", ROOT / "tables")
    cache = WORK / "cache"
    if not cache.exists():
        (ROOT / "cache").mkdir(parents=True, exist_ok=True)
        cache.symlink_to(ROOT / "cache")
    from oncue import config, features

    assert config.TABLES_DIR == WORK / "tables", config.TABLES_DIR
    t0 = time.time()
    rc = features.cli(SimpleNamespace(extra=["--model", config.EMB, "--no-edu"], class_ids=ids))
    assert rc == 0
    print(f"slice {a.slice}/{a.slices}: {len(ids)} classes in {time.time() - t0:.0f} s")


def cmd_collect(a) -> None:
    """Which texts does the features stage send to the encoder? Run it once with the offline
    stand-in encoder (no model, no GPU) and record every text. The list is the same for every
    encoder, so each one is then run once over it on the GPU and the real features stage reads
    the vectors from the cache, on CPU, in as many parallel slices as there are cores."""
    ids = todo_classes()[a.slice::a.slices]
    link_tables(WORK / "tables", SRC)
    from oncue import embed, features

    seen: set[str] = set()
    plain = embed.Embedder.encode

    def recording(self, texts):
        seen.update(embed._clean_text(t) for t in texts)
        return plain(self, texts)

    embed.Embedder.encode = recording
    rc = features.cli(SimpleNamespace(extra=["--model", embed.HASH_MODEL, "--no-edu"], class_ids=ids))
    assert rc == 0
    seen.discard("")
    pd.DataFrame({"text": sorted(seen)}).to_parquet(ROOT / f"texts_{a.slice}.parquet", index=False)
    print(f"collect slice {a.slice}/{a.slices}: {len(ids)} classes, {len(seen):,} texts")


def cmd_encode(a) -> None:
    """Every collected text, every frame and every content-store item through the encoder, once,
    into the cache of this build."""
    cap_gpu()
    from oncue import config
    from oncue.embed import Embedder, _clean_text

    texts: set[str] = set()
    for f in sorted((P1 / "data" / "work_collect").glob("texts_*.parquet")):
        texts.update(pd.read_parquet(f)["text"])
    n_collected = len(texts)
    texts.update(_clean_text(t) for t in pd.read_parquet(SRC / "frames.parquet", columns=["text_norm"])["text_norm"])
    texts.update(_clean_text(t) for t in pd.read_parquet(P1 / "data" / "vectors_src" / "items.parquet", columns=["text"])["text"])
    texts.discard("")
    order = sorted(texts, key=len)
    if os.environ.get("ONCUE_ENCODE_PART"):               # "i/n": every n-th text, for parallel CPU processes
        i, n = (int(x) for x in os.environ["ONCUE_ENCODE_PART"].split("/"))
        order = order[i::n]
    emb = Embedder(config.EMB)
    t0, step = time.time(), 32768
    for s in range(0, len(order), step):
        emb.encode(order[s:s + step])
        emb._mem.clear()
        if (s // step) % 8 == 0:
            print(f"encode: {min(s + step, len(order)):,}/{len(order):,} texts, {time.time() - t0:.0f} s", flush=True)
    print(f"encode ok: {len(order):,} texts ({n_collected:,} from the features stage), {emb.n_encoded:,} newly encoded "
          f"with {emb.model_name} on {emb.device}, {time.time() - t0:.0f} s")


def cmd_merge(a) -> None:
    order = todo_classes()
    parts, embs = {}, {}
    for k in range(a.slices):
        t = ROOT / "slices" / str(k) / "tables"
        f = pd.read_parquet(t / "features.parquet")
        e = np.load(t / "features_emb.npy", mmap_mode="r")
        assert len(f) == len(e)
        for cid, g in f.groupby("class_id", sort=False):
            parts[int(cid)] = g
            embs[int(cid)] = (e, g["emb_row"].to_numpy(int))
    missing = [c for c in order if c not in parts]
    assert not missing, f"{len(missing)} classes missing"
    n = sum(len(parts[c]) for c in order)
    width = next(iter(embs.values()))[0].shape[1]
    assert width == 4 * int(os.environ["ONCUE_EMB_DIM"]), f"pooled width {width}: another encoder was used"
    out = np.lib.format.open_memmap(ROOT / "tables" / "features_emb.npy", mode="w+", dtype=np.float16,
                                    shape=(n, width))
    frames, off = [], 0
    for c in order:
        g = parts[c].copy()
        e, rows = embs[c]
        out[off:off + len(g)] = e[rows]
        g["emb_row"] = pd.array(np.arange(len(g)) + off, dtype="Int64")
        off += len(g)
        frames.append(g)
    out.flush()
    del out
    feat = pd.concat(frames, ignore_index=True)
    feat.to_parquet(ROOT / "tables" / "features.parquet", index=False)
    print(f"merged {a.slices} slices: {len(feat):,} rows, {feat['class_id'].nunique()} classes, emb width {width}")


def cmd_vectors(a) -> None:
    cap_gpu()
    from oncue import config
    from oncue.embed import Embedder

    items = pd.read_parquet(P1 / "data" / "vectors_src" / "items.parquet")
    vecs = Embedder(config.EMB).encode(list(items["text"]))
    assert vecs.shape == (len(items), config.EMB_DIM), vecs.shape
    out = ROOT / "vectors"
    out.mkdir(parents=True, exist_ok=True)
    items.to_parquet(out / "items.parquet", index=False)
    np.save(out / "embeddings.npy", np.asarray(vecs, dtype=np.float16))
    (out / "meta.json").write_text(json.dumps({"model": config.EMB, "dim": int(vecs.shape[1]), "n_items": len(items)}))
    print(f"vectors: {len(items)} items, dim {vecs.shape[1]}")


EMB_COLS = ("topic_shift", "own_sim", "poll_res_my", "pcw_res_Q", "pcw_block_pos_Q", "lo_sim", "sg_sim",
            "pcw_res_A", "pcw_res_gap", "pcw_unspent", "pcw_res_ref", "pcw_bm25_gap", "pcw_invest",
            "pcw_block_pos")


def cmd_compare(a) -> None:
    """Rebuilt features vs the Mac's. Columns that never read an embedding must be identical;
    the embedding columns are identical only when the encoder is the Mac's (bge-small)."""
    path = (ROOT / "slices" / str(a.slice) / "tables" / "features.parquet") if a.slice is not None \
        else ROOT / "tables" / "features.parquet"
    new = pd.read_parquet(path)
    old = pd.read_parquet(REF / "features_mac.parquet")
    old = old[old["class_id"].isin(new["class_id"].unique())]
    m = new.merge(old, on=["class_id", "t_s"], how="outer", suffixes=("", "__mac"), indicator=True)
    print(f"rows: rebuilt {len(new):,}, Mac {len(old):,}, matched {int((m['_merge'] == 'both').sum()):,}; "
          f"columns only here {sorted(set(new.columns) - set(old.columns))}, only on the Mac {sorted(set(old.columns) - set(new.columns))}")
    m = m[m["_merge"] == "both"]
    rows = []
    for c in new.columns:
        if c in ("class_id", "t_s", "emb_row") or f"{c}__mac" not in m:
            continue
        x, y = m[c], m[f"{c}__mac"]
        if pd.api.types.is_numeric_dtype(x):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            same_nan = np.isnan(xv) == np.isnan(yv)
            d = np.abs(xv - yv)[~np.isnan(xv) & ~np.isnan(yv)]
            rows.append({"column": c, "embedding": c in EMB_COLS, "nan_pattern_same": float(same_nan.mean()),
                         "identical": float((d == 0).mean()) if len(d) else 1.0,
                         "max_abs_diff": float(d.max()) if len(d) else 0.0,
                         "corr": float(np.corrcoef(xv[~np.isnan(xv) & ~np.isnan(yv)], yv[~np.isnan(xv) & ~np.isnan(yv)])[0, 1])
                         if len(d) > 2 and np.nanstd(xv) > 0 and np.nanstd(yv) > 0 else np.nan})
        else:
            rows.append({"column": c, "embedding": False, "nan_pattern_same": 1.0,
                         "identical": float((x.astype(str) == y.astype(str)).mean()), "max_abs_diff": np.nan, "corr": np.nan})
    r = pd.DataFrame(rows)
    plain = r[~r["embedding"]]
    bad = plain[(plain["identical"] < 1) | (plain["nan_pattern_same"] < 1)]
    print(f"columns that read no embedding: {len(plain)}; identical to the Mac's: {len(plain) - len(bad)}")
    if len(bad):
        print(bad.to_string(index=False))
    print("embedding columns:")
    print(r[r["embedding"]].round(5).to_string(index=False))
    r.to_csv(ROOT / ("compare_slice.csv" if a.slice is not None else "compare.csv"), index=False)


def limit_threads() -> None:
    """The thread budget pod_run.sh gave this process (the container's CPU quota is small and shared)."""
    n = int(os.environ.get("ONCUE_THREADS") or 0)
    if n:
        import torch

        torch.set_num_threads(n)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass


def main() -> int:
    limit_threads()
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("prepare", "collect", "encode", "embed", "features", "merge", "vectors", "compare"))
    ap.add_argument("--slices", type=int, default=1)
    ap.add_argument("--slice", type=int, default=None)
    a = ap.parse_args()
    globals()[f"cmd_{a.command}"](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
