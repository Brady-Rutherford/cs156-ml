"""End-to-end check on invented classes: build -> encode -> train -> score -> AP.

Uses Pipeline 1's synthetic world (no real data), so it can run anywhere.

    # on the Mac: a tiny from-scratch model, about a minute
    python -m handtoken.smoke --work /tmp/ht_smoke --tiny --steps 150

    # on the GPU box: the real base model with LoRA for a few steps on invented classes
    python -m handtoken.smoke --work ~/p3/smoke --data DIR --base allenai/Olmo-3-1025-7B --lora-r 16 --steps 6 --window 4096

`make_data` needs Pipeline 1 on the path (it builds the invented classes). With `--data DIR`
an already-built folder is used instead, which is how the GPU box runs it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import encode, metrics, score, split, train
from .model import LossCfg, ModelCfg


def make_data(out: Path, n_classes: int = 24, seed: int = 11, minutes: float = 30.0,
              tokenizer: str = encode.DEFAULT_TOKENIZER, local_only: bool = False) -> dict:
    """Invented classes that pass QA, encoded like the real ones, with a 3-way split."""
    from oncue import labels, pcw, synthetic
    from transformers import AutoTokenizer

    from . import stream
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=local_only)
    (out / "streams").mkdir(parents=True, exist_ok=True)
    rows = []
    for sc in synthetic.world(n_classes * 2, seed, minutes=minutes):
        tb = synthetic.truth_tables(sc)
        pts = labels.points(sc.class_id, tb)
        st = stream.build(sc.class_id, tb, pts, materials=pcw.class_materials(sc.raw["class_edit_page"]))
        a = encode.encode(st, tok)
        s = encode.summary(sc.class_id, a)
        if s["n_counted"] == 0 or s["n_pos"] == 0:
            continue
        np.savez_compressed(out / "streams" / f"{sc.class_id}.npz", **a)
        rows.append(s | {"course_code": str(tb["classes"]["course_code"].iloc[0])})
        if len(rows) == n_classes:
            break
    man = pd.DataFrame(rows)
    man["outer_fold"] = np.arange(len(man)) % 4
    man.to_parquet(out / "manifest.parquet", index=False)
    meta = {"tokenizer": tokenizer, "markers": encode.marker_ids(tok), "label": stream.LABEL,
            "n_classes": len(man), "n_tok": int(man["n_tok"].sum()), "vocab": len(tok)}
    (out / "meta.json").write_text(json.dumps(meta))
    s = split.make(man, fold=0, n_val=max(2, len(man) // 6))
    (out / "split.json").write_text(json.dumps(s))
    return meta | {"split": {k: len(s[k]) for k in ("train", "val", "test")}}


def tiny_model(path: Path, vocab: int, hidden: int = 48, layers: int = 3, seed: int = 0) -> str:
    """A small randomly initialised decoder, saved so the normal loading path is used."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden,
                      num_hidden_layers=layers, num_attention_heads=4,
                      max_position_embeddings=8192, tie_word_embeddings=False)
    LlamaForCausalLM(cfg).save_pretrained(path)
    return str(path)


def run(work: Path, *, base: str | None, tiny: bool, steps: int, window: int, lora_r: int,
        data: Path | None = None, batch: int = 4, accum: int = 1, lr: float = 1e-4,
        head_lr: float = 1e-3, n_classes: int = 24, dtype: str | None = None,
        lam_lm: float = 1.0) -> dict:
    work = Path(work)
    if data is None:
        data = work / "data"
        if not (data / "split.json").exists():
            make_data(data, n_classes=n_classes)
    meta = json.loads((Path(data) / "meta.json").read_text())
    if tiny:
        base = tiny_model(work / "tiny_lm", meta.get("vocab", 100300))
    run_dir = work / "run"
    shutil.rmtree(run_dir, ignore_errors=True)
    tcfg = train.TrainCfg(data=str(data), out=str(run_dir), window=window, batch=batch,
                          accum=accum, epochs=1000.0, max_steps=steps, lr=lr, head_lr=head_lr,
                          eval_every=max(steps // 3, 1), log_every=max(steps // 10, 1),
                          eval_batch=batch)
    mcfg = ModelCfg(base=base, lora_r=0 if tiny and lora_r == 0 else lora_r, train_all=tiny and lora_r == 0,
                    dtype=dtype or ("float32" if tiny else "bfloat16"), grad_ckpt=not tiny)
    t0 = time.time()
    res = train.run(tcfg, mcfg, LossCfg(lam_lm=lam_lm))
    res["train_seconds"] = round(time.time() - t0, 1)
    sc = score.run(Path(data), run_dir, "test", "best.pt", batch)
    df = pd.read_parquet(sc["out"])
    c = df[df["counted"]]
    res["test"] = {"hand": metrics.summary(c["y"], c["z"], c["class_id"]),
                   "now": metrics.summary(c["y"], c["lp_now"], c["class_id"])}
    res["score"] = sc
    try:
        import torch
        if torch.cuda.is_available():
            res["gpu"] = {"name": torch.cuda.get_device_name(0),
                          "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
    except Exception:
        pass
    log = [json.loads(x) for x in (run_dir / "log.jsonl").read_text().splitlines()]
    rates = [r["tok_per_s"] for r in log if "tok_per_s" in r]
    res["tok_per_s_median"] = float(np.median(rates)) if rates else None
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--base", default=None)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--window", type=int, default=768)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lora-r", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--classes", type=int, default=24)
    ap.add_argument("--lam-lm", type=float, default=1.0)
    ap.add_argument("--only-data", action="store_true", help="build the invented classes and stop")
    a = ap.parse_args(argv)
    if a.only_data:
        print(json.dumps(make_data(a.work / "data", n_classes=a.classes)))
        return 0
    res = run(a.work, base=a.base, tiny=a.tiny, steps=a.steps, window=a.window, lora_r=a.lora_r,
              data=a.data, batch=a.batch, accum=a.accum, lr=a.lr, head_lr=a.head_lr,
              n_classes=a.classes, lam_lm=a.lam_lm)
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
