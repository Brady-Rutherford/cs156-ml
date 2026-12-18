"""NOT USED for training, scoring or sampling (decided 14 Dec 2026). Those run on an SSH pod:
see pod/ and the README. Modal may later host a finished model; this file is kept as a starting
point for that and still imports cleanly, but nothing in the pipeline calls it.

(Earlier plan, kept for reference:) Train Watson-GPT and run the head-to-head on Modal. Start from `pipeline3/`.

    modal run watson/modal_app.py::upload                                  # data, adapters, code, reference
    modal run watson/modal_app.py::train --run smoke --smoke               # a few steps: speed, memory
    modal run --detach watson/modal_app.py::train --run watson             # SFT, SPIN, DPO, merge (resumes)
    modal run --detach watson/modal_app.py::score --run watson             # losses -> scores.parquet
    modal run --detach watson/modal_app.py::generate --run watson          # answers for items 2 and 3
    modal run watson/modal_app.py::pull --run watson                       # results -> private/runs/watson/
    modal volume delete p3-watson                                          # when finished

What goes up (`upload`; README.md has the list with sizes): Watson-GPT's masked rows
(private/data/watson/sft), Brady-GPT's spoken test rows only (its data/sft/test.jsonl filtered to
source class_turn, each with its row number), Brady-GPT's four 7B LoRA adapters (adapter weights,
adapter_config.json, training_args.bin), Brady-GPT's scripts the jobs import (unchanged), and
Pipeline 2's per-answer losses on those test rows (numbers only, the scorer's reference). No
context files: every prompt is scored and sampled as written. No secrets: the base model is
public and is fetched once into the volume at the revision Brady-GPT was trained on.

WG_GPU picks the card (default H100; A100-80GB is cheaper per hour and slower). Jobs can be
interrupted by Modal: training saves checkpoints, scoring and sampling save every batch, and a
rerun (or Modal's retry) continues. `--minutes` stops a job cleanly; run it again to go on.
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:  # `watson` importable however this file is loaded
    sys.path.insert(0, str(HERE.parent))

from watson import wglib  # noqa: E402

GPU = os.environ.get("WG_GPU", "H100")
VOL = "/vol"
vol = modal.Volume.from_name("p3-watson", create_if_missing=True)
# Brady-GPT's uv.lock, for the packages that decide what is trained and scored (pinned as handtoken's
# image is). train_dpo.py imports reward_model.py and retrieve.py, hence sentence-transformers,
# rank-bm25 and scipy; nothing loads their models.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.14.1", "transformers==5.21.0", "peft==0.21.2", "trl==1.16.0",
                    "datasets==5.1.0", "accelerate==1.15.0", "tokenizers==0.23.3", "safetensors==0.8.0",
                    "huggingface-hub==2.3.0", "sentence-transformers==6.2.0", "rank-bm25==0.2.2",
                    "scipy==1.18.1", "scikit-learn==1.9.1", "numpy==2.5.4", "pandas==3.1.0", "pyarrow==26.0.0")
    .env({"HF_HOME": f"{VOL}/hf", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_TELEMETRY": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("watson")
)
app = modal.App("p3-watson", image=image)
gpu_job = dict(gpu=GPU, volumes={VOL: vol}, cpu=4.0, memory=32768,
               retries=modal.Retries(max_retries=1, initial_delay=10.0))

BRADY_GPT = Path(os.environ.get("BRADY_GPT_DIR", "~/ai_lab/experiments/brady-gpt")).expanduser()
P2_POD = HERE.parents[1] / "pipeline2" / "private" / "pod"
LOCAL_RUNS = HERE.parent / "private" / "runs"


# ----------------------------------------------------------------------------- remote


@app.function(volumes={VOL: vol}, timeout=60 * 60, cpu=2.0, memory=4096)
def fetch_base(revision: str = wglib.BASE_REVISION) -> str:
    """The public base model into the volume's Hugging Face cache, once; returns its folder."""
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import snapshot_download

    path = snapshot_download(wglib.BASE_MODEL, revision=revision,
                             ignore_patterns=["*.bin", "*.pth", "*.pt", "*.gguf", "*.msgpack", "*.h5", "original/*"])
    index = json.loads((Path(path) / "model.safetensors.index.json").read_text())
    missing = sorted({f for f in index["weight_map"].values() if not (Path(path) / f).exists()})
    if missing:
        raise RuntimeError(f"base model incomplete: {len(missing)} shards missing")
    vol.commit()
    gb = sum(p.stat().st_size for p in Path(path).glob("*.safetensors")) / 1e9
    print(f"base model {wglib.BASE_MODEL}@{revision[:8]}: {gb:.2f} GB of weights")
    return path


def _guarded(fn):
    """Run a job; a Python error comes back as a status instead of a failure, so Modal's retry is
    kept for crashes and preemptions rather than repeating a job that fails the same way."""
    import traceback

    try:
        return fn()
    except SystemExit as e:
        return {"status": f"failed: {e}"}
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc().strip().splitlines()
        return {"status": f"failed: {type(e).__name__}", "traceback_tail": tb[-12:]}
    finally:
        vol.commit()


@app.function(timeout=10 * 60 * 60, **gpu_job)
def train_remote(run: str, base: str, args: list[str]) -> dict:
    from watson import wgtrain

    ns = wgtrain.parser().parse_args(["--root", VOL, "--run", run, "--base", base, *args])
    return _guarded(lambda: wgtrain.run(ns, on_checkpoint=vol.commit))


@app.function(timeout=4 * 60 * 60, **gpu_job)
def score_remote(run: str, base: str, args: list[str]) -> dict:
    from watson import wgscore

    ns = wgscore.parser().parse_args(["--root", VOL, "--run", run, "--base", base, *args])
    return _guarded(lambda: wgscore.run(ns, on_checkpoint=vol.commit))


@app.function(timeout=4 * 60 * 60, **gpu_job)
def generate_remote(run: str, base: str, args: list[str]) -> dict:
    from watson import wgsample

    ns = wgsample.parser().parse_args(["--root", VOL, "--run", run, "--base", base, *args])
    return _guarded(lambda: wgsample.run(ns, on_checkpoint=vol.commit))


# ----------------------------------------------------------------------------- local


def _report(res: dict):
    print(json.dumps(res, indent=1, default=str))
    if str(res.get("status", "")).startswith("failed"):
        raise SystemExit(1)


def brady_spoken_test(brady_gpt: Path) -> tuple[bytes, int]:
    """Brady-GPT's spoken test rows, each with its row number in data/sft/test.jsonl."""
    rows = wglib.read_jsonl(brady_gpt / "data" / "sft" / "test.jsonl")
    keep = [{**r, "row": i} for i, r in enumerate(rows) if r["source"] == "class_turn"]
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep).encode(), len(keep)


def p2_reference(p2_pod: Path) -> tuple[bytes, dict]:
    """wglib.p2_reference as the file the scorer reads, and the row counts per model."""
    models = wglib.p2_reference(p2_pod)
    blob = json.dumps({"source": "pipeline2/private/pod (3 Dec 2026), vLLM", "models": models}).encode()
    return blob, {k: len(v) for k, v in models.items()}


@app.local_entrypoint()
def upload(watson: str = "private/data/watson", brady_gpt: str = str(BRADY_GPT), p2: str = str(P2_POD),
           parts: str = "data,brady,adapters,code,reference"):
    """Put on the volume what the jobs need; `--parts code` re-sends just the scripts."""
    want = {p.strip() for p in parts.split(",")}
    src, bg = Path(watson), Path(brady_gpt).expanduser()
    files: list[tuple[object, str]] = []  # (local path or bytes, remote path)
    if "data" in want:
        for split in ("train", "val", "test"):
            files.append((src / "sft" / f"{split}.jsonl", f"/data/watson/sft/{split}.jsonl"))
    if "brady" in want:
        blob, n = brady_spoken_test(bg)
        files.append((blob, "/data/brady/test_spoken.jsonl"))
        print(f"Brady-GPT spoken test rows: {n}")
    if "adapters" in want:
        for name in wglib.BRADY_ADAPTERS:
            for f in wglib.ADAPTER_FILES:
                files.append((bg / "checkpoints" / "7b" / name / f, f"/adapters/{name}/{f}"))
    if "code" in want:
        for f in wglib.CODE_FILES:
            files.append((bg / f, f"/code/brady-gpt/{f}"))
    if "reference" in want:
        blob, counts = p2_reference(Path(p2))
        files.append((blob, "/reference/p2_window.json"))
        print(f"Pipeline 2 reference losses: {counts or 'none found (the scorer then skips its Pipeline 2 check)'}")
    for local, _ in files:
        if not isinstance(local, bytes) and not Path(local).exists():
            raise SystemExit(f"missing {local}")
    import hashlib

    manifest = {}
    for local, remote in files:
        data = local if isinstance(local, bytes) else None
        if data is None:
            manifest[remote] = {"sha256": wglib.sha256(local), "bytes": Path(local).stat().st_size}
        else:
            manifest[remote] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    blob = json.dumps({"uploaded": stamp, "files": manifest}, indent=1).encode()
    with vol.batch_upload(force=True) as up:
        for local, remote in files:
            up.put_file(io.BytesIO(local) if isinstance(local, bytes) else str(local), remote)
        up.put_file(io.BytesIO(blob), f"/manifests/upload-{stamp}.json")
    LOCAL_RUNS.mkdir(parents=True, exist_ok=True)
    (LOCAL_RUNS / f"watson-upload-{stamp}.json").write_bytes(blob)
    total = sum(m["bytes"] for m in manifest.values())
    print(f"uploaded {len(files)} files, {total / 1e6:.0f} MB; manifest (hashes only) in "
          f"{LOCAL_RUNS / f'watson-upload-{stamp}.json'}")


@app.local_entrypoint()
def train(run: str = "watson", minutes: float = 480, smoke: bool = False, steps: str = "", extra: str = ""):
    """SFT -> SPIN answers -> DPO -> merge, with checks. `--smoke`: a few steps of each, to measure."""
    args = ["--minutes", str(minutes)]
    if smoke:
        args += ["--max-steps", "4", "--dpo-max-steps", "3", "--limit", "64",
                 "--steps", steps or "sft,spin,check_sft,dpo,recipe"]
    elif steps:
        args += ["--steps", steps]
    _report(train_remote.remote(run, fetch_base.remote(), args + extra.split()))


@app.local_entrypoint()
def score(run: str = "watson", models: str = "", minutes: float = 180, smoke: bool = False, extra: str = ""):
    """Every model's loss on every real test answer -> out/<run>/scores.parquet."""
    args = ["--minutes", str(minutes)]
    if models or smoke:
        args += ["--models", models or "brady_b,base,watson"]
    if smoke:
        args += ["--limit", "32"]
    _report(score_remote.remote(run, fetch_base.remote(), args + extra.split()))


@app.local_entrypoint()
def generate(run: str = "watson", models: str = "", minutes: float = 180, smoke: bool = False, extra: str = ""):
    """One answer per test row from each fine-tuned model, own and swapped prompts."""
    args = ["--minutes", str(minutes)]
    if models:
        args += ["--models", models]
    if smoke:
        args += ["--limit", "32"]
    _report(generate_remote.remote(run, fetch_base.remote(), args + extra.split()))


@app.local_entrypoint()
def pull(run: str = "watson", dest: str = str(LOCAL_RUNS), adapters: bool = False):
    """Results into private/runs/<run>/ (git-ignored). `--adapters` also fetches Watson-GPT's two
    LoRA adapters (160 MB each; they can regurgitate class text: they stay private)."""
    out = Path(dest) / run
    wanted = [f"/runs/{run}/summary.json", f"/runs/{run}/log.txt", f"/runs/{run}/sft/log_history.json",
              f"/runs/{run}/dpo/log_history.json", f"/out/{run}/scores.parquet", f"/out/{run}/scores_meta.json",
              f"/out/{run}/inputs.json", f"/out/{run}/generations/summary.json"]
    for folder in (f"/runs/{run}/done", f"/out/{run}/generations"):
        try:
            wanted += [f"/{e.path.lstrip('/')}" for e in vol.listdir(folder) if e.path.endswith((".json", ".jsonl"))]
        except Exception:  # noqa: BLE001 - not there yet
            pass
    if adapters:
        for step in ("sft", "dpo"):
            wanted += [f"/runs/{run}/{step}/{f}" for f in ("adapter_config.json", "adapter_model.safetensors")]
    got = 0
    for remote in sorted(set(wanted)):
        local = out / remote.split(f"/{run}/", 1)[1]
        try:
            local.parent.mkdir(parents=True, exist_ok=True)
            with open(local, "wb") as f:
                vol.read_file_into_fileobj(remote.lstrip("/"), f)
            got += 1
        except Exception:  # noqa: BLE001
            local.unlink(missing_ok=True)
            print(f"  not on the volume (yet): {remote}")
    print(f"pulled {got} files into {out}")
