"""Shared pieces of Watson-GPT's training and the head-to-head: tags, models, paths, the
Brady-GPT import. Standard library only, so podstage.py and analyze.py can import it on the Mac.

Layout of the root folder the jobs read and write (~/p3w on the pod; a tiny stand-in in the tests):

    watson/                this package
    code/brady-gpt/        Brady-GPT's scripts, copied unchanged (CODE_FILES)
    env/                   Brady-GPT's pyproject.toml and uv.lock; .venv/ once setup.sh has run
    data/watson/sft/       Watson-GPT's rows: train, val, test
    data/brady/            test_spoken.jsonl: Brady-GPT's spoken test rows, each with its row number
                           in Brady-GPT's data/sft/test.jsonl
    data/classmates/       Brady-GPT's sft_classmates train rows, and its val rows outside Watson's
                           held-out classes (variant B's second tag)
    adapters/<name>/       Brady-GPT's four 7B LoRA adapters (BRADY_ADAPTERS)
    reference/             p2_window.json: Pipeline 2's per-answer losses on those rows (numbers only)
    manifest.json          sha256 of every file sent (podstage.py)
    runs/<run>/            Watson-GPT's training: sft/, spin/, dpo/, merged/, checks/, summary.json
    out/<run>/             the head-to-head: scores/, scores.parquet, generations/
The base model sits in the ordinary Hugging Face cache (~/.cache/huggingface), at BASE_REVISION.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

BASE_MODEL = "allenai/Olmo-3-1025-7B"
# The snapshot Brady-GPT was trained on (pod log of 1 Nov 2026: "verified allenai/Olmo-3-1025-7B:
# 11 files, 14.61 GB at .../snapshots/a81bae42..."). Pinned so both models sit on the same weights.
BASE_REVISION = "a81bae42db3975be1671e27b9c9a56da1a9f980f"
VOCAB = 100278  # OLMo 3 7B's tokenizer, as in pipeline2/pod/p2lib.py

TAG_BRADY = "Answer as: Brady"                   # Brady-GPT common.TAG_ME
TAG_WATSON = "Answer as: Professor Watson"       # watson/build_data.py TAG_WATSON
TAG_CLASSMATE = "Answer as: a classmate"         # Brady-GPT common.TAG_CLASSMATE
TAGS = {"brady": TAG_BRADY, "watson": TAG_WATSON}
SETS = ("brady", "watson")

# Who each model imitates (None: the pretrained model imitates nobody). `watson` is Watson-GPT
# trained with variant A (his turns x3, run `watson`); `watson_b` with variant B (his turns x3 plus
# classmates' turns x1 under their own tag, run `watsonB`), the mixture Brady-GPT as trained had.
PERSONA = {"base": None, "brady_b": "brady", "brady_a": "brady", "brady_sft_b": "brady", "brady_sft_a": "brady",
           "watson": "watson", "watson_sft": "watson", "watson_b": "watson", "watson_b_sft": "watson"}
# The three of plan 4C item 1, then the secondary ones (PREREG.md).
PRIMARY_MODELS = ("base", "brady_b", "watson")
SCORE_MODELS = ("brady_b", "base", "watson", "brady_a", "watson_sft")   # brady_b first: it has a reference
B_SCORE_MODELS = ("watson_b", "watson_b_sft", "brady_sft_b", "brady_sft_a")  # once variant B is trained
GENERATE_MODELS = ("brady_b", "watson")
# Models trained with the classmate tag as their second tag (variant B): they can also score a
# person's answer as "a classmate", the voice score of Brady-GPT's README.
KNOWS_CLASSMATE = ("brady_b", "brady_sft_b", "watson_b", "watson_b_sft")
# Same-recipe pairs (Brady's model, Watson's model). "B" is the headline (PREREG.md).
RECIPE_PAIRS = {"B": ("brady_b", "watson_b"), "A": ("brady_a", "watson"),
                "B before DPO": ("brady_sft_b", "watson_b_sft"), "A before DPO": ("brady_sft_a", "watson_sft")}
RUN_B = "watsonB"
# Pipeline 2's names for the same models (its scores are the reference for the scorer).
P2_NAME = {"base": "base", "brady_b": "dpobest-B", "brady_sft_b": "sft-B", "brady_a": "dpobest-A"}

BRADY_ADAPTERS = ("sft-A", "sft-B", "dpobest-A", "dpobest-B")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "training_args.bin")
# Brady-GPT's scripts the jobs import (train_dpo.py imports reward_model.py and retrieve.py;
# eval_context.py holds the reference scorer, hf_means). Copied unchanged; the upload records hashes.
CODE_FILES = ("common.py", "train_sft.py", "train_dpo.py", "generate.py", "merge_model.py",
              "reward_model.py", "retrieve.py", "eval_memorization.py", "eval_drift.py",
              "eval_context.py", "voice_score.py", "pyproject.toml", "uv.lock")
ENV_FILES = ("pyproject.toml", "uv.lock")  # setup.sh builds the pod's environment from these

# Generation for the head-to-head: Pipeline 2's final configuration (RESULTS.md: temperature 1.0,
# no "like" bias; p2lib.TOP_P, p2lib.MAX_NEW_TOKENS). vLLM, which Pipeline 2 sampled with, has no
# top-k; transformers adds top-k 50 unless told otherwise, so top_k=0 switches it off.
TEST_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 0, "max_new_tokens": 256}
# An answer ends where it would start another speaker's line: eval_context.STOPS + p2lib.EXTRA_STOPS,
# the stop list of Pipeline 2's test generations. The same list for both models.
STOPS = ["\nProfessor:", "\nStudent ", "\nSpeaker:", "\nBrady:", "<|user|>", "<|assistant|>", "<|system|>"]


def model_stack(key: str, root: Path, run: str, run_b: str = RUN_B) -> list[Path]:
    """The adapters that make model `key`, in order (each merged into the weights before the next):
    Brady-GPT's DPO adapters sit on the merged SFT model (brady-gpt common.load_model, merge_model.py).
    Watson-GPT A comes from runs/<run>, Watson-GPT B from runs/<run_b>."""
    root, a, r, rb = Path(root), Path(root) / "adapters", Path(root) / "runs" / run, Path(root) / "runs" / run_b
    stacks = {"base": [], "brady_b": [a / "sft-B", a / "dpobest-B"], "brady_sft_b": [a / "sft-B"],
              "brady_a": [a / "sft-A", a / "dpobest-A"], "brady_sft_a": [a / "sft-A"],
              "watson": [r / "sft", r / "dpo"], "watson_sft": [r / "sft"],
              "watson_b": [rb / "sft", rb / "dpo"], "watson_b_sft": [rb / "sft"]}
    if key not in stacks:
        raise SystemExit(f"unknown model {key!r}; known: {', '.join(stacks)}")
    return stacks[key]


def retag(content: str, tag: str) -> str:
    """The same prompt under another speaker tag (its first line), as voice_score.with_tag does."""
    first, sep, rest = content.partition("\n")
    if first not in (TAG_BRADY, TAG_WATSON, TAG_CLASSMATE) or not sep:
        raise ValueError("prompt does not start with a known speaker tag")
    return f"{tag}\n{rest}"


def resolve_base(base: str | None = None) -> str:
    """The base model's folder: `base` if given, else the pinned snapshot in the local Hugging Face
    cache (pod/setup.sh downloads it; no token, the model is public). Never downloads."""
    if base:
        return str(base)
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"{BASE_MODEL} at {BASE_REVISION[:8]} is not in the Hugging Face cache: "
                         f"run pod/setup.sh, which downloads it, or pass --base") from e


def import_brady_gpt(code: Path, base: str):
    """Brady-GPT's `common`, imported from `code` with BASE_MODEL = `base`. common.py reads the base
    model from the environment once, at import, and binds it as a default argument, so it has to be
    set before the first import, and can't change after it."""
    if os.environ.get("WG_FORCE_CPU") == "1":  # tests: deterministic CPU runs on a Mac that has MPS
        import functools

        import torch

        # an lru_cache like the original: torch._dynamo reads its __wrapped__
        torch.backends.mps.is_available = functools.lru_cache(lambda: False)
    code = Path(code).resolve()
    if not (code / "common.py").exists():
        raise SystemExit(f"no Brady-GPT code at {code} (common.py missing): run the upload first")
    if "common" in sys.modules:
        common = sys.modules["common"]
        if str(common.BASE_MODEL) != str(base) or Path(common.__file__).resolve().parent != code:
            raise RuntimeError(f"Brady-GPT's common is already imported with another base model or folder")
        return common
    os.environ["BRADY_GPT_BASE_MODEL"] = str(base)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    import common  # noqa: PLC0415

    return common


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def save_json(path, value, **kw):
    """Whole or not at all."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(value, f, **kw)
    os.replace(tmp, path)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ids_sha1(*parts) -> str:
    """A short hash of token-id lists: two scores with equal hashes are for the same tokens."""
    h = hashlib.sha1()
    for p in parts:
        h.update(json.dumps(list(p)).encode())
        h.update(b"|")
    return h.hexdigest()[:16]


def prompt_key(prompt) -> str:
    """Brady-GPT's id of an ask (common.prompt_key): 12 hex of its prompt's sha1."""
    return hashlib.sha1(prompt[0]["content"].encode()).hexdigest()[:12]


def p2_reference(p2_pod: Path) -> dict:
    """Pipeline 2's losses of Brady's spoken test answers (window prompt, with the end token, vLLM,
    3 Dec 2026): {p2 model name: {row: [loss, prompt tokens, answer tokens]}}. Numbers only; read
    from pipeline2/private/pod/{jobs,out}. Models whose files are missing are left out."""
    models = {}
    for name in sorted(set(P2_NAME.values())):
        meta_path = Path(p2_pod) / "jobs" / f"test_score_{name}.meta.json"
        out_path = Path(p2_pod) / "out" / f"test_score_{name}.out.json"
        if not (meta_path.exists() and out_path.exists()):
            continue
        meta, out = json.loads(meta_path.read_text())["items"], json.loads(out_path.read_text())
        if len(meta) != len(out):
            raise SystemExit(f"Pipeline 2 {name}: {len(out)} results for {len(meta)} items")
        models[name] = {str(m["row"]): [-x, m["n_prompt"], m["n_answer"]] for m, x in zip(meta, out)
                        if m["variant"] == "window" and m["eos"] and m["source"] == "class_turn"}
    return models


def cut_at_stops(text: str, stops=STOPS) -> tuple[str, bool]:
    """The answer up to the first stop string, as vLLM returns it (the stop itself left out)."""
    hits = [k for k in (text.find(s) for s in stops) if k >= 0]
    if not hits:
        return text, False
    return text[:min(hits)], True
