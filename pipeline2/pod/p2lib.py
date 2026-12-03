"""Shared pieces of Pipeline 2's pod run (3 Dec 2026): constants, job format, small helpers.

Standard library only at import, so run_jobs.py works on the pod without the training
environment. Anything that needs the Brady-GPT code calls `brady_gpt()` first, which puts that
folder on sys.path.

The job format. vllm_sample.py wants every request spelled out; a grid repeats each prompt many
times, so job files here are compact and `expand()` turns one into what vllm_sample.py reads:

    scoring     {"kind": "score", "model", "unique_prompts": [[ids]], "answers": [[ids]],
                 "items": [[prompt index, answer index]], "max_model_len"}
    generation  {"kind": "gen", "model", "unique_prompts": [[ids]], "requests": {"prompt": [index],
                 "temperature": [..], "like_bias": [..], "seed": [..]}, "like_ids", "top_p",
                 "max_new_tokens", "eos_token_id", "stop", "max_model_len"}

`model` is a short key (a folder under ~/models on the pod), never a path. Jobs are gzipped
(`<name>.json.gz`: token ids compress about 3x). Beside each job, `<name>.meta.json` says what
every item is (numbers and short labels only, no text); it stays on the Mac.
"""

import gzip
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "private" / "pod"  # on the Mac: gitignored. jobs/, out/, results/

# OLMo 3 7B's tokenizer (100,278 tokens). Every token whose text, stripped and lower-cased, is
# the word; build_jobs.py and like_check.py check these against the tokenizer they load.
LIKE_IDS = [1093, 4908, 9086, 13246, 21170, 62648]
THINK_IDS = [1781, 21834, 27963, 39787, 93219]
I_IDS = [40, 358, 25494]
VOCAB = 100278

MODELS = ("dpobest-B", "base", "sft-B", "dpobest-A")  # dpobest-B first: it is the final model
VAL_MODEL = "dpobest-B"
GRID_TEMPERATURES = (0.8, 1.0)
GRID_LIKE_BIAS = (0.0, -0.25, -0.5, -0.75, -1.0, -1.5)
GRID_PROMPTS = ("full", "full_retr2")
CHECK_BIAS, CHECK_ASKS, CHECK_TEMPERATURE = -100.0, 40, 0.8  # is the bias applied at all?
TOP_P, MAX_NEW_TOKENS = 0.95, 256
EXTRA_STOPS = ["<|user|>", "<|assistant|>", "<|system|>"]  # the base model was never taught to stop
MAX_CLASS_TOKENS = 28000  # cap on the class so far, as in eval_context.py
FEWSHOT = 8
SCORE_TOKENS_PER_S = 21000  # measured 3-4 Nov on an RTX Pro 6000, for the time estimate only


def brady_gpt(path=None):
    """The Brady-GPT folder, put on sys.path: `path`, $BRADY_GPT_DIR, the current folder if it is
    one, then the Mac's and the pod's usual places."""
    for c in (path, os.environ.get("BRADY_GPT_DIR"), Path.cwd(), Path.home() / "ai_lab/experiments/brady-gpt",
              Path.home() / "brady-gpt"):
        if c and (Path(c) / "vllm_sample.py").exists() and (Path(c) / "common.py").exists():
            c = Path(c).resolve()
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return c
    sys.exit("can't find the Brady-GPT folder (common.py, vllm_sample.py): set BRADY_GPT_DIR")


def job_names(stage):
    if stage == "val":
        return [f"val_score_{VAL_MODEL}", f"val_gen_{VAL_MODEL}"]
    return [f"test_{kind}_{m}" for m in MODELS for kind in ("score", "gen")]


def save_json(path, value, **kw):
    """Whole or not at all."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(value, f, **kw)
    os.replace(tmp, path)


def job_path(jobs_dir, name):
    return Path(jobs_dir) / f"{name}.json.gz"


def save_job(path, job):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", compresslevel=5) as f:
        json.dump(job, f)
    os.replace(tmp, path)


def load_job(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def max_model_len(longest):
    """vLLM's max_model_len for a job whose longest prompt + answer is `longest` tokens: the same
    rule as eval_context.main."""
    return max(4096, min(65536, 1024 * (longest // 1024 + 2)))


def word_ids(tok, word):
    """Every token id whose decoded text, stripped and lower-cased, is `word`."""
    return sorted(i for i in range(len(tok)) if tok.decode([i]).strip().lower() == word)


def capital_ids(tok, word):
    """As word_ids, but case-sensitive (for the pronoun "I")."""
    return sorted(i for i in range(len(tok)) if tok.decode([i]).strip() == word)


_PCW_LINE = re.compile(r"(?m)^My pre-class work: .*(?:\n|$)")


def remove_pcw(content):
    """A spoken-answer prompt without its `My pre-class work: ...` line (prepare_data.context writes
    it as one line of the context block, between the header and `Professor: `). Returns
    (prompt, changed)."""
    k = content.find("\n\nProfessor: ")
    top, body = (content[:k], content[k:]) if k >= 0 else (content, "")
    new_top, n = _PCW_LINE.subn("", top)
    if not n:
        return content, False
    return re.sub(r"\n{3,}", "\n\n", new_top).rstrip("\n") + body, True


def expand(job):
    """A compact job -> the job vllm_sample.py reads (without `adapter`, which the pod adds)."""
    P = job["unique_prompts"]
    if job["kind"] == "score":
        A = job["answers"]
        return {"score": [{"prompt": P[p], "answer": A[a]} for p, a in job["items"]],
                "max_model_len": job["max_model_len"]}
    r = job["requests"]
    n = len(r["prompt"])
    assert len(r["temperature"]) == len(r["like_bias"]) == len(r["seed"]) == n
    bias = {b: ({str(t): float(b) for t in job["like_ids"]} if b else None) for b in set(r["like_bias"])}
    return {"prompts": [P[i] for i in r["prompt"]], "n": 1, "temperature": r["temperature"][0],
            "temperatures": r["temperature"], "logit_biases": [bias[b] for b in r["like_bias"]],
            "seeds": r["seed"], "top_p": job["top_p"], "max_new_tokens": job["max_new_tokens"],
            "eos_token_id": job["eos_token_id"], "stop": job["stop"], "max_model_len": job["max_model_len"]}


def n_items(job):
    return len(job["items"]) if job["kind"] == "score" else len(job["requests"]["prompt"])


def validate_final(final):
    """The final configuration the test stage needs, checked."""
    problems = []
    if final.get("prompt") not in GRID_PROMPTS:
        problems.append(f"prompt must be one of {GRID_PROMPTS}")
    if not isinstance(final.get("temperature"), (int, float)) or not 0 < final["temperature"] <= 2:
        problems.append("temperature must be a number in (0, 2]")
    if not isinstance(final.get("like_bias"), (int, float)) or not -100 <= final["like_bias"] <= 0:
        problems.append("like_bias must be a number in [-100, 0]")
    if problems:
        sys.exit("final config: " + "; ".join(problems))
    return {"prompt": final["prompt"], "temperature": float(final["temperature"]), "like_bias": float(final["like_bias"])}
