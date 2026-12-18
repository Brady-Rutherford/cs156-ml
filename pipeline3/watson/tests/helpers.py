"""Shared by the Watson-GPT tests: paths, a skip that works with or without pytest, subprocess runs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

P3 = Path(__file__).resolve().parents[2]                     # pipeline3/
if str(P3) not in sys.path:
    sys.path.insert(0, str(P3))
BRADY_GPT = Path(os.environ.get("BRADY_GPT_DIR", "~/ai_lab/experiments/brady-gpt")).expanduser()
P2_POD = P3.parent / "pipeline2" / "pod"

try:
    import pytest

    Skipped = pytest.skip.Exception
except ImportError:  # the Brady-GPT environment has no pytest: tests/run.py runs these
    class Skipped(Exception):
        pass


def skip(reason):
    raise Skipped(reason)


def need_brady_gpt():
    if not (BRADY_GPT / "common.py").exists():
        skip(f"Brady-GPT's code is not at {BRADY_GPT} (set BRADY_GPT_DIR)")
    if str(BRADY_GPT) not in sys.path:
        sys.path.insert(0, str(BRADY_GPT))


def env(**more):
    """A subprocess environment: CPU only (deterministic; no CUDA even on a GPU pod), offline, no
    .pyc files in Brady-GPT's folder."""
    e = {**os.environ, "WG_FORCE_CPU": "1", "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
         "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false", "BRADY_GPT_DIR": str(BRADY_GPT)}
    e.update({k: str(v) for k, v in more.items()})
    return e


def run(module, *args, expect=0):
    """python -m <module> args, from pipeline3/; returns (exit code, output). Asserts the exit code."""
    r = subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=P3, env=env(), capture_output=True,
                       text=True)
    out = r.stdout + r.stderr
    if expect is not None:
        assert r.returncode == expect, f"{module} exited {r.returncode}, expected {expect}:\n{out[-3000:]}"
    return r.returncode, out


def tiny_world(root: Path) -> Path:
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("tiny.py")), str(root)], env=env(),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return root
