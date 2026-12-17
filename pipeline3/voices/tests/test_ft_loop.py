"""pod/ft.sh end to end with a fake trainer, the fake synthesiser and fake checks: a freshly
prepared run, the loop's first pass (no checkpoint yet: the empty-match case that once aborted it
under `set -euo pipefail`), and no sample text in the console output or ft.log."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import make_pod_root
from test_variants_ft import _extra, _ft_root

HERE = Path(__file__).resolve().parents[1]                 # pipeline3/voices
SECRET = "secret classroom words"

FAKE_TRAINER = f'''
import json, shutil, sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[sys.argv.index("--config_path") + 1]).read_text())
save = Path(cfg["save_path"]); save.mkdir(parents=True, exist_ok=True)
latest = save / "latest"
start = json.loads((latest / "training_state.json").read_text())["step"] + 1 if (latest / "training_state.json").exists() else 0
with open(save / "train.log", "a") as log:
    for step in range(start, cfg["num_iters"]):
        if step % 10 == 0:
            log.write(f"step {{step}} train loss/total {{3.0 - step / 1000:.4f}}\\n")
        if step % cfg["save_interval"] == 0 or step == cfg["num_iters"] - 1:
            d = save / f"step_{{step:07d}}"
            d.mkdir(exist_ok=True)
            (d / "lora_config.json").write_text(json.dumps({{"lora_config": {{}}}}))
            (d / "training_state.json").write_text(json.dumps({{"step": step}}))
            log.write(f"step {{step}} val loss/total {{2.0 - step / 2000:.4f}}\\n")
            print(f"[Audio] Generating sample 0 with text: {SECRET}", flush=True)
            if latest.exists():
                shutil.rmtree(latest)
            shutil.copytree(d, latest)
'''


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_ft_loop_from_a_fresh_run(tmp_path):
    p3v = tmp_path / "p3v"
    root = make_pod_root(p3v)
    _ft_root(root)
    _extra(root)
    shutil.copytree(HERE, p3v / "code" / "voices", ignore=shutil.ignore_patterns("tests", "__pycache__"))
    for env in ("voxcpm", "eval", "accent"):
        b = p3v / "envs" / env / "bin"
        b.mkdir(parents=True)
        (b / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        (b / "python").chmod(0o755)
    (p3v / "models" / "voxcpm2").mkdir(parents=True)
    (p3v / "vendor" / "voxcpm_train").mkdir(parents=True)
    (p3v / "vendor" / "voxcpm_train" / "train_voxcpm_finetune.py").write_text(FAKE_TRAINER)
    env = {**os.environ, "P3V": str(p3v), "LOCK": "0", "PERSON": "brady", "RUN": "t1", "STEPS": "200",
           "CKPT_STEPS": "100", "MINUTES": "5", "CHUNK_MIN": "1", "FT_FAKE": "1", "CHECKS_FAKE": "1"}
    ft_sh = p3v / "code" / "voices" / "pod" / "ft.sh"
    prep = subprocess.run(["bash", str(ft_sh), "prepare"], env=env, capture_output=True, text=True, timeout=300)
    assert prep.returncode == 0, prep.stdout[-2000:] + prep.stderr[-2000:]
    loop = subprocess.run(["bash", str(ft_sh), "loop"], env=env, capture_output=True, text=True, timeout=600)
    out = loop.stdout + loop.stderr
    assert loop.returncode == 0, out[-3000:]
    assert "all 200 steps done" in out
    rd = p3v / "runs" / "ft" / "brady" / "t1"
    rows = list(csv.DictReader(open(rd / "results.csv")))
    work = [r for r in rows if r["ref"] == "accent+long"]
    old_ref = [r for r in rows if r["ref"] == "default"]
    assert [int(r["step"]) for r in work] == [0, 100, 199] and [int(r["step"]) for r in old_ref] == [199]
    assert all(r["accent_js"] not in ("", None) and r["val_loss"] not in ("", None) for r in work)
    assert (p3v / "out" / "voxcpm2-ft-t1-s000100@accent+long" / "accent" / "manifest.jsonl").exists()
    assert (p3v / "out" / "voxcpm2-ft-t1-s000199" / "accent" / "manifest.jsonl").exists()
    assert sum(r["suggested"] == "True" for r in rows) <= 1 and all(r["suggested"] != "True" for r in old_ref)
    assert SECRET not in out and SECRET not in (p3v / "logs" / "ft.log").read_text()
    assert SECRET in (p3v / "logs" / "ft.full.log").read_text()                    # kept on the pod only
    status = subprocess.run(["bash", str(ft_sh), "status"], env=env, capture_output=True, text=True, timeout=120)
    assert status.returncode == 0 and "accent_js" in status.stdout and SECRET not in status.stdout



@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_ft_loop_for_watson(tmp_path):
    from test_variants_ft import _heyman

    from voices import tts
    p3v = tmp_path / "p3v"
    root = make_pod_root(p3v)
    _heyman(root)
    d = root / "data" / "ft" / "watson"
    rows = []
    for k in range(10):
        from conftest import person_audio

        from voices import audio
        cid = f"watsonft_400_{k:08d}"
        audio.write_wav(d / "wav" / f"{cid}.wav", person_audio("watson", 6.0, 24000, 950 + k), 24000)
        rows.append({"clip_id": cid, "split": "val" if k >= 8 else "train", "file": f"wav/{cid}.wav", "dur_s": 6.0,
                     "text": f"a training sentence number {k}."})
    tts.write_jsonl(d / "index.jsonl", rows)
    shutil.copytree(HERE, p3v / "code" / "voices", ignore=shutil.ignore_patterns("tests", "__pycache__"))
    for env in ("voxcpm", "eval", "accent"):
        b = p3v / "envs" / env / "bin"
        b.mkdir(parents=True)
        (b / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        (b / "python").chmod(0o755)
    (p3v / "models" / "voxcpm2").mkdir(parents=True)
    (p3v / "vendor" / "voxcpm_train").mkdir(parents=True)
    (p3v / "vendor" / "voxcpm_train" / "train_voxcpm_finetune.py").write_text(FAKE_TRAINER)
    env = {**os.environ, "P3V": str(p3v), "LOCK": "0", "PERSON": "watson", "RUN": "r1", "STEPS": "200",
           "CKPT_STEPS": "50", "VALID_STEPS": "100", "STOP_AT": "150", "FT_EVAL_STEPS": "0,100", "MINUTES": "5",
           "CHUNK_MIN": "1", "FT_FAKE": "1", "CHECKS_FAKE": "1"}
    ft_sh = p3v / "code" / "voices" / "pod" / "ft.sh"
    for step in ("prepare", "loop"):
        r = subprocess.run(["bash", str(ft_sh), step], env=env, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    out = r.stdout + r.stderr
    assert SECRET not in out
    cfg = json.loads((p3v / "runs" / "ft" / "watson" / "r1" / "config.yaml").read_text())
    assert cfg["save_interval"] == 50 and cfg["valid_interval"] == 100
    res = list(csv.DictReader(open(p3v / "runs" / "ft" / "watson" / "r1" / "results.csv")))
    assert sorted((int(x["step"]), x["ref"]) for x in res) == [(0, "heyman"), (0, "long"), (100, "heyman"), (100, "long")]
    man = tts.read_jsonl(p3v / "out" / "voxcpm2-ft-watson-r1-s000100@heyman" / "accent" / "manifest.jsonl")
    assert sum(m["text"].startswith("Hey man,") for m in man) == 3 and all(m["person"] == "watson" for m in man)
    assert not (p3v / "out" / "voxcpm2-ft-r1-s000100@heyman").exists()          # no collision with Brady's r1
