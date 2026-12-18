"""Download the pinned public weights into ROOT/models (the pod's setup.sh runs this once per
environment). No Hugging Face token is used (`token=False`), so a token that other jobs on a
shared pod keep in the environment is never sent.

    ~/p3v/envs/voxcpm/bin/python -m voices.fetch --root ~/p3v --what voxcpm2
    ~/p3v/envs/qwen/bin/python   -m voices.fetch --root ~/p3v --what qwen3tts
    ~/p3v/envs/eval/bin/python   -m voices.fetch --root ~/p3v --what eval
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from voices import pins  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def model_dir(root: Path, key: str) -> Path:
    return Path(root) / "models" / key


def _snapshot(root: Path, key: str, repo: str, revision: str, allow: list[str] | None = None) -> dict:
    from huggingface_hub import snapshot_download

    d = model_dir(root, key)
    snapshot_download(repo_id=repo, revision=revision, local_dir=str(d), allow_patterns=allow, token=False)
    files = sorted(p.name for p in d.iterdir() if p.is_file())
    gb = sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) / 1e9
    info = {"repo": repo, "revision": revision, "files": len(files), "gb": round(gb, 2)}
    (d / "PINNED.json").write_text(json.dumps(info, indent=1))
    return info


def cache_pinned(repo: str, revision: str, allow: list[str] | None = None) -> dict:
    """Download into the hub cache (HF_HOME) at `revision`, then point the cache's refs/main at
    it, so code that loads the repo by id alone gets exactly this revision, offline."""
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repo_id=repo, revision=revision, allow_patterns=allow, token=False))
    refs = path.parents[1] / "refs"                    # .../models--org--name/snapshots/<sha>
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(revision)
    gb = sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e9
    return {"repo": repo, "revision": revision, "gb": round(gb, 2)}


def fetch_accent(root: Path) -> dict:
    """The accent instrument: Vox-Profile's code at a pinned commit (git) and its weights."""
    import subprocess

    out = {k: cache_pinned(v["repo"], v["revision"], v.get("allow")) for k, v in pins.ACCENT_HUB.items()}
    dest = Path(root) / "vendor" / "vox-profile"
    if not (dest / ".git").exists():
        subprocess.run(["git", "clone", "-q", pins.VOXPROFILE["git"], str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "fetch", "-q", "origin"], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", pins.VOXPROFILE["commit"]], check=True)
    out["vox_profile_code"] = pins.VOXPROFILE
    (dest.parent / "VOXPROFILE_PINNED.json").write_text(json.dumps(out, indent=1))
    return out


def fetch_ft(root: Path) -> dict:
    """VoxCPM's LoRA trainer script (the tag of the pinned package)."""
    dest = Path(root) / "vendor" / "voxcpm_train" / "train_voxcpm_finetune.py"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(pins.FT_SCRIPT_URL, timeout=60) as r:
        dest.write_bytes(r.read())
    info = {"url": pins.FT_SCRIPT_URL, "sha256": sha256(dest)}
    (dest.parent / "PINNED.json").write_text(json.dumps(info, indent=1))
    return info


def fetch_maskgct(root: Path) -> dict:
    """Amphion's code at the pinned commit (git), MaskGCT's weights and w2v-BERT 2.0 (cached at
    pinned revisions; w2v-BERT is loaded by hub id inside Amphion)."""
    import subprocess

    from huggingface_hub import hf_hub_download

    m = pins.MASKGCT
    dest = Path(root) / "vendor" / "Amphion"
    if not (dest / ".git").exists():
        subprocess.run(["git", "clone", "-q", m["git"], str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "fetch", "-q", "origin"], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", m["commit"]], check=True)
    for f in m["files"]:
        hf_hub_download(m["repo"], filename=f, revision=m["revision"], token=False)
    out = {"maskgct": {"repo": m["repo"], "revision": m["revision"], "files": len(m["files"])},
           "w2v_bert": cache_pinned(m["w2v_bert"]["repo"], m["w2v_bert"]["revision"]),
           "amphion": {"git": m["git"], "commit": m["commit"]}}
    d = model_dir(root, "maskgct")
    d.mkdir(parents=True, exist_ok=True)
    (d / "PINNED.json").write_text(json.dumps(out, indent=1))
    return out


def fetch(root: Path, what: str) -> dict:
    root = Path(root).expanduser()
    if what == "maskgct":
        return fetch_maskgct(root)
    if what == "accent":
        return fetch_accent(root)
    if what == "ft":
        return fetch_ft(root)
    if what in pins.MODELS:
        m = pins.MODELS[what]
        return {what: _snapshot(root, what, m["repo"], m["revision"])}
    if what != "eval":
        raise SystemExit(f"unknown --what {what}")
    out = {}
    for key in ("whisper", "wavlm_large", "xvector"):
        e = pins.EVAL[key]
        out[key] = _snapshot(root, key, e["repo"], e["revision"], e.get("allow"))
    e = pins.EVAL["sv_ckpt"]
    out["sv_ckpt"] = _snapshot(root, "sv_ckpt", e["repo"], e["revision"], [e["file"]])
    got = sha256(model_dir(root, "sv_ckpt") / e["file"])
    if got != e["sha256"]:
        raise SystemExit(f"speaker-verification checkpoint checksum mismatch ({got[:12]}...): do not trust SIM")
    out["sv_ckpt"]["sha256_ok"] = True
    vendor = root / "vendor"
    vendor.mkdir(parents=True, exist_ok=True)
    dest = vendor / "score_similarity.py"
    with urllib.request.urlopen(pins.SCORER_URL, timeout=60) as r:      # public GitHub, pinned commit
        dest.write_bytes(r.read())
    out["scorer"] = {"url": pins.SCORER_URL, "sha256": sha256(dest)}
    (vendor / "PINNED.json").write_text(json.dumps(out["scorer"], indent=1))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--what", required=True, choices=[*pins.MODELS, "eval", "accent", "ft", "maskgct"])
    args = ap.parse_args(argv)
    print(json.dumps(fetch(args.root, args.what), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
