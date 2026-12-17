"""On the MAC: build exactly what pod/push.sh sends, in the pod's layout, and say what it is.

    ../.venv/bin/python -m watson.podstage --out private/pod_stage        # from pipeline3/ (push.sh runs this)

Written under --out (git-ignored, under private/), in the layout wglib.py describes:
    data/watson/sft/{train,val,test}.jsonl     Watson-GPT's rows (links to the built files)
    data/brady/test_spoken.jsonl               Brady-GPT's spoken test rows only, each with its row
                                               number in its data/sft/test.jsonl (written)
    data/classmates/{train,val}.jsonl          Brady-GPT's sft_classmates rows for variant B (written):
                                               all train rows; val rows outside Watson's held-out classes
    adapters/<name>/                           Brady-GPT's four 7B adapters (links)
    code/brady-gpt/                            Brady-GPT's scripts the jobs import, unchanged (links)
    env/{pyproject.toml,uv.lock}               Brady-GPT's environment, for setup.sh (links)
    reference/p2_window.json                   Pipeline 2's per-answer losses on Brady's rows (numbers)
    manifest.json                              every file's sha256 and size, and the counts below
push.sh copies links as files (rsync -L). Refuses if a held-out Watson class appears among the
classmates' rows it sends, or among Brady-GPT's training classes. Prints counts only, never text.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from . import wglib

HERE = Path(__file__).resolve().parent
P3 = HERE.parent
BRADY_GPT = Path(os.environ.get("BRADY_GPT_DIR", "~/ai_lab/experiments/brady-gpt")).expanduser()


def classes(rows):
    return {r["class_id"] for r in rows}


def link(src: Path, dst: Path):
    if not src.exists():
        raise SystemExit(f"missing {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src.resolve())


def write(dst: Path, rows):
    wglib.write_jsonl(dst, rows)


def stage(out: Path, watson: Path, brady_gpt: Path, p2_pod: Path) -> dict:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    counts = {}
    w = {s: wglib.read_jsonl(watson / "sft" / f"{s}.jsonl") for s in ("train", "val", "test")}
    held_out = classes(w["val"]) | classes(w["test"])
    for s in w:
        link(watson / "sft" / f"{s}.jsonl", out / "data/watson/sft" / f"{s}.jsonl")
        counts[f"watson_{s}"] = {"rows": len(w[s]), "classes": len(classes(w[s]))}

    # Brady-GPT's own rows: its held-out classes are not Watson's training classes, and Watson's
    # held-out classes were never in Brady-GPT's training data
    b_train = wglib.read_jsonl(brady_gpt / "data/sft/train.jsonl")
    cm = {s: wglib.read_jsonl(brady_gpt / "data/sft_classmates" / f"{s}.jsonl") for s in ("train", "val")}
    seen_by_brady_gpt = classes(b_train) | classes(cm["train"])
    if held_out & seen_by_brady_gpt:
        raise SystemExit(f"{len(held_out & seen_by_brady_gpt)} of Watson's held-out classes are in Brady-GPT's training data")
    b_test = wglib.read_jsonl(brady_gpt / "data/sft/test.jsonl")
    spoken = [{**r, "row": i} for i, r in enumerate(b_test) if r["source"] == "class_turn"]
    write(out / "data/brady/test_spoken.jsonl", spoken)
    counts["brady_test_spoken"] = {"rows": len(spoken), "classes": len(classes(spoken))}
    if classes(spoken) & classes(w["train"]):
        raise SystemExit("a class of Brady's test answers is among Watson-GPT's training classes")

    # Variant B's second tag: classmates' rows. Train: every row (all from Brady-GPT's training
    # classes). Val: Brady-GPT's validation rows, minus any from Watson's held-out classes.
    keep_val = [r for r in cm["val"] if r["class_id"] not in held_out]
    for name, rows in (("train", cm["train"]), ("val", keep_val)):
        bad = classes(rows) & held_out
        tags = {r["prompt"][0]["content"].partition("\n")[0] for r in rows}
        if bad or tags != {wglib.TAG_CLASSMATE}:
            raise SystemExit(f"classmates {name}: {len(bad)} held-out classes, tags ok: {tags == {wglib.TAG_CLASSMATE}}")
        write(out / "data/classmates" / f"{name}.jsonl", rows)
        counts[f"classmates_{name}"] = {"rows": len(rows), "classes": len(classes(rows)),
                                        "in_watson_held_out_classes": 0}
    counts["classmates_val"]["dropped_from_watson_held_out_classes"] = len(cm["val"]) - len(keep_val)
    counts["classmates_train"]["in_watson_train_classes"] = sum(r["class_id"] in classes(w["train"]) for r in cm["train"])

    for name in wglib.BRADY_ADAPTERS:
        for f in wglib.ADAPTER_FILES:
            link(brady_gpt / "checkpoints/7b" / name / f, out / "adapters" / name / f)
    for f in wglib.CODE_FILES:
        link(brady_gpt / f, out / "code/brady-gpt" / f)
    for f in wglib.ENV_FILES:
        link(brady_gpt / f, out / "env" / f)
    ref = wglib.p2_reference(p2_pod)
    wglib.save_json(out / "reference/p2_window.json", {"source": "pipeline2/private/pod (3 Dec 2026), vLLM", "models": ref})
    counts["pipeline2_reference_rows"] = {k: len(v) for k, v in ref.items()}

    files = {}
    for p in sorted(out.rglob("*")):
        if p.is_file():
            files[str(p.relative_to(out))] = {"sha256": wglib.sha256(p), "bytes": p.stat().st_size}
    manifest = {"files": files, "counts": counts,
                "megabytes": round(sum(f["bytes"] for f in files.values()) / 1e6, 1),
                "megabytes_by_part": {part: round(sum(f["bytes"] for k, f in files.items() if k.startswith(part)) / 1e6, 1)
                                      for part in ("data/watson", "data/brady", "data/classmates", "adapters", "code", "env", "reference")}}
    wglib.save_json(out / "manifest.json", manifest, indent=1)
    (out / "SHA256SUMS").write_text("".join(f"{v['sha256']}  {k}\n" for k, v in files.items()))
    return manifest


def gate_copy(out: Path, gate: Path) -> int:
    """For the privacy gate only (never sent): Watson's rows without their first line, the tag,
    which names the professor on purpose. build_data.py's own scan leaves that line out the same way."""
    if gate.exists():
        shutil.rmtree(gate)
    n = 0
    for p in sorted((out / "data/watson/sft").glob("*.jsonl")):
        rows = []
        for r in wglib.read_jsonl(p):
            first, _, rest = r["prompt"][0]["content"].partition("\n")
            if first != wglib.TAG_WATSON:
                raise SystemExit(f"{p.name}: a row without Watson's tag")
            rows.append({**r, "prompt": [{"role": "user", "content": rest}]})
        write(gate / p.name, rows)
        n += len(rows)
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=P3 / "private" / "pod_stage")
    ap.add_argument("--gate", type=Path, help="also write the privacy gate's copy of Watson's rows here (not sent)")
    ap.add_argument("--watson", type=Path, default=P3 / "private" / "data" / "watson")
    ap.add_argument("--brady-gpt", type=Path, default=BRADY_GPT)
    ap.add_argument("--p2", type=Path, default=P3.parent / "pipeline2" / "private" / "pod")
    a = ap.parse_args(argv)
    m = stage(a.out, a.watson, a.brady_gpt, a.p2)
    for k, v in m["counts"].items():
        print(f"  {k}: {v}")
    print(f"  {len(m['files'])} files, {m['megabytes']} MB: {m['megabytes_by_part']}")
    if a.gate:
        print(f"  privacy gate copy: {gate_copy(a.out, a.gate)} Watson rows without the tag line")
    return 0


if __name__ == "__main__":
    sys.exit(main())
