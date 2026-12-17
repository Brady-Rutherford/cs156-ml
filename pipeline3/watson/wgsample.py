"""Generate the head-to-head's answers (plan 4C items 2 and 3). Runs on the GPU pod (pod/run.sh).

    cd ~/p3w && env/.venv/bin/python -m watson.wgsample --root ~/p3w --run watson [--models brady_b,watson]
    ... --run smoke --smoke                                          # 32 rows per set

Each fine-tuned model writes one answer to every row of both test sets, always under its own tag:
  own set      its own person's test prompts as written (the detector AUC of item 3)
  swapped set  the other person's test prompts with the first line, the tag, replaced by its own
               ("Answer as: Brady" <-> "Answer as: Professor Watson"): the same-prompt set of item 2,
               where both models answer exactly the same context.
Sampling is Pipeline 2's final configuration: temperature 1.0, top-p 0.95, no top-k (vLLM has none),
up to 256 new tokens, no "like" bias. An answer ends at end-of-text or where it would start another
speaker's line (the stop strings of Pipeline 2's test generations, wglib.STOPS); the text is cut
there, as vLLM returns it.

Plain Transformers `generate`, batched with left padding, longest prompts first. Batches are fixed by
that order and each is seeded with seed + its number, so a rerun continues where it stopped and
gives the same answers on the same GPU and batch size. Writes out/<run>/generations/<model>.jsonl:
    {"set", "row", "id", "class_id", "model", "prompt_tag": own|swapped, "answer", "finished",
     "stopped", "n_new_tokens", "seed"}
The answers are class-derived text: they stay on the volume and in private/. Prints counts only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import wglib
from .wgscore import load_model, load_sets


def requests_for(key, sets, tok, prompt_ids) -> list[dict]:
    persona = wglib.PERSONA[key]
    if persona is None:
        raise SystemExit(f"{key} imitates nobody: generations are for the fine-tuned models")
    tag = wglib.TAGS[persona]
    reqs = []
    for set_name, rows in sets.items():
        for row, r in rows:
            content = r["prompt"][0]["content"]
            messages = [{"role": "user", "content": wglib.retag(content, tag)}]
            if set_name == persona and messages[0]["content"] != content:
                raise SystemExit(f"{set_name} row {row}: an own-set prompt changed when retagged")
            reqs.append({"set": set_name, "row": int(row), "id": wglib.prompt_key(r["prompt"]),
                         "class_id": r["class_id"], "prompt_tag": "own" if set_name == persona else "swapped",
                         "prompt": prompt_ids(tok, messages)})
    return reqs


def decode(tok, new_ids, eos_id):
    """(answer, ended with eos, stopped at a stop string, new tokens) for one generated row."""
    ended = eos_id in new_ids
    ids = new_ids[:new_ids.index(eos_id)] if ended else new_ids
    text, stopped = wglib.cut_at_stops(tok.decode(ids, skip_special_tokens=True))
    return text.strip(), ended, stopped, len(ids)


def sample_batches(model, tok, reqs, batch, seed, sampling, done, write, deadline=None):
    """Sample every request not in `done` (a set of batch numbers); `write(batch_no, records)` saves
    each finished batch. Returns 'stopped' if the deadline came first."""
    import torch

    tok.padding_side = "left"
    order = sorted(range(len(reqs)), key=lambda i: (-len(reqs[i]["prompt"]), i))
    for b, start in enumerate(range(0, len(order), batch)):
        if b in done:
            continue
        if deadline and time.time() > deadline:
            return "stopped"
        idx = order[start:start + batch]
        enc = tok.pad({"input_ids": [reqs[i]["prompt"] for i in idx]}, return_tensors="pt").to(model.device)
        torch.manual_seed(seed + b)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                                 **sampling)
        new = out[:, enc["input_ids"].shape[1]:].tolist()
        recs = []
        for i, ids in zip(idx, new, strict=True):
            text, ended, stopped, n = decode(tok, ids, tok.eos_token_id)
            r = reqs[i]
            recs.append({k: r[k] for k in ("set", "row", "id", "class_id", "prompt_tag")}
                        | {"answer": text, "finished": ended or stopped, "stopped": stopped, "n_new_tokens": n,
                           "seed": seed + b, "batch": b})
        write(b, recs)
    return "finished"


SMOKE_LIMIT = 32


def run(a, on_checkpoint=None) -> dict:
    if a.smoke:
        a.limit = a.limit or SMOKE_LIMIT
    a.base = wglib.resolve_base(a.base)
    root, out = Path(a.root), Path(a.root) / "out" / a.run / "generations"
    deadline = time.time() + 60 * a.minutes if a.minutes else None
    commit = on_checkpoint or (lambda: None)
    common = wglib.import_brady_gpt(Path(a.code) if a.code else root / "code" / "brady-gpt", a.base)
    from generate import prompt_ids

    tok = common.load_tokenizer()
    sets = load_sets(root, a.limit)
    sampling = dict(wglib.TEST_SAMPLING)
    if a.max_new_tokens:
        sampling["max_new_tokens"] = a.max_new_tokens
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    status = "finished"
    for key in [m.strip() for m in a.models.split(",") if m.strip()]:
        final = out / f"{key}.jsonl"
        if final.exists():
            print(f"== {key}: generated earlier, skipped", flush=True)
            continue
        reqs = requests_for(key, sets, tok, prompt_ids)
        out.mkdir(parents=True, exist_ok=True)
        partial = final.with_name(final.name + ".partial")
        recs = wglib.read_jsonl(partial) if partial.exists() else []
        done = {r["batch"] for r in recs}
        settings = {"batch": a.batch, "seed": a.seed, "sampling": sampling, "requests": len(reqs)}
        if recs and summary.get(key, {}).get("settings") not in (None, settings):
            raise SystemExit(f"{key}: settings changed since the partial run; remove {partial} to start over")
        summary[key] = {"settings": settings}
        wglib.save_json(summary_path, summary, indent=1)
        t0 = time.time()
        model = load_model(common, root, a.run, key, a.run_b)
        load_s = time.time() - t0
        print(f"== {key}: {len(reqs)} answers ({len(done)} batches done earlier)", flush=True)
        t0 = time.time()
        with open(partial, "a") as f:
            def write(b, batch_recs):
                recs.extend(batch_recs)
                for r in batch_recs:
                    f.write(json.dumps({**r, "model": key}, ensure_ascii=False) + "\n")
                f.flush()
                commit()

            state = sample_batches(model, tok, reqs, a.batch, a.seed, sampling, done, write, deadline)
        seconds = time.time() - t0
        del model
        from .wgscore import _free

        _free()
        n_new = len(recs) - sum(1 for r in recs if r["batch"] in done)
        summary[key].update({"load_seconds": round(load_s, 1), "seconds": round(seconds, 1),
                             "seconds_per_answer": round(seconds / max(1, n_new), 3)})
        if state != "finished":
            status = f"time limit reached while generating {key}; rerun to continue"
            wglib.save_json(summary_path, summary, indent=1)
            break
        recs = sorted(({**r, "model": key} for r in recs), key=lambda r: (r["set"], r["row"]))
        wglib.write_jsonl(final, recs)
        partial.unlink(missing_ok=True)
        summary[key].update({"answers": len(recs), "finished_share": sum(r["finished"] for r in recs) / len(recs),
                             "stopped_share": sum(r["stopped"] for r in recs) / len(recs),
                             "empty": sum(not r["answer"] for r in recs)})
        wglib.save_json(summary_path, summary, indent=1)
        commit()
        print(f"== {key}: {len(recs)} answers in {seconds:.0f} s (+{load_s:.0f} s loading)", flush=True)
    summary["status"] = status
    wglib.save_json(summary_path, summary, indent=1)
    commit()
    return summary


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, help="the working folder (~/p3w on the pod)")
    ap.add_argument("--run", default="watson")
    ap.add_argument("--base", help="base model folder (default: the pinned snapshot in the Hugging Face cache)")
    ap.add_argument("--code", help="default ROOT/code/brady-gpt")
    ap.add_argument("--models", default=",".join(wglib.GENERATE_MODELS))
    ap.add_argument("--limit", type=int, default=0, help="rows per set (smoke runs)")
    ap.add_argument("--smoke", action="store_true", help=f"{SMOKE_LIMIT} rows per set")
    ap.add_argument("--run-b", default=wglib.RUN_B, help="the run that trained Watson-GPT variant B (model watson_b)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=0, help="tests only (default 256)")
    ap.add_argument("--minutes", type=float, default=0)
    return ap


def main(argv=None):
    summary = run(parser().parse_args(argv))
    return 0 if summary["status"] == "finished" else 3


if __name__ == "__main__":
    sys.exit(main())
