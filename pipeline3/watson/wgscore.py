"""Score the head-to-head (plan 4C items 1 and 2): every model's loss on every real test answer.
Runs on the GPU pod (pod/run.sh).

    cd ~/p3w && env/.venv/bin/python -m watson.wgscore --root ~/p3w --run watson [--models base,brady_b,watson]
    ... --run smoke --smoke                     # 32 rows per set, three models, the Pipeline 2 check

Two sets: Brady's spoken test answers (Brady-GPT's data/sft/test.jsonl, source class_turn) and
Watson's test turns (Watson-GPT's sft/test.jsonl). For every row and every model:

    loss = -(1/n) sum_t log p(a_t | prompt, a_<t)     over the n tokens of the real answer and its
                                                       end-of-text token

with the row's own prompt as written, rendered by the chat template both models were trained with
(generate.prompt_ids), the answer tokenized as tok(answer + eos): Pipeline 2's scoring exactly
(build_jobs.py `answers`, vllm_sample.py's scoring mode). `loss_no_eos` leaves the last token out
(the pretrained model was never taught to end an answer). The token ids of each row are built once,
from the tokenizer alone, and every model scores that same list; `seq_sha1` records them, so two
models' losses on a row are for the identical token sequence. The difference of two models' losses
on a row is then the likelihood-ratio score of plan 4C item 2.

Secondary, for item 2 only: in the cross cells (Brady-GPT on Watson's rows, Watson-GPT on Brady's)
the fine-tuned model also scores the row with its own tag in place of the row's (variant
tag_brady / tag_watson). The answer tokens are the same; only the first prompt line differs.
With --voice, the models trained with the classmate tag as well (variant B: Brady-GPT as trained,
Watson-GPT B and their SFT models) also score every row under "Answer as: a classmate" (variant
tag_classmate): own tag minus classmate tag is Brady-GPT's voice score. Watson-GPT B comes from
runs/<--run-b>, default watsonB.

The scorer is plain Transformers, one sequence at a time (no padding): the computation of
eval_context.hf_means, the reference Pipeline 2 checked vLLM against. Two checks run first:
  1. the per-token log-probs here average to exactly what eval_context.hf_means gives (4 rows);
  2. each Brady-GPT model and the pretrained model rescore 24 of Brady's rows (a spread of prompt
     lengths) that Pipeline 2 scored with vLLM on 3 Dec: the token counts must be equal and the
     losses within Pipeline 2's own vLLM-vs-Transformers limits (mean |difference| <= 0.01, mean
     signed difference within 0.005). If not, it stops before scoring the rest.

Writes out/<run>/scores/<model>.jsonl (saved every 64 rows: a rerun continues), then
out/<run>/scores.parquet, one row per (set, row, model, variant), and scores_meta.json. Numbers only:
each row also carries `answer_ids` (the answer's token ids, eos last) and `token_logprobs` (log p of
each of them), so length controls, loss on the first N tokens and per-token comparisons need no
second GPU job. A model is done when every item that applies to it is scored: adding models or
variants later scores only what is missing.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

from . import wglib

PREFLIGHT_ROWS = 24
CHECK_LIMIT, CHECK_BIAS = 0.01, 0.005  # brady-gpt eval_context.CROSSCHECK_LIMIT / CROSSCHECK_BIAS
SAVE_EVERY = 64


def load_sets(root: Path, limit: int = 0) -> dict:
    """{set: [(row number, row)]}. Brady's rows carry their row number in Brady-GPT's test file
    (upload adds it), so they join with Pipeline 2's scores; Watson's are numbered in their file."""
    brady = wglib.read_jsonl(Path(root) / "data" / "brady" / "test_spoken.jsonl")
    watson = wglib.read_jsonl(Path(root) / "data" / "watson" / "sft" / "test.jsonl")
    sets = {"brady": [(r["row"], r) for r in brady], "watson": list(enumerate(watson))}
    for name, rows in sets.items():
        bad = [i for i, r in rows if r.get("source") != "class_turn"]
        if bad:
            raise SystemExit(f"{name}: {len(bad)} rows are not spoken turns (source != class_turn)")
    return {k: v[:limit] for k, v in sets.items()} if limit else sets


def answer_ids(tok, text):
    a = tok(text + tok.eos_token, add_special_tokens=False).input_ids
    if a[-1] != tok.eos_token_id or len(a) < 2:
        raise ValueError("an empty answer, or one that does not end with the end-of-text token")
    return a


def build_items(tok, prompt_ids, sets, voice=False) -> list[dict]:
    """Every (row, prompt variant) to score, as token ids. Built once, from the tokenizer alone.
    `voice` adds every row under the classmate tag (variant tag_classmate), for the models that
    were trained with that tag."""
    items = []
    for set_name, rows in sets.items():
        for row, r in rows:
            content = r["prompt"][0]["content"]
            if content.partition("\n")[0] != wglib.TAGS[set_name]:
                raise SystemExit(f"{set_name} row {row}: its prompt does not start with {wglib.TAGS[set_name]!r}")
            ans = answer_ids(tok, r["completion"][0]["content"])
            head = {"set": set_name, "row": int(row), "id": wglib.prompt_key(r["prompt"]), "class_id": r["class_id"]}
            variants = {"as_written": r["prompt"]}
            for persona, tag in wglib.TAGS.items():
                if persona != set_name:
                    variants[f"tag_{persona}"] = [{"role": "user", "content": wglib.retag(content, tag)}]
            if voice:
                variants["tag_classmate"] = [{"role": "user", "content": wglib.retag(content, wglib.TAG_CLASSMATE)}]
            for v, messages in variants.items():
                p = prompt_ids(tok, messages)
                items.append({**head, "variant": v, "prompt": p, "answer": ans,
                              "seq_sha1": wglib.ids_sha1(p, ans), "answer_sha1": wglib.ids_sha1(ans)})
    return items


def applies(item, key) -> bool:
    persona = wglib.PERSONA[key]
    if item["variant"] == "tag_classmate":
        return key in wglib.KNOWS_CLASSMATE
    return item["variant"] == "as_written" or (persona is not None and item["variant"] == f"tag_{persona}")


def token_logprobs(model, prompt, answer) -> list[float]:
    """log p of each answer token after the prompt: eval_context.hf_means, per token."""
    import torch

    seq = torch.tensor([prompt + answer], device=model.device)
    with torch.no_grad():
        logits = model(input_ids=seq, logits_to_keep=len(answer) + 1, use_cache=False).logits[0, :-1]
    target = seq[0, -len(answer):]
    return logits.float().log_softmax(-1).gather(-1, target[:, None])[:, 0].tolist()


def record(item, key, lp):
    n = len(lp)
    return {"set": item["set"], "row": item["row"], "id": item["id"], "class_id": item["class_id"],
            "model": key, "variant": item["variant"], "n_prompt": len(item["prompt"]), "n_tokens": n,
            "loss": -sum(lp) / n, "loss_no_eos": -sum(lp[:-1]) / (n - 1), "sum_logp_no_eos": sum(lp[:-1]),
            "logp_eos": lp[-1], "seq_sha1": item["seq_sha1"], "answer_sha1": item["answer_sha1"],
            "answer_ids": list(item["answer"]), "token_logprobs": [round(x, 6) for x in lp]}


def preflight_rows(items, reference, n=PREFLIGHT_ROWS):
    """Brady's as-written rows that Pipeline 2 scored, spread evenly over prompt length."""
    have = [it for it in items if it["set"] == "brady" and it["variant"] == "as_written" and str(it["row"]) in reference]
    have.sort(key=lambda it: len(it["prompt"]))
    if len(have) <= n:
        return have
    return [have[round(k * (len(have) - 1) / (n - 1))] for k in range(n)]


def compare_reference(recs, reference):
    """Token counts and losses against Pipeline 2's for the same rows."""
    counts_differ = sum(1 for r in recs if [r["n_prompt"], r["n_tokens"]] != reference[str(r["row"])][1:])
    d = [r["loss"] - reference[str(r["row"])][0] for r in recs]
    res = {"rows": len(d), "token_counts_differ": counts_differ, "mean_abs_diff": st.mean(abs(x) for x in d),
           "mean_diff": st.mean(d), "max_abs_diff": max(abs(x) for x in d)}
    res["passed"] = counts_differ == 0 and res["mean_abs_diff"] <= CHECK_LIMIT and abs(res["mean_diff"]) <= CHECK_BIAS
    return res


def load_model(common, root, run, key, run_b=wglib.RUN_B):
    stack = wglib.model_stack(key, root, run, run_b)
    missing = [str(p) for p in stack if not (p / "adapter_config.json").exists()]
    if missing:
        raise SystemExit(f"{key}: no adapter at {', '.join(missing)} (train Watson-GPT, or upload Brady-GPT's adapters)")
    return common.load_model(*stack, merge_last=True, attn="sdpa").eval()


def pin_inputs(out: Path, root: Path, a) -> dict:
    """The input files' hashes, pinned the first time this run's scores are written: results from
    two different test files are never mixed. Delete out/<run>/ to start again."""
    files = {"brady": root / "data/brady/test_spoken.jsonl", "watson": root / "data/watson/sft/test.jsonl"}
    now = {k: wglib.sha256(p) for k, p in files.items()}
    now["limit"] = a.limit
    pin = out / "inputs.json"
    if pin.exists() and json.loads(pin.read_text()) != now:
        raise SystemExit(f"the test files (or --limit) changed since {out} was first scored: not mixing two inputs. "
                         f"Remove {out} to score again.")
    wglib.save_json(pin, now, indent=1)
    return now


SMOKE_LIMIT, SMOKE_MODELS = 32, "brady_b,base,watson"


def run(a, on_checkpoint=None) -> dict:
    if a.smoke:
        a.limit = a.limit or SMOKE_LIMIT
        a.models = a.models or SMOKE_MODELS
    a.models = a.models or ",".join(wglib.SCORE_MODELS)
    a.base = wglib.resolve_base(a.base)
    root, out = Path(a.root), Path(a.root) / "out" / a.run
    t_start = time.time()
    deadline = t_start + 60 * a.minutes if a.minutes else None
    commit = on_checkpoint or (lambda: None)
    common = wglib.import_brady_gpt(Path(a.code) if a.code else root / "code" / "brady-gpt", a.base)
    from generate import prompt_ids  # Brady-GPT's: the exact ids both training and Pipeline 2 used

    inputs = pin_inputs(out, root, a)
    tok = common.load_tokenizer()
    if not a.any_tokenizer and (len(tok) != wglib.VOCAB or tok.eos_token_id != 100257):
        raise SystemExit(f"tokenizer has {len(tok)} tokens, eos {tok.eos_token_id}: not OLMo 3 7B's (--any-tokenizer skips this)")
    sets = load_sets(root, a.limit)
    items = build_items(tok, prompt_ids, sets, voice=a.voice)
    ref_path = root / "reference" / "p2_window.json"
    reference = json.loads(ref_path.read_text())["models"] if ref_path.exists() else {}
    meta_path = out / "scores_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"models": {}}
    meta.update({"inputs": inputs, "rows": {k: len(v) for k, v in sets.items()}, "items": len(items),
                 "base": str(a.base), "run": a.run})
    stopped = None
    for key in [m.strip() for m in a.models.split(",") if m.strip()]:
        done_file = out / "scores" / f"{key}.jsonl"
        done_file.parent.mkdir(parents=True, exist_ok=True)
        partial = done_file.with_name(done_file.name + ".partial")
        todo = [it for it in items if applies(it, key)]
        recs = [r for p in (done_file, partial) if p.exists() for r in wglib.read_jsonl(p)]
        have = {(r["set"], r["row"], r["variant"]) for r in recs}
        if all((it["set"], it["row"], it["variant"]) in have for it in todo):
            if partial.exists():  # finished just before an interruption: make it whole
                wglib.write_jsonl(done_file, recs)
                partial.unlink()
            print(f"== {key}: scored earlier, skipped", flush=True)
            continue
        if deadline and time.time() > deadline:
            stopped = f"time limit reached before {key}; rerun to continue"
            break
        ref = reference.get(wglib.P2_NAME.get(key, ""), {})
        first = preflight_rows(todo, ref) if ref else []
        first_keys = {(it["set"], it["row"], it["variant"]) for it in first}
        rest = sorted((it for it in todo if (it["set"], it["row"], it["variant"]) not in first_keys),
                      key=lambda it: -len(it["prompt"]))  # longest first: running out of memory shows at once
        order = [it for it in first + rest if (it["set"], it["row"], it["variant"]) not in have]
        check_after = sum(1 for it in first if (it["set"], it["row"], it["variant"]) not in have)
        t0 = time.time()
        model = load_model(common, root, a.run, key, a.run_b)
        load_s = time.time() - t0
        info = meta["models"].setdefault(key, {})
        info["load_seconds"] = round(load_s, 1)
        if "hf_means_check" not in meta:  # the scorer is Brady-GPT's reference scorer, per token
            import eval_context

            sample = todo[:4]
            ours = [st.mean(token_logprobs(model, it["prompt"], it["answer"])) for it in sample]
            theirs = eval_context.hf_means(model, [{"prompt": it["prompt"], "answer": it["answer"]} for it in sample])
            gap = max(abs(x - y) for x, y in zip(ours, theirs))
            meta["hf_means_check"] = {"rows": len(sample), "max_abs_diff": gap, "passed": gap < 1e-5}
            if gap >= 1e-5:
                raise SystemExit(f"the scorer disagrees with eval_context.hf_means by {gap:.2e}: a bookkeeping bug")
        print(f"== {key}: {len(order)} of {len(todo)} items to score ({len(first)} checked against Pipeline 2 first)", flush=True)

        def check_reference():
            chk = compare_reference([r for r in recs if (r["set"], r["row"], r["variant"]) in first_keys], ref)
            info["pipeline2_check"] = chk
            print(f"   against Pipeline 2 on {chk['rows']} rows: mean |diff| {chk['mean_abs_diff']:.4f}, "
                  f"signed {chk['mean_diff']:+.4f}, token counts differ on {chk['token_counts_differ']}", flush=True)
            if not chk["passed"]:
                wglib.save_json(meta_path, meta, indent=1)
                raise SystemExit(f"{key} does not reproduce Pipeline 2's scores (limits {CHECK_LIMIT}, "
                                 f"{CHECK_BIAS}, equal token counts): stopping before the rest")

        if first and check_after == 0:  # a rerun: the check rows were scored before
            check_reference()
        t0, scored = time.time(), 0
        with open(partial, "a") as f:
            for it in order:
                rec = record(it, key, token_logprobs(model, it["prompt"], it["answer"]))
                recs.append(rec)
                f.write(json.dumps(rec) + "\n")
                scored += 1
                if first and scored == check_after:
                    f.flush()
                    check_reference()
                if scored % SAVE_EVERY == 0:
                    f.flush()
                    commit()
                    if deadline and time.time() > deadline:
                        stopped = f"time limit reached while scoring {key}; rerun to continue"
                        break
        seconds = time.time() - t0
        info.update({"items": len(todo), "scored_now": scored, "seconds": round(seconds, 1),
                     "items_per_second": round(scored / max(seconds, 1e-9), 2)})
        del model
        _free()
        if stopped:
            wglib.save_json(meta_path, meta, indent=1)
            commit()
            break
        wglib.write_jsonl(done_file, recs)
        partial.unlink(missing_ok=True)
        wglib.save_json(meta_path, meta, indent=1)
        commit()
        print(f"== {key}: {len(todo)} items in {seconds:.0f} s (+{load_s:.0f} s loading)", flush=True)
    meta["status"] = stopped or "finished"
    parts = sorted((out / "scores").glob("*.jsonl"))
    if parts:
        import pandas as pd

        df = pd.DataFrame([r for p in parts for r in wglib.read_jsonl(p)])
        df.to_parquet(out / "scores.parquet", index=False)
        meta["parquet_rows"] = len(df)
        meta["models_in_parquet"] = sorted(df["model"].unique().tolist())
    meta["seconds_this_call"] = round(time.time() - t_start, 1)
    wglib.save_json(meta_path, meta, indent=1)
    commit()
    print(f"== scores: {meta['status']}", flush=True)
    return meta


def _free():
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, help="the working folder (~/p3w on the pod)")
    ap.add_argument("--run", default="watson")
    ap.add_argument("--base", help="base model folder (default: the pinned snapshot in the Hugging Face cache)")
    ap.add_argument("--code", help="default ROOT/code/brady-gpt")
    ap.add_argument("--models", help=f"comma-separated (default {','.join(wglib.SCORE_MODELS)})")
    ap.add_argument("--limit", type=int, default=0, help="rows per set (smoke runs)")
    ap.add_argument("--smoke", action="store_true", help=f"{SMOKE_LIMIT} rows per set; models {SMOKE_MODELS}")
    ap.add_argument("--run-b", default=wglib.RUN_B, help="the run that trained Watson-GPT variant B (models watson_b*)")
    ap.add_argument("--voice", action="store_true",
                    help="also score every row under the classmate tag with the models trained with it "
                         f"({', '.join(wglib.KNOWS_CLASSMATE)}): the voice score")
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--any-tokenizer", action="store_true", help="tests: skip the OLMo 3 tokenizer check")
    return ap


def main(argv=None):
    meta = run(parser().parse_args(argv))
    return 0 if meta["status"] == "finished" else 3


if __name__ == "__main__":
    sys.exit(main())
