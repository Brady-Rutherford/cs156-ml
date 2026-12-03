"""Does the model expect too many "like"s, given my real words?

    pod:  cd ~/brady-gpt && uv run python ~/p2/like_check.py ~/models/dpobest-B --out ~/p2/out/like_check_dpobest-B.json
    Mac:  cd ~/ai_lab/experiments/brady-gpt && uv run --extra mac python ~/cs156-ml/pipeline2/pod/like_check.py \
              <the 8-bit MLX folder> --limit 200 --out <file>

Brady-GPT says "like" about 1.5x as often as I do when it writes freely. Two causes are possible,
and they call for different fixes:

    training      the model gives "like" too much probability even while reading my own words
    generation    it is calibrated on my words, and the overuse builds up only when it reads its
                  own output (one "like" makes the next more likely)

This measures the first. Teacher forcing: the model reads my real answer (the `window` prompt, as
trained) and at every answer position we take the probability it gives the "like" tokens.

    expected = sum over positions of p(a "like" token)        actual = "like" tokens in my answer

expected / actual near 1 means calibrated on my words (so: a decoding fix); well above 1 means
training inflated it. The same for "think" at positions right after an "I" token.

Two backends, as in eval_compare.py: torch (the pod; LoRA adapters and merged models) and MLX (the
8-bit copy on the Mac, one answer at a time). Output: totals, rates, and per-answer numbers with
the row index (no text), for a class bootstrap on the Mac.
"""

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

import p2lib

WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")  # eval_context.WORD


def is_mlx(path):
    config = Path(path) / "config.json"
    return config.exists() and "quantization" in json.loads(config.read_text())


def token_sets(tok):
    """The like / think / I token ids of this tokenizer; checked against p2lib's for OLMo 3 7B."""
    sets = {"like": p2lib.word_ids(tok, "like"), "think": p2lib.word_ids(tok, "think"), "I": p2lib.capital_ids(tok, "I")}
    want = {"like": p2lib.LIKE_IDS, "think": p2lib.THINK_IDS, "I": p2lib.I_IDS}
    if len(tok) == p2lib.VOCAB and sets != want:
        sys.exit(f"token ids differ from p2lib's: {sets} vs {want}")
    if not all(sets.values()):
        sys.exit(f"this tokenizer lacks a token for one of the words: { {k: len(v) for k, v in sets.items()} }")
    return sets


def sequences(tok, rows, max_length):
    """[(row index, token ids, where the answer starts)], built exactly as voice_score.mean_logprobs does."""
    out = []
    for i, r in rows:
        p = tok(tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True),
                add_special_tokens=False).input_ids
        a = tok(r["completion"][0]["content"] + tok.eos_token, add_special_tokens=False).input_ids
        out.append((i, (p + a)[:max_length], min(len(p), max_length - 1)))
    return out


def reduce(probs_like, probs_think, p_target, target, prev, sets):
    """One answer's numbers from per-position arrays (position t predicts answer token t)."""
    target, prev = np.asarray(target), np.asarray(prev)
    after_i = np.isin(prev, sets["I"])
    return {"expected_like": float(np.sum(probs_like)), "actual_like": int(np.isin(target, sets["like"]).sum()),
            "expected_think_after_I": float(np.sum(probs_think[after_i])),
            "actual_think_after_I": int((np.isin(target, sets["think"]) & after_i).sum()),
            "after_I": int(after_i.sum()), "tokens": int(len(target)),
            "loss": float(-np.mean(np.log(np.clip(p_target, 1e-30, None))))}


def run_torch(path, tok, seqs, sets, batch, common):
    import torch

    model = common.load_model(name=str(path)) if common.is_merged(path) else common.load_model(path)
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    like, think = torch.tensor(sets["like"], device=model.device), torch.tensor(sets["think"], device=model.device)
    out = []
    for b in range(0, len(seqs), batch):
        part = seqs[b:b + batch]
        width = max(len(s) for _, s, _ in part)
        ids = torch.full((len(part), width), pad)
        mask = torch.zeros_like(ids)
        for j, (_, s, _) in enumerate(part):
            ids[j, :len(s)] = torch.tensor(s)
            mask[j, :len(s)] = 1
        ids, mask = ids.to(model.device), mask.to(model.device)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask).logits
        for j, (_, s, start) in enumerate(part):
            probs = logits[j, start - 1:len(s) - 1].float().softmax(-1)
            target = ids[j, start:len(s)]
            out.append(reduce(probs[:, like].sum(-1).cpu().numpy(), probs[:, think].sum(-1).cpu().numpy(),
                              probs.gather(-1, target[:, None])[:, 0].cpu().numpy(), target.cpu().numpy(),
                              ids[j, start - 1:len(s) - 1].cpu().numpy(), sets))
        print(f"  {min(b + batch, len(seqs))}/{len(seqs)}", end="\r", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def run_mlx(model, seqs, sets):
    import mlx.core as mx

    out = []
    for n, (_, s, start) in enumerate(seqs, 1):
        logits = model(mx.array(s)[None])[0, start - 1:len(s) - 1].astype(mx.float32)
        probs = np.array(mx.softmax(logits, axis=-1))
        target = np.array(s[start:])
        out.append(reduce(probs[:, sets["like"]].sum(-1), probs[:, sets["think"]].sum(-1),
                          probs[np.arange(len(target)), target], target, np.array(s[start - 1:len(s) - 1]), sets))
        if n % 20 == 0:
            print(f"  {n}/{len(seqs)}", end="\r", flush=True)
    return out


def summary(per):
    tot = {k: float(sum(p[k] for p in per)) for k in
           ("expected_like", "actual_like", "expected_think_after_I", "actual_think_after_I", "after_I", "tokens", "words", "text_like")}
    rate = lambda x, per_what: 1000 * x / max(1.0, per_what)  # noqa: E731
    return {"totals": tot,
            "like_per_1000_tokens": {"expected": rate(tot["expected_like"], tot["tokens"]), "actual": rate(tot["actual_like"], tot["tokens"])},
            "like_per_1000_words": {"expected": rate(tot["expected_like"], tot["words"]), "actual": rate(tot["actual_like"], tot["words"]),
                                    "actual_by_the_habit_regex": rate(tot["text_like"], tot["words"])},
            "like_expected_over_actual": tot["expected_like"] / max(1.0, tot["actual_like"]),
            "think_after_I_expected_over_actual": tot["expected_think_after_I"] / max(1.0, tot["actual_think_after_I"]),
            "think_given_I": {"expected": tot["expected_think_after_I"] / max(1.0, tot["after_I"]),
                              "actual": tot["actual_think_after_I"] / max(1.0, tot["after_I"])},
            "mean_loss": float(np.mean([p["loss"] for p in per]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model", type=Path, help="a merged model, a LoRA adapter, or a quantized MLX folder")
    ap.add_argument("--data", type=Path)
    ap.add_argument("--split", default="val")
    ap.add_argument("--source", default="class_turn", help="class_turn | pcw | poll | all")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    p2lib.brady_gpt()
    import common

    mlx = is_mlx(args.model)
    if mlx:
        from mlx_lm import load

        model, wrapper = load(str(args.model))
        tok = wrapper._tokenizer
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(args.model))
    if not tok.chat_template:
        tok.chat_template = common.CHAT_TEMPLATE
    sets = token_sets(tok)
    all_rows = common.read_jsonl((args.data or common.DATA) / f"sft/{args.split}.jsonl")
    rows = [(i, r) for i, r in enumerate(all_rows) if args.source in ("all", r["source"])][:args.limit]
    seqs = sequences(tok, rows, common.MAX_LENGTH)
    t0 = time.time()
    per = run_mlx(model, seqs, sets) if mlx else run_torch(args.model, tok, seqs, sets, args.batch, common)
    for p, (i, r) in zip(per, rows, strict=True):
        text = r["completion"][0]["content"]
        p |= {"row": i, "words": len(WORD.findall(text.lower())), "text_like": len(re.findall(r"\blike\b", text, re.I))}
    if not all(math.isfinite(p["expected_like"]) and math.isfinite(p["loss"]) for p in per):
        sys.exit("a non-finite number came back: nothing saved")
    res = {"model": args.model.name, "backend": "mlx" if mlx else "torch", "split": args.split, "source": args.source,
           "answers": len(per), "token_ids": sets, "seconds": round(time.time() - t0, 1), **summary(per),
           "per_answer": {k: [p[k] for p in per] for k in per[0]}}
    s = res["like_per_1000_tokens"]
    print(f"{args.model.name}: {len(per)} answers, mean loss {res['mean_loss']:.4f}. 'like' per 1,000 answer tokens: "
          f"expected {s['expected']:.1f}, actual {s['actual']:.1f} (expected / actual {res['like_expected_over_actual']:.2f}). "
          f"'think' after 'I': expected {res['think_given_I']['expected']:.3f}, actual {res['think_given_I']['actual']:.3f}.")
    if args.out:
        p2lib.save_json(args.out, res)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
