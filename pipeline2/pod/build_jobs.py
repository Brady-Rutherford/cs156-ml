"""On the MAC: build the job files the pod runs (Pipeline 2, 3 Dec 2026).

    cd ~/ai_lab/experiments/brady-gpt
    uv run python ~/cs156-ml/pipeline2/pod/build_jobs.py val
    uv run python ~/cs156-ml/pipeline2/pod/build_jobs.py test --final <final_config.json>

Every prompt is rendered to token ids here, with the training tokenizer, so the pod only runs
vllm_sample.py on these files. Written to pipeline2/private/pod/jobs/ (gitignored): `<name>.json.gz`
(the job, compact: see p2lib.py), `<name>.meta.json` (what each item is; no text; stays on the
Mac) and `<stage>.manifest.json` (the jobs in order, with checksums).

Prompt variants of a spoken answer (source == "class_turn"):
    window        exactly as trained
    full          the whole class before the ask, inserted before it (eval_context.build_prompts)
    *_nopcw       the `My pre-class work: ...` line removed; only rows that have one
    *_retr2       my 2 most relevant past answers added (retrieve.Retriever.augment)
    fewshot8      my 8 most relevant train rows as earlier chat turns, least relevant first

val   model dpobest-B, the validation spoken answers. One scoring job (window, full, and the
      _nopcw and _retr2 forms of both) and one generation job: `full` and `full_retr2` over
      temperature x "like" bias, plus a bias of -100 on the first 40 asks to prove the bias arrives.
test  refuses without --final, and once any test output exists: the test set is opened once.
      Per model, a scoring job and a generation job:
        all four models   score `window` on every test row, with and without the final eos token
                          (the base model was never trained to end an answer); generate `window`
                          on the spoken asks at the final temperature, no bias
        base              also `fewshot8`, scored (with and without eos) and generated
        dpobest-B         also score `full` and the final prompt on the spoken asks; generate with
                          the final configuration, and with the same prompt and temperature at bias 0
        voice score       my spoken answers and an equal seeded draw of classmates' test answers:
                          the B models score each under both speaker tags; A and the base score
                          classmates' answers as stored (variants voice_*)

Retrieval and few-shot draw from the train split only and skip the ask's own class (retrieve.py).
Prints counts only, never text.
"""

import argparse
import datetime
import json
import random
import statistics as st
import sys
from pathlib import Path

import p2lib


class Pool:
    """Token-id lists, each stored once."""

    def __init__(self):
        self.items, self.where = [], {}

    def add(self, ids):
        key = tuple(ids)
        if key not in self.where:
            self.where[key] = len(self.items)
            self.items.append(list(ids))
        return self.where[key]


class Build:
    def __init__(self, args, split, need_retrieval=True):
        self.bg = p2lib.brady_gpt()
        import common
        import eval_context as ec
        from generate import prompt_ids
        from transformers import AutoTokenizer

        self.common, self.ec, self._prompt_ids = common, ec, prompt_ids
        self.data = args.data or common.DATA
        tok_dir = args.tokenizer or self.bg / "checkpoints/7b/dpobest-B"
        self.tok = AutoTokenizer.from_pretrained(str(tok_dir))
        if not self.tok.chat_template:
            self.tok.chat_template = common.CHAT_TEMPLATE
        self.like_ids = p2lib.word_ids(self.tok, "like")
        if not args.any_tokenizer and (len(self.tok) != p2lib.VOCAB or self.like_ids != p2lib.LIKE_IDS):
            sys.exit(f"tokenizer at {tok_dir}: {len(self.tok)} tokens, like ids {self.like_ids}; expected "
                     f"{p2lib.VOCAB} and {p2lib.LIKE_IDS}. Not OLMo 3 7B's tokenizer? (--any-tokenizer skips this.)")
        if not self.like_ids:
            sys.exit("this tokenizer has no token for the word 'like'")
        self.split = split
        self.rows = common.read_jsonl(self.data / f"sft/{split}.jsonl")
        if args.limit and split == "test":
            self.rows = self.rows[:args.limit]
        self.spoken = [i for i, r in enumerate(self.rows) if r["source"] == "class_turn"]
        if args.limit and split == "val":
            self.spoken = self.spoken[:args.limit]
        self.history = {h["id"]: h["history"] for h in common.read_jsonl(self.data / f"context/{split}.jsonl")}
        missing = [i for i in self.spoken if common.prompt_key(self.rows[i]["prompt"]) not in self.history]
        if missing:
            sys.exit(f"{len(missing)} spoken answers have no class so far: rebuild data with prepare_data.py")
        self.embedder, self.retriever = args.embedder, None
        if need_retrieval:
            import retrieve

            retrieve.EMBEDDER = args.embedder
            try:
                self.retriever = retrieve.Retriever(self.data)
            except Exception as e:  # noqa: BLE001 - offline and not cached, most likely
                sys.exit(f"could not load the retrieval embedder {args.embedder} ({e.__class__.__name__}). "
                         f"Fetch it once: uv run python download_model.py {args.embedder}")

    # ---- prompts

    def ids(self, messages):
        return self._prompt_ids(self.tok, messages)

    def answers(self, i):
        """(with eos, without eos) token ids of row i's real answer."""
        a = self.tok(self.rows[i]["completion"][0]["content"] + self.tok.eos_token, add_special_tokens=False).input_ids
        assert a[-1] == self.tok.eos_token_id and len(a) >= 2, f"row {i}: empty answer or no eos"
        return a, a[:-1]

    def spoken_variants(self, i, want):
        """{variant: chat messages} for one spoken row (a variant that doesn't apply is absent), and
        what the row has."""
        row = self.rows[i]
        content = row["prompt"][0]["content"]
        h = self.history[self.common.prompt_key(row["prompt"])]
        whole = self.ec.last_tokens(self.tok, h, p2lib.MAX_CLASS_TOKENS)
        full = lambda c: self.ec.insert_history(c, whole)  # noqa: E731
        texts = {"window": content, "full": full(content)}
        cut, has_pcw = p2lib.remove_pcw(content)
        flags = {"has_history": bool(h), "has_pcw": has_pcw}
        if has_pcw:
            texts["window_nopcw"], texts["full_nopcw"] = cut, full(cut)
        if any("retr2" in v for v in want):
            aug = self.retriever.augment(row)[0]["content"]
            texts["window_retr2"], texts["full_retr2"] = aug, full(aug)
            flags["retrieved"] = aug != content
        return {v: [{"role": "user", "content": texts[v]}] for v in want if v in texts}, flags

    def fewshot(self, i):
        """My most relevant train rows as earlier chat turns (least relevant first), then the ask."""
        row = self.rows[i]
        hits = self.retriever.search(row, k=p2lib.FEWSHOT)
        messages = []
        for h in reversed(hits):
            messages += [{"role": "user", "content": h["prompt"][0]["content"]},
                         {"role": "assistant", "content": h["completion"][0]["content"]}]
        return messages + [{"role": "user", "content": row["prompt"][0]["content"]}], len(hits)

    def retag(self, prompt, tag):
        """The same prompt under the other speaker tag (voice_score.with_tag)."""
        first, _, rest = prompt[0]["content"].partition("\n")
        assert first in (self.common.TAG_ME, self.common.TAG_CLASSMATE), "prompt has no speaker tag"
        return [{"role": "user", "content": f"{tag}\n{rest}"}]

    def classmates(self, n, seed=0):
        """An equal, seeded draw of classmates' answers from the same split, for the voice score:
        [(index in sft_classmates/<split>.jsonl, row)]. Empty if that file isn't there."""
        path = self.data / f"sft_classmates/{self.split}.jsonl"
        if not path.exists():
            return []
        rows = self.common.read_jsonl(path)
        picks = sorted(random.Random(seed).sample(range(len(rows)), min(n, len(rows))))
        return [(j, rows[j]) for j in picks]

    def what(self, k, i, variant, **more):
        r = self.rows[i]
        return {"k": k, "row": i, "id": self.common.prompt_key(r["prompt"]), "class_id": r["class_id"],
                "source": r["source"], "variant": variant, **more}

    # ---- writing

    def write(self, jobs_dir, name, job, meta):
        job = {"name": name, "stage": name.split("_")[0], "split": self.split, **job}
        p2lib.save_job(p2lib.job_path(jobs_dir, name), job)
        p2lib.save_json(jobs_dir / f"{name}.meta.json", {
            "name": name, "split": self.split, "model": job["model"], "kind": job["kind"],
            "rows_in_split_file": len(self.rows), "like_ids": self.like_ids, "embedder": self.embedder, "items": meta})
        P = job["unique_prompts"]
        if job["kind"] == "score":
            tokens = sum(len(P[p]) + len(job["answers"][a]) for p, a in job["items"])
            note = f"about {tokens / p2lib.SCORE_TOKENS_PER_S / 60:.0f} min at {p2lib.SCORE_TOKENS_PER_S:,} tokens/s"
        else:
            tokens = sum(len(P[p]) for p in job["requests"]["prompt"])
            note = f"{sum(map(len, P)):,} of them distinct (the rest can come from the prefix cache)"
        size = p2lib.job_path(jobs_dir, name).stat().st_size / 1e6
        print(f"  {name}: {p2lib.n_items(job):,} items, {len(P):,} distinct prompts, {tokens:,} prompt tokens "
              f"({note}); max_model_len {job['max_model_len']:,}; {size:.1f} MB", flush=True)
        return {"model": job["model"], "kind": job["kind"], "items": p2lib.n_items(job), "prompt_tokens": tokens,
                "sha256": p2lib.sha256(p2lib.job_path(jobs_dir, name))}

    def score_job(self, model, items):
        """items: [(prompt ids, answer ids, meta)] -> compact job + meta, longest prompt first."""
        items = sorted(items, key=lambda it: -len(it[0]))
        P, A = Pool(), Pool()
        pairs = [[P.add(p), A.add(a)] for p, a, _ in items]
        meta = [{**m, "n_prompt": len(p), "n_answer": len(a)} for p, a, m in items]
        longest = max(len(p) + len(a) for p, a, _ in items)
        return ({"model": model, "kind": "score", "unique_prompts": P.items, "answers": A.items, "items": pairs,
                 "max_model_len": p2lib.max_model_len(longest)}, meta)

    def gen_job(self, model, requests):
        """requests: [(prompt ids, temperature, like bias, seed, meta)], kept in order: requests that
        share a prompt sit together, so vLLM's prefix cache serves all but the first."""
        P = Pool()
        req = {"prompt": [], "temperature": [], "like_bias": [], "seed": []}
        meta = []
        for p, t, b, s, m in requests:
            req["prompt"].append(P.add(p))
            req["temperature"].append(float(t))
            req["like_bias"].append(float(b))
            req["seed"].append(int(s))
            meta.append({**m, "temperature": float(t), "like_bias": float(b), "seed": int(s), "n_prompt": len(p)})
        longest = max(len(p) for p in P.items) + p2lib.MAX_NEW_TOKENS
        return ({"model": model, "kind": "gen", "unique_prompts": P.items, "requests": req, "like_ids": self.like_ids,
                 "top_p": p2lib.TOP_P, "max_new_tokens": p2lib.MAX_NEW_TOKENS, "eos_token_id": self.tok.eos_token_id,
                 "stop": list(self.ec.STOPS) + p2lib.EXTRA_STOPS, "max_model_len": p2lib.max_model_len(longest)}, meta)


def build_val(args, jobs_dir):
    B = Build(args, "val")
    want = ["window", "full", "window_nopcw", "full_nopcw", "window_retr2", "full_retr2"]
    print(f"val: {len(B.spoken)} spoken answers of {len(B.rows)} rows; retrieval with {args.embedder}", flush=True)
    score, grid = [], {kind: [] for kind in p2lib.GRID_PROMPTS}
    for k, i in enumerate(B.spoken):
        messages, flags = B.spoken_variants(i, want)
        answer, _ = B.answers(i)
        ids = {v: B.ids(m) for v, m in messages.items()}
        for v in want:
            if v in ids:
                score.append((ids[v], answer, B.what(k, i, v, eos=True, **flags)))
        for kind in p2lib.GRID_PROMPTS:
            cells = [(t, b) for t in p2lib.GRID_TEMPERATURES for b in p2lib.GRID_LIKE_BIAS]
            if kind == "full" and k < p2lib.CHECK_ASKS:
                cells.append((p2lib.CHECK_TEMPERATURE, p2lib.CHECK_BIAS))
            grid[kind] += [(ids[kind], t, b, k, B.what(k, i, kind, **flags)) for t, b in cells]
    done = {}
    name = f"val_score_{p2lib.VAL_MODEL}"
    done[name] = B.write(jobs_dir, name, *B.score_job(p2lib.VAL_MODEL, score))
    name = f"val_gen_{p2lib.VAL_MODEL}"
    done[name] = B.write(jobs_dir, name, *B.gen_job(p2lib.VAL_MODEL, [r for kind in p2lib.GRID_PROMPTS for r in grid[kind]]))
    with_pcw = sum(1 for _, _, m in score if m["variant"] == "window_nopcw")
    retrieved = sum(1 for _, _, m in score if m["variant"] == "window_retr2" and m.get("retrieved"))
    print(f"  spoken answers with a pre-class-work line: {with_pcw}; with at least one retrieved past answer: {retrieved}")
    return done, None


def build_test(args, jobs_dir):
    if not args.final:
        sys.exit("test needs --final final_config.json: the configuration chosen on validation "
                 "(analyze.py val proposes one). The test set is opened once.")
    final = p2lib.validate_final(json.loads(args.final.read_text()))
    opened = sorted(p.name for p in (args.work / "out").glob("test_*"))
    if opened:
        sys.exit(f"test outputs already exist ({opened[0]}, ...): the test set is opened once. Not rebuilding.")
    B = Build(args, "test")
    spoken_pos = {i: k for k, i in enumerate(B.spoken)}
    print(f"test: {len(B.rows)} rows, {len(B.spoken)} spoken; final configuration {final}", flush=True)
    window = {i: B.ids(r["prompt"]) for i, r in enumerate(B.rows)}
    few = {i: B.fewshot(i) for i in range(len(B.rows))}
    few_ids = {i: B.ids(m) for i, (m, _) in few.items()}
    final_kind = final["prompt"]
    special = {}
    for i in B.spoken:
        messages, flags = B.spoken_variants(i, sorted({"full", final_kind}))
        special[i] = ({v: B.ids(m) for v, m in messages.items()}, flags)
    # Voice score (PREREG.md): my spoken answers and an equal, seeded draw of classmates' test answers.
    # The B models score every answer under both speaker tags; A and the base score classmates'
    # answers as stored (mine are already in `window`), for A's trained-minus-base score.
    me_tag_c = {i: B.ids(B.retag(B.rows[i]["prompt"], B.common.TAG_CLASSMATE)) for i in B.spoken}
    theirs = []
    for j, r in B.classmates(len(B.spoken)):
        assert r["prompt"][0]["content"].startswith(B.common.TAG_CLASSMATE + "\n"), "a classmate row without its tag"
        ans = B.tok(r["completion"][0]["content"] + B.tok.eos_token, add_special_tokens=False).input_ids
        what = {"k": -1, "row": j, "id": B.common.prompt_key(r["prompt"]), "class_id": r["class_id"],
                "source": r["source"], "speaker": "classmate", "eos": True}
        theirs.append((B.ids(r["prompt"]), B.ids(B.retag(r["prompt"], B.common.TAG_ME)), ans, what))
    t, bias = final["temperature"], final["like_bias"]
    done = {}
    for model in p2lib.MODELS:
        score, gen = [], []
        for i in range(len(B.rows)):
            k = spoken_pos.get(i, -1)
            with_eos, without = B.answers(i)
            score += [(window[i], with_eos, B.what(k, i, "window", eos=True)),
                      (window[i], without, B.what(k, i, "window", eos=False))]
            if model == "base":
                shots = {"shots": few[i][1]}
                score += [(few_ids[i], with_eos, B.what(k, i, "fewshot8", eos=True, **shots)),
                          (few_ids[i], without, B.what(k, i, "fewshot8", eos=False, **shots))]
            if model == "dpobest-B" and i in special:
                ids, flags = special[i]
                for v in sorted(ids):
                    score.append((ids[v], with_eos, B.what(k, i, v, eos=True, **flags)))
        if model in ("dpobest-B", "sft-B"):
            score += [(me_tag_c[i], B.answers(i)[0], B.what(spoken_pos[i], i, "voice_me_tagC", eos=True)) for i in B.spoken]
            for stored, as_me, ans, what in theirs:
                score += [(as_me, ans, {**what, "variant": "voice_cm_tagB"}), (stored, ans, {**what, "variant": "voice_cm_tagC"})]
        else:
            score += [(stored, ans, {**what, "variant": "voice_cm_stored"}) for stored, _, ans, what in theirs]
        for k, i in enumerate(B.spoken):
            gen.append((window[i], t, 0.0, k, B.what(k, i, "window", prompt="window")))
            if model == "base":
                gen.append((few_ids[i], t, 0.0, k, B.what(k, i, "fewshot8", prompt="fewshot8", shots=few[i][1])))
            if model == "dpobest-B":
                ids, flags = special[i]
                gen.append((ids[final_kind], t, bias, k, B.what(k, i, "final", prompt=final_kind, **flags)))
                if bias:  # without a bias the two would be the same request
                    gen.append((ids[final_kind], t, 0.0, k, B.what(k, i, "final_nobias", prompt=final_kind, **flags)))
        name = f"test_score_{model}"
        done[name] = B.write(jobs_dir, name, *B.score_job(model, score))
        name = f"test_gen_{model}"
        done[name] = B.write(jobs_dir, name, *B.gen_job(model, gen))
    shots = [n for _, n in few.values()]
    print(f"  few-shot: median {st.median(shots):.0f} examples per ask, {sum(n == 0 for n in shots)} asks with none")
    print(f"  voice score: {len(B.spoken)} spoken answers of mine against {len(theirs)} classmates' answers (seeded draw)")
    return done, final


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["val", "test"])
    ap.add_argument("--data", type=Path, help="Brady-GPT data folder (default: its data/)")
    ap.add_argument("--work", type=Path, default=p2lib.WORK, help="where jobs/, out/ and results/ live")
    ap.add_argument("--tokenizer", type=Path, help="default: checkpoints/7b/dpobest-B in the Brady-GPT folder")
    ap.add_argument("--embedder", default="BAAI/bge-large-en-v1.5", help="for retrieval and few-shot")
    ap.add_argument("--final", type=Path, help="test: the final configuration (prompt, temperature, like_bias)")
    ap.add_argument("--limit", type=int, help="val: spoken answers; test: rows. For quick passes only.")
    ap.add_argument("--any-tokenizer", action="store_true", help="skip the OLMo 3 7B tokenizer check (smoke tests)")
    args = ap.parse_args()
    jobs_dir = args.work / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    done, final = (build_val if args.stage == "val" else build_test)(args, jobs_dir)
    assert list(done) == p2lib.job_names(args.stage), "job names out of step with p2lib.job_names"
    p2lib.save_json(jobs_dir / f"{args.stage}.manifest.json", {
        "stage": args.stage, "built": datetime.datetime.now().isoformat(timespec="seconds"), "limit": args.limit,
        "embedder": args.embedder, "final": final, "jobs": done}, indent=1)
    print(f"wrote {len(done)} jobs and {args.stage}.manifest.json to {jobs_dir}")


if __name__ == "__main__":
    main()
