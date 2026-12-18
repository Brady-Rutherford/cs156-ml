"""Unit tests of Watson-GPT's training wrapper, scorer, sampler and analysis. Invented rows only.

    /Users/brady/ai_lab/experiments/brady-gpt/.venv/bin/python watson/tests/run.py unit    # from pipeline3/
    /Users/brady/cs156-ml/.venv/bin/python -m pytest watson/tests/test_wg_unit.py -q       # (no peft there: a few skip)
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import BRADY_GPT, P2_POD, need_brady_gpt, skip  # noqa: E402

from watson import analyze, wglib, wgscore, wgtrain  # noqa: E402


# ----------------------------------------------------------------------------- prompts and stops


def test_retag_swaps_only_the_first_line():
    content = f"{wglib.TAG_BRADY}\nClass discussion in X101\n\nsome words\n\nWhat do you say?"
    out = wglib.retag(content, wglib.TAG_WATSON)
    assert out.split("\n", 1)[0] == wglib.TAG_WATSON and out.split("\n", 1)[1] == content.split("\n", 1)[1]
    assert wglib.retag(out, wglib.TAG_BRADY) == content
    try:
        wglib.retag("no tag here\nrest", wglib.TAG_BRADY)
    except ValueError:
        pass
    else:
        raise AssertionError("a prompt without a known tag must be refused")


def test_cut_at_stops_like_vllm():
    assert wglib.cut_at_stops("an answer\nProfessor: next") == ("an answer", True)
    assert wglib.cut_at_stops("one\nStudent 2: two\nBrady: three") == ("one", True)
    assert wglib.cut_at_stops("plain answer") == ("plain answer", False)
    assert wglib.cut_at_stops("x <|user|> y") == ("x ", True)


def test_stops_and_tags_match_brady_gpt_and_pipeline2():
    need_brady_gpt()
    import common
    import eval_context

    if not (P2_POD / "p2lib.py").exists():
        skip("pipeline2/pod is not here (on the pod, only Brady-GPT's scripts are)")
    p2lib = _load(P2_POD / "p2lib.py", "p2lib_for_test")
    assert wglib.STOPS == list(eval_context.STOPS) + list(p2lib.EXTRA_STOPS)
    assert (wglib.TEST_SAMPLING["top_p"], wglib.TEST_SAMPLING["max_new_tokens"]) == (p2lib.TOP_P, p2lib.MAX_NEW_TOKENS)
    assert (wglib.TAG_BRADY, wglib.TAG_CLASSMATE) == (common.TAG_ME, common.TAG_CLASSMATE)
    bd = _load(Path(wglib.__file__).with_name("build_data.py"), "build_data_for_test")
    assert wglib.TAG_WATSON == bd.TAG_WATSON
    assert wgtrain.EFFECTIVE_BATCH == common.EFFECTIVE_BATCH and wgtrain.MY_REPEATS == common.MY_REPEATS
    assert wglib.VOCAB == p2lib.VOCAB


# ----------------------------------------------------------------------------- the scorer


class FakeModel:
    """Answers like a causal LM: at position t it puts probability `p` on the token that really comes
    next in the sequence it was given (the rest spread evenly), except at positions in `flat`, where
    every token is equally likely. Logits for the last `logits_to_keep` positions, as transformers."""

    def __init__(self, vocab, p, flat=()):
        import torch

        self.device, self.vocab, self.p, self.flat = torch.device("cpu"), vocab, p, set(flat)

    def __call__(self, input_ids, logits_to_keep, use_cache=False):
        import torch

        seq = input_ids[0].tolist()
        rows = []
        for t in range(len(seq)):
            row = torch.zeros(self.vocab)
            if t + 1 < len(seq) and t not in self.flat:
                # logit x on the right token, 0 elsewhere: p = e^x / (e^x + V - 1)
                row[seq[t + 1]] = math.log(self.p * (self.vocab - 1) / (1 - self.p))
            rows.append(row)
        logits = torch.stack(rows)[None, -logits_to_keep:]
        return SimpleNamespace(logits=logits)


def test_scorer_hand_computed():
    prompt, answer = [1, 2, 3, 0, 2], [3, 1, 2]           # vocabulary of 4; the last answer token is "eos"
    lp = wgscore.token_logprobs(FakeModel(4, 0.5), prompt, answer)
    assert all(abs(x - math.log(0.5)) < 1e-6 for x in lp) and len(lp) == 3
    # flat at the position that predicts the end token (the last-but-one of the sequence)
    flat = len(prompt) + len(answer) - 2
    lp = wgscore.token_logprobs(FakeModel(4, 0.5, flat={flat}), prompt, answer)
    item = {"set": "brady", "row": 7, "id": "x", "class_id": 1, "variant": "as_written", "prompt": prompt,
            "answer": answer, "seq_sha1": "s", "answer_sha1": "a"}
    rec = wgscore.record(item, "base", lp)
    assert abs(rec["loss"] - (2 * math.log(2) + math.log(4)) / 3) < 1e-6      # 0.9242
    assert abs(rec["loss_no_eos"] - math.log(2)) < 1e-6
    assert abs(rec["logp_eos"] + math.log(4)) < 1e-6 and rec["n_tokens"] == 3 and rec["n_prompt"] == 5
    # an off-by-one would read the prediction of the prompt's last token from the wrong place
    flat_prompt_end = len(prompt) - 1
    lp = wgscore.token_logprobs(FakeModel(4, 0.5, flat={flat_prompt_end}), prompt, answer)
    assert abs(lp[0] + math.log(4)) < 1e-6 and abs(lp[1] - math.log(0.5)) < 1e-6


def test_scorer_equals_brady_gpt_reference_scorer():
    need_brady_gpt()
    import eval_context

    model = FakeModel(4, 0.7, flat={6})
    items = [{"prompt": [1, 2, 3, 0, 2], "answer": [3, 1, 2]}, {"prompt": [2, 2], "answer": [1, 3, 3, 0]}]
    ours = [sum(wgscore.token_logprobs(model, it["prompt"], it["answer"])) / len(it["answer"]) for it in items]
    theirs = eval_context.hf_means(model, items)
    assert max(abs(a - b) for a, b in zip(ours, theirs)) < 1e-6


def _tiny_tokenizer():
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import tiny

        return tiny.tokenizer()
    except ImportError as e:
        skip(f"no tokenizers/transformers here ({e})")


def _rows(persona, n, first_class=0, seed=0):
    rng = random.Random(seed)
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()
    out = []
    for i in range(n):
        content = (f"{wglib.TAGS[persona]}\nClass discussion in X101 - Session {i % 10}\n\n"
                   + " ".join(rng.choice(words) for _ in range(15)) + "\n\nWhat do you say?")
        out.append({"prompt": [{"role": "user", "content": content}],
                    "completion": [{"role": "assistant", "content": " ".join(rng.choice(words) for _ in range(20))}],
                    "source": "class_turn", "class_id": first_class + i // 3})
    return out


def test_items_share_answer_tokens_and_tag_only_cross_cells():
    need_brady_gpt()
    tok = _tiny_tokenizer()
    import common
    from generate import prompt_ids

    tok.chat_template = common.CHAT_TEMPLATE
    sets = {"brady": [(2 * i, r) for i, r in enumerate(_rows("brady", 6))], "watson": list(enumerate(_rows("watson", 6, 10)))}
    items = wgscore.build_items(tok, prompt_ids, sets)
    by = {}
    for it in items:
        by.setdefault((it["set"], it["row"]), {})[it["variant"]] = it
    assert len(by) == 12 and all(len(v) == 2 for v in by.values())
    for (s, _), v in by.items():
        other = "watson" if s == "brady" else "brady"
        assert set(v) == {"as_written", f"tag_{other}"}
        assert v["as_written"]["answer"] == v[f"tag_{other}"]["answer"]
        assert v["as_written"]["answer_sha1"] == v[f"tag_{other}"]["answer_sha1"]
        assert v["as_written"]["prompt"] != v[f"tag_{other}"]["prompt"]
        assert v["as_written"]["answer"][-1] == tok.eos_token_id
    again = wgscore.build_items(tok, prompt_ids, sets)  # built from the tokenizer alone: the same every time
    assert [it["seq_sha1"] for it in again] == [it["seq_sha1"] for it in items]
    # which items each model scores
    brady_rows = [it for it in items if it["set"] == "brady"]
    assert sum(wgscore.applies(it, "base") for it in brady_rows) == 6
    assert sum(wgscore.applies(it, "watson") for it in brady_rows) == 12     # as written + under its own tag
    assert sum(wgscore.applies(it, "brady_b") for it in brady_rows) == 6


def _template_check(tok, rows):
    """prompt_ids + tok(answer + eos) must equal the tokens TRL trains on: the chat template of
    prompt + completion, the completion being what follows the prompt's tokens."""
    from generate import prompt_ids

    bad = 0
    for r in rows:
        full = tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=False)
        ids = tok(full, add_special_tokens=False).input_ids
        ours = prompt_ids(tok, r["prompt"]) + wgscore.answer_ids(tok, r["completion"][0]["content"])
        bad += ids != ours
    return bad


def test_scored_tokens_are_the_trained_tokens():
    need_brady_gpt()
    import common

    tok = _tiny_tokenizer()
    tok.chat_template = common.CHAT_TEMPLATE
    assert _template_check(tok, _rows("watson", 8) + _rows("brady", 8)) == 0


def test_scored_tokens_are_the_trained_tokens_real_tokenizer():
    """The same with OLMo 3's own tokenizer, if this machine has it cached (no download)."""
    need_brady_gpt()
    import common
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(wglib.BASE_MODEL, revision=wglib.BASE_REVISION, local_files_only=True)
    except Exception:  # noqa: BLE001
        skip("OLMo 3's tokenizer is not in the local cache")
    tok.chat_template = tok.chat_template or common.CHAT_TEMPLATE
    assert len(tok) == wglib.VOCAB
    assert _template_check(tok, _rows("watson", 8) + _rows("brady", 8)) == 0


def test_reference_check_and_preflight_spread():
    recs = [{"set": "brady", "row": r, "variant": "as_written", "n_prompt": 100 + r, "n_tokens": 20, "loss": 2.5 + r / 100}
            for r in range(30)]
    ref = {str(r["row"]): [r["loss"] + 0.002, r["n_prompt"], r["n_tokens"]] for r in recs}
    ok = wgscore.compare_reference(recs, ref)
    assert ok["passed"] and abs(ok["mean_diff"] + 0.002) < 1e-9
    shifted = {k: [v[0] - 0.02, v[1], v[2]] for k, v in ref.items()}
    assert not wgscore.compare_reference(recs, shifted)["passed"]                 # a one-way shift of 0.02
    recount = {**ref, "3": [ref["3"][0], ref["3"][1] + 1, ref["3"][2]]}
    chk = wgscore.compare_reference(recs, recount)
    assert not chk["passed"] and chk["token_counts_differ"] == 1                 # different tokens: refuse
    items = [{"set": "brady", "row": r, "variant": "as_written", "prompt": [0] * (10 + r)} for r in range(100)]
    items += [{"set": "watson", "row": r, "variant": "as_written", "prompt": [0]} for r in range(5)]
    picks = wgscore.preflight_rows(items, {str(r): [0, 0, 0] for r in range(0, 100, 2)}, n=24)
    lengths = [len(p["prompt"]) for p in picks]
    assert len(picks) == 24 and lengths == sorted(lengths) and lengths[0] == 10 and lengths[-1] == 108
    assert all(p["set"] == "brady" and p["row"] % 2 == 0 for p in picks)


def test_recipe_comparison():
    base = dict(learning_rate=1e-4, num_train_epochs=1.0, max_steps=-1, lr_scheduler_type=SimpleNamespace(value="cosine"),
                warmup_steps=0.03, max_length=2048, per_device_train_batch_size=4, gradient_accumulation_steps=8)
    brady = SimpleNamespace(**base)
    same = SimpleNamespace(**{**base, "per_device_train_batch_size": 2, "gradient_accumulation_steps": 16})
    assert wgtrain.compare_args(same, brady, wgtrain.SFT_KEYS) == {}                 # 2 x 16 = 4 x 8
    other = SimpleNamespace(**{**base, "learning_rate": 2e-4, "gradient_accumulation_steps": 4})
    diff = wgtrain.compare_args(other, brady, wgtrain.SFT_KEYS)
    assert set(diff) == {"learning_rate", "effective_batch"} and diff["effective_batch"] == [16, 32]


def test_recipe_lora_comparison(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    cfg = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": ["q_proj", "k_proj", "v_proj"], "task_type": "CAUSAL_LM"}
    a.write_text(json.dumps(cfg))
    b.write_text(json.dumps({**cfg, "target_modules": ["v_proj", "q_proj", "k_proj"]}))
    assert wgtrain.compare_lora(a, b) == {}
    b.write_text(json.dumps({**cfg, "r": 8}))
    assert wgtrain.compare_lora(a, b) == {"r": [16, 8]}


# ----------------------------------------------------------------------------- the analysis


def synthetic_scores(path, effect_noise=0.0):
    """Known answer. Per row a shared difficulty d; Brady-GPT gains 0.4 on Brady's words and 0.1 on
    Watson's, Watson-GPT 0.1 on Brady's and 0.5 on his own. With effect_noise, Brady-GPT's gain on
    Brady's words varies by class (+/- effect_noise, balanced over classes): the mean stays 0.4."""
    import pandas as pd

    gains = {("brady_b", "brady"): 0.4, ("brady_b", "watson"): 0.1, ("watson", "brady"): 0.1,
             ("watson", "watson"): 0.5, ("base", "brady"): 0.0, ("base", "watson"): 0.0}
    recs = []
    for s, first_class in (("brady", 0), ("watson", 100)):
        for row in range(60):
            c = first_class + row // 6
            d = 3.0 + 0.3 * math.sin(row) + (0.2 if s == "watson" else 0.0)
            for m in ("base", "brady_b", "watson"):
                g = gains[(m, s)]
                if (m, s) == ("brady_b", "brady"):
                    g += effect_noise * (1 if (c % 2) else -1)
                for variant in ["as_written"] + ([f"tag_{wglib.PERSONA[m]}"] if m != "base" and wglib.PERSONA[m] != s else []):
                    loss = d - g + (0.05 if variant != "as_written" else 0.0)
                    recs.append({"set": s, "row": row, "id": f"{s}{row}", "class_id": c, "model": m, "variant": variant,
                                 "n_prompt": 50, "n_tokens": 10, "loss": loss, "loss_no_eos": loss + 0.1,
                                 "sum_logp_no_eos": 0.0, "logp_eos": 0.0, "seq_sha1": f"q{variant}{s}{row}",
                                 "answer_sha1": f"a{s}{row}"})
    pd.DataFrame(recs).to_parquet(path, index=False)
    return path


def test_analysis_known_answer(tmp_path):
    path = synthetic_scores(tmp_path / "scores.parquet")
    rep = analyze.analyze(path, None, None, None, None, need_local=False)
    lt = rep["loss_table"]
    assert abs(lt["base"]["brady"]["loss"] - lt["brady_b"]["brady"]["loss"] - 0.4) < 1e-9
    g = rep["gain_split"]["Brady's words: Brady-GPT as trained vs Watson-GPT"]
    assert abs(g["total_gain"]["difference"] - 0.4) < 1e-9
    assert abs(g["any_classroom_model"]["difference"] - 0.1) < 1e-9
    assert abs(g["only_own_model"]["difference"] - 0.3) < 1e-9
    assert abs(g["share_any_classroom_model"]["value"] - 0.25) < 1e-9 and g["identity_check"]
    h = rep["gain_split"]["Watson's words: Watson-GPT vs Brady-GPT as trained"]
    assert abs(h["total_gain"]["difference"] - 0.5) < 1e-9 and abs(h["only_own_model"]["difference"] - 0.4) < 1e-9
    assert rep["gain_split"]["Brady's words: Brady-GPT variant A (recipe-matched) vs Watson-GPT"] is None  # not scored
    w = rep["who_said_it"]["likelihood: brady_b vs watson, prompts as written"]
    assert w["value"] == 1.0 and w["balanced_accuracy"] == 1.0                  # +0.3 on Brady's rows, -0.4 on his
    c = rep["comparisons"]["brady_b minus base, brady's words"]["with_eos"]
    assert abs(c["difference"] + 0.4) < 1e-9 and c["a_better_on_share"] == 1.0
    # the own-tag variant reads the cross cells' second scores (0.05 worse here)
    o = rep["who_said_it"]["likelihood: brady_b vs watson, each model under its own tag"]
    assert o["value"] == 1.0


def test_analysis_interval_covers_truth(tmp_path):
    path = synthetic_scores(tmp_path / "scores.parquet", effect_noise=0.2)
    rep = analyze.analyze(path, None, None, None, None, need_local=False)
    t = rep["gain_split"]["Brady's words: Brady-GPT as trained vs Watson-GPT"]["total_gain"]
    assert abs(t["difference"] - 0.4) < 1e-9 and t["ci95"][0] < 0.4 < t["ci95"][1] and t["ci95"][1] - t["ci95"][0] > 0.05


def test_analysis_refuses_different_token_sequences(tmp_path):
    import pandas as pd

    path = synthetic_scores(tmp_path / "scores.parquet")
    df = pd.read_parquet(path)
    k = df.index[(df["model"] == "watson") & (df["variant"] == "as_written")][0]
    df.loc[k, "seq_sha1"] = "something else"
    df.to_parquet(path, index=False)
    try:
        analyze.load_scores(path)
    except SystemExit as e:
        assert "different token sequences" in str(e)
    else:
        raise AssertionError("must refuse losses scored on different tokens")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).parent))
    spec.loader.exec_module(mod)
    return mod


def test_statistics_are_pipeline2s():
    """The copied functions give exactly what the originals give."""
    need_brady_gpt()
    import eval_context

    if not (P2_POD / "analyze.py").exists():
        skip("pipeline2/pod/analyze.py not found")
    p2 = _load(P2_POD / "analyze.py", "p2_analyze_for_test")
    rng = random.Random(1)
    diffs = [rng.gauss(0.1, 0.3) for _ in range(90)]
    classes = [i // 7 for i in range(90)]
    assert analyze.class_bootstrap(diffs, classes) == eval_context.class_bootstrap(diffs, classes)
    a = {i: rng.random() for i in range(90)}
    b = {i: rng.random() for i in range(90)}
    cls = {i: i // 9 for i in range(90)}
    assert analyze.paired(a, b, cls) == p2.paired(eval_context, a, b, cls)
    pos, neg = [rng.random() + 0.2 for _ in range(50)], [rng.random() for _ in range(60)]
    pc, nc = [i // 5 for i in range(50)], [i // 6 for i in range(60)]
    assert analyze.auc_ci(pos, neg, pc, nc) == p2.auc_ci(pos, neg, pc, nc)
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()
    real = [" ".join(rng.choice(words) for _ in range(12)) for _ in range(40)]
    fake = [" ".join(rng.choice(words[:6]) for _ in range(12)) for _ in range(40)]
    cl = [i // 4 for i in range(40)]
    assert analyze.detector_auc(fake, real, cl) == p2.detector_auc(fake, real, cl)


def _fake_sources(tmp, leak=False):
    """An invented Brady-GPT folder, Watson data folder and Pipeline 2 pod folder, as podstage.py reads them."""
    bg, w, p2 = tmp / "bg", tmp / "w", tmp / "p2"

    def rows(persona, n, first_class, source="class_turn", tag=None):
        out = _rows(persona, n, first_class)
        for r in out:
            r["source"] = source
            if tag:
                r["prompt"] = [{"role": "user", "content": wglib.retag(r["prompt"][0]["content"], tag)}]
        return out

    for s, (n, c) in {"train": (12, 0), "val": (6, 40), "test": (6, 50)}.items():
        wglib.write_jsonl(w / "sft" / f"{s}.jsonl", rows("watson", n, c))
    test = rows("brady", 9, 60) + rows("brady", 3, 63, source="pcw")
    wglib.write_jsonl(bg / "data/sft/test.jsonl", test)
    wglib.write_jsonl(bg / "data/sft/train.jsonl", rows("brady", 9, 70))
    wglib.write_jsonl(bg / "data/sft_classmates/train.jsonl",
                      rows("brady", 9, 50 if leak else 70, tag=wglib.TAG_CLASSMATE))
    # validation rows: one class of them is one of Watson's test classes, and must be dropped
    wglib.write_jsonl(bg / "data/sft_classmates/val.jsonl", rows("brady", 6, 49, tag=wglib.TAG_CLASSMATE))
    for name in wglib.BRADY_ADAPTERS:
        for f in wglib.ADAPTER_FILES:
            (bg / "checkpoints/7b" / name).mkdir(parents=True, exist_ok=True)
            (bg / "checkpoints/7b" / name / f).write_bytes(b"x")
    for f in set(wglib.CODE_FILES) | set(wglib.ENV_FILES):
        (bg / f).write_text("# code\n")
    (p2 / "jobs").mkdir(parents=True)
    (p2 / "out").mkdir()
    meta = [{"row": i, "variant": "window", "eos": True, "source": r["source"], "n_prompt": 10, "n_answer": 5}
            for i, r in enumerate(test)]
    (p2 / "jobs/test_score_dpobest-B.meta.json").write_text(json.dumps({"items": meta}))
    (p2 / "out/test_score_dpobest-B.out.json").write_text(json.dumps([-2.5] * len(meta)))
    return bg, w, p2


def test_podstage_sends_exactly_the_declared_files(tmp_path):
    from watson import podstage

    bg, w, p2 = _fake_sources(tmp_path)
    m = podstage.stage(tmp_path / "stage", w, bg, p2)
    c = m["counts"]
    assert c["brady_test_spoken"] == {"rows": 9, "classes": 3}
    assert c["classmates_train"]["rows"] == 9 and c["classmates_val"]["rows"] == 3
    assert c["classmates_val"]["dropped_from_watson_held_out_classes"] == 3     # class 50 is a Watson test class
    assert c["pipeline2_reference_rows"] == {"dpobest-B": 9}
    spoken = wglib.read_jsonl(tmp_path / "stage/data/brady/test_spoken.jsonl")
    assert [r["row"] for r in spoken] == list(range(9)) and all(r["source"] == "class_turn" for r in spoken)
    sent = set(m["files"])
    assert {"data/watson/sft/train.jsonl", "data/classmates/val.jsonl", "adapters/sft-B/adapter_model.safetensors",
            "code/brady-gpt/train_sft.py", "env/uv.lock", "reference/p2_window.json"} <= sent
    assert not any(f.startswith("data/") and ("test.jsonl" in f and "classmates" in f or "/context/" in f) for f in sent)
    assert {f.split("/")[1] for f in sent if f.startswith("data/")} == {"watson", "brady", "classmates"}
    sums = (tmp_path / "stage/SHA256SUMS").read_text().splitlines()
    assert len(sums) == len(sent)
    n = podstage.gate_copy(tmp_path / "stage", tmp_path / "gate")
    gate = wglib.read_jsonl(tmp_path / "gate/train.jsonl")
    assert n == 24 and not any(r["prompt"][0]["content"].startswith(wglib.TAG_WATSON) for r in gate)


def test_podstage_refuses_a_held_out_class_in_classmates_rows(tmp_path):
    from watson import podstage

    bg, w, p2 = _fake_sources(tmp_path, leak=True)
    try:
        podstage.stage(tmp_path / "stage", w, bg, p2)
    except SystemExit as e:
        assert "held-out" in str(e)
    else:
        raise AssertionError("a Watson test class among the classmates' train rows must stop the push")


def test_modal_app_loads():
    """The app file defines its functions and entrypoints (needs the `modal` client; no network)."""
    try:
        import modal  # noqa: F401
    except ImportError:
        skip("no modal client in this environment (run with /Users/brady/anaconda3/bin/python)")
    from watson import modal_app

    for name in ("upload", "train", "score", "generate", "pull", "train_remote", "score_remote",
                 "generate_remote", "fetch_base"):
        assert hasattr(modal_app, name), name


# ----------------------------------------------------------------------------- skeptical checks (planted answers)


def _L(spec):
    """{(model, set, "as_written"): {row: (loss, loss)}} from {(model, set): {row: loss}}."""
    return {(m, s, "as_written"): {r: (x, x) for r, x in t.items()} for (m, s), t in spec.items()}


def test_variance_decomposition_sees_length_and_model():
    from watson import skeptic

    rng = random.Random(0)
    n_tok = {(s, r): rng.choice([8, 20, 50, 120, 300]) for s in ("brady", "watson") for r in range(60)}
    only_length = {(m, s): {r: 1.5 + 0.4 * math.log(n_tok[(s, r)]) + rng.gauss(0, 0.01) for r in range(60)}
                   for m in ("base", "brady_b", "watson") for s in ("brady", "watson")}
    d = skeptic.variance_decomposition(_L(only_length), n_tok, ("base", "brady_b", "watson"))
    assert d["r2"]["length"] > 0.99 and abs(d["added_by"]["model, after length and person"]) < 0.005
    with_model = {k: {r: x - (0.5 if k[0] == "brady_b" else 0) for r, x in t.items()} for k, t in only_length.items()}
    d = skeptic.variance_decomposition(_L(with_model), n_tok, ("base", "brady_b", "watson"))
    assert d["added_by"]["model, after length and person"] > 0.1 and d["r2"]["answer + model x person"] > 0.99


def test_first_n_ignores_a_gain_that_comes_late():
    import numpy as np

    from watson import skeptic

    T = {}
    for m, late in (("a", -1.0), ("b", -2.0)):          # equal on the first 40 tokens, a better after them
        T[(m, "brady", "as_written")] = {r: np.array([-3.0] * 40 + [late] * 30 + [-0.5]) for r in range(20)}
    cls = {r: r // 4 for r in range(20)}
    for n in (16, 32):
        f = skeptic.first_n(T, n)
        assert analyze.paired(f[("a", "brady", "as_written")], f[("b", "brady", "as_written")], cls)["difference"] == 0.0
    full = {m: {r: -float(lp.mean()) for r, lp in T[(m, "brady", "as_written")].items()} for m in "ab"}
    assert analyze.paired(full["a"], full["b"], cls)["difference"] < -0.3
    short = {("a", "brady", "as_written"): {0: np.array([-1.0] * 10 + [-0.5])}}
    assert skeptic.first_n(short, 16)[("a", "brady", "as_written")] == {}      # under 16 tokens: left out


def test_reweighting_removes_a_difference_that_is_only_length():
    from watson import skeptic

    # loss depends on length alone; Brady's answers are mostly short, Watson's mostly long
    n_tok = {("brady", r): 20 if r < 45 else 200 for r in range(60)}
    n_tok.update({("watson", r): 20 if r < 15 else 200 for r in range(60)})
    loss = {s: {r: 3.0 if n_tok[(s, r)] == 20 else 2.0 for r in range(60)} for s in ("brady", "watson")}
    raw = {s: st_mean(loss[s].values()) for s in loss}
    assert raw["brady"] - raw["watson"] > 0.4
    w = skeptic.length_weights(n_tok)
    re_ = {s: skeptic.weighted_mean(loss[s], w, s) for s in loss}
    assert abs(re_["brady"] - re_["watson"]) < 1e-12
    cls = {r: r // 6 for r in range(60)}
    d = skeptic.weighted_paired({r: x + 0.1 for r, x in loss["brady"].items()}, loss["brady"], cls, w, "brady")
    assert abs(d["difference"] - 0.1) < 1e-12 and d["ci95"][0] - 1e-12 <= 0.1 <= d["ci95"][1] + 1e-12


def st_mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def test_position_curves_known_values():
    import numpy as np

    from watson import skeptic

    T = {("m", "brady", "as_written"): {0: np.array([-1.0, -2.0, -0.1]), 1: np.array([-3.0, -0.1])}}
    c = skeptic.position_curves(T)["m"]["brady"]
    assert c["mean_logprob"] == [-2.0, -2.0] and c["answers"] == [2, 1]          # end tokens left out


def test_likelihood_auc_with_length_held_fixed():
    from watson import skeptic

    rng = random.Random(1)
    # a "likelihood" score that is only length plus noise: high AUC overall, chance within a length bin
    n_pos = [rng.choice([20, 20, 20, 200]) for _ in range(200)]
    n_neg = [rng.choice([20, 200, 200, 200]) for _ in range(200)]
    s_pos = [-(math.log(n)) + rng.gauss(0, 0.1) for n in n_pos]
    s_neg = [-(math.log(n)) + rng.gauss(0, 0.1) for n in n_neg]
    c_pos, c_neg = [i // 10 for i in range(200)], [100 + i // 10 for i in range(200)]
    raw = analyze.auc_ci(s_pos, s_neg, c_pos, c_neg)["value"]
    w = skeptic.within_length(analyze.auc_ci, s_pos, s_neg, n_pos, n_neg, c_pos, c_neg)
    assert raw > 0.7 and 0.35 < w["stratified_auc"] < 0.65 and 0.35 < w["matched"]["value"] < 0.65


def test_surface_baselines_and_raw_length():
    from watson import skeptic

    rng = random.Random(2)
    vocab = "alpha beta gamma delta epsilon zeta".split()
    short = lambda: " ".join(rng.choice(vocab) for _ in range(rng.randint(3, 8))) + "."  # noqa: E731
    long_ = lambda: " ".join(rng.choice(vocab) for _ in range(rng.randint(40, 80))) + "."  # noqa: E731
    train = {"brady": [short() for _ in range(60)], "watson": [long_() for _ in range(60)]}
    test = {"brady": [short() for _ in range(30)], "watson": [long_() for _ in range(30)]}
    classes = {"brady": [i // 5 for i in range(30)], "watson": [50 + i // 5 for i in range(30)]}
    tokens = {s: [len(t.split()) + 1 for t in test[s]] for s in test}
    r = skeptic.feature_baselines(analyze.auc_ci, train, test, classes, tokens)
    assert r["tokens, raw (shorter says Brady)"]["value"] == 1.0 and r["length only, fitted (log words)"]["value"] > 0.95
    assert len(r["features"]) == 8


def test_characteristic_words_find_a_planted_word_and_skip_masks():
    from watson import skeptic

    rng = random.Random(3)
    vocab = "the a of model data class answer we think".split()
    text = lambda extra: " ".join(rng.choice(vocab) for _ in range(20)) + f" {extra} [NAME] said"  # noqa: E731
    a = [text("zebra zebra") for _ in range(40)]
    b = [text("giraffe") for _ in range(40)]
    r = skeptic.fightin_words(a, b, a[:10] + b[:10], top=5, min_count=5)
    assert r["a"][0]["ngram"].startswith("zebra") and "giraffe" in [x["ngram"] for x in r["b"][:2]]
    assert not any("name" in x["ngram"].split() for x in r["a"] + r["b"])


def test_token_gains_find_the_planted_token():
    import numpy as np

    from watson import skeptic

    ids = {("brady", r): np.array([5, 7, 9, 7, 0]) for r in range(20)}        # 0 = the end token
    T = {("m", "brady", "as_written"): {r: np.array([-1.0, -0.5, -1.0, -0.5, -0.2]) for r in range(20)},
         ("base", "brady", "as_written"): {r: np.array([-1.0, -2.5, -3.0, -2.5, -0.2]) for r in range(20)}}
    decode = {5: " the", 7: " like", 9: " ["}.get
    g = skeptic.token_gains(T, ids, "m", "base", "brady", decode, min_count=5)
    assert g["a_over_b"][0]["token"] == " like" and g["a_over_b"][0]["sum"] == 80.0
    assert all(x["token"] != " [" for x in g["a_over_b"] + g["b_over_a"])          # mask pieces dropped


def test_rates_known_counts():
    from watson import skeptic

    r = skeptic.rates(["Um I think we like this? Maybe [NAME] knows.", "So yeah, we tried it."])
    assert r["answers"] == 2 and r["median_words"] == 6.5                          # 8 and 5 words; the mask is no word
    assert abs(r["questions_per_100_words"] - 100 / 13) < 1e-9                      # 13 words, one question
    assert abs(r["first_person_singular_per_100_words"] - 100 / 13) < 1e-9
    assert abs(r["first_person_plural_per_100_words"] - 200 / 13) < 1e-9
    assert abs(r["'like' per 1000 words"] - 1000 / 13) < 1e-9
    assert abs(r["hedges_per_1000_words"] - 2000 / 13) < 1e-9                      # "I think", "maybe"


def test_detector_length_controls():
    from watson import skeptic

    rng = random.Random(4)
    vocab = "alpha beta gamma delta epsilon zeta eta theta".split()
    real = [" ".join(rng.choice(vocab) for _ in range(rng.randint(5, 15))) for _ in range(60)]
    gen = [" ".join(rng.choice(vocab) for _ in range(rng.randint(60, 120))) for _ in range(60)]
    classes = [i // 6 for i in range(60)]
    r = skeptic.length_detector(analyze.auc_ci, analyze.detector_auc, gen, real, classes)
    assert r["length_only"]["value"] > 0.95 and r["length_matched_prompts"] == 0      # no prompt has both in one bin


def test_voice_and_recipe_pairs_known_answer(tmp_path):
    import pandas as pd

    recs = []
    for s, first in (("brady", 0), ("watson", 100)):
        for row in range(30):
            c = first + row // 5
            for m in ("base", "brady_b", "watson_b", "brady_a", "watson"):
                persona = wglib.PERSONA[m]
                gain = 0.0 if m == "base" else (0.4 if persona == s else 0.1)
                variants = ["as_written"]
                if persona and persona != s:
                    variants.append(f"tag_{persona}")
                if m in wglib.KNOWS_CLASSMATE:
                    variants.append("tag_classmate")
                for v in variants:
                    loss = 3.0 - gain + (0.2 if v == "tag_classmate" and persona == s else 0.0)
                    recs.append({"set": s, "row": row, "id": f"{s}{row}", "class_id": c, "model": m, "variant": v,
                                 "n_prompt": 50, "n_tokens": 10 + row, "loss": loss, "loss_no_eos": loss,
                                 "sum_logp_no_eos": 0.0, "logp_eos": 0.0, "seq_sha1": f"q{v}{s}{row}",
                                 "answer_sha1": f"a{s}{row}", "answer_ids": [1] * (10 + row),
                                 "token_logprobs": [-loss] * (10 + row)})
    pd.DataFrame(recs).to_parquet(tmp_path / "scores.parquet", index=False)
    rep = analyze.analyze(tmp_path / "scores.parquet", None, None, None, None, need_local=False)
    b = rep["recipe_matched"]["B"]
    assert b["headline"] and abs(b["gain_split"]["brady's words"]["only_own_model"]["difference"] - 0.3) < 1e-9
    assert rep["recipe_matched"]["A"] and rep["recipe_matched"]["B before DPO"] is None
    d = b["watson_model_minus_brady_model"]["brady's words"]
    assert abs(d["first 16 tokens"]["difference"] - 0.3) < 1e-9 and abs(d["length reweighted"]["difference"] - 0.3) < 1e-9
    v = rep["voice"]["watson_b"]
    assert abs(v["watson's turns"]["mean"] - 0.2) < 1e-9 and abs(v["brady's turns"]["mean"]) < 1e-9
    assert v["auc_watson_over_brady"]["value"] == 1.0
    assert "B" in analyze.markdown(rep)


# ----------------------------------------------------------------------------- the debate (formats, turns, scores)


SESSION = {"course": "X101", "title": "Wizards and magic", "activity": "Debate", "study_guide": " ".join(["magic"] * 30),
           "los": [("#alchemy", "Explain folklore.")]}


def _turns(n, words=12):
    out = []
    for i in range(n):
        who = "Professor" if i % 2 == 0 else "Brady"
        text = " ".join(f"w{i}x{j}" for j in range(words)) + ("?" if i % 4 == 0 else ".")
        out.append({"who": who, "text": text, "speaker": "watson" if who == "Professor" else "brady"})
    return out


def test_debate_prompts_parse_like_training_prompts():
    from watson import wgformat as f

    turns = _turns(7)
    for i in range(8):
        if i % 2 == 0:
            p = f.check_persona(f.parse_prompt(f.watson_prompt(SESSION, turns, i, tag=wglib.TAG_WATSON)), "watson", wglib.TAGS)
            if i:
                assert p["dialogue"][-1] == (turns[i - 1]["who"], turns[i - 1]["text"])     # the student's last turn last
        else:
            for full in (True, False):
                p = f.check_persona(f.parse_prompt(f.brady_prompt(SESSION, turns, i, full=full, tag=wglib.TAG_BRADY)),
                                    "brady", wglib.TAGS)
                assert p["dialogue"][0][0] == "Professor" and turns[i - 1]["text"] in [t for _, t in p["dialogue"]]
                assert (p["history"] is not None) == (full and f.find_ask(turns, i) > 0)   # the class before the ask
    try:
        f.parse_prompt("Answer as: Brady\nSomething else\n\nWhat do you say?")
    except f.FormatError:
        pass
    else:
        raise AssertionError("a malformed header must be refused")


def test_watson_window_is_build_datas():
    """wgformat.watson_prompt lays out a turn exactly as build_data.class_rows does."""
    from watson import wgformat as f

    bd = _load(Path(wglib.__file__).with_name("build_data.py"), "build_data_for_debate_test")
    turns = _turns(9, words=70)
    full = [{**t, "segment": "Debate", "start": float(i), "end": float(i) + 0.5,
             "utts": [{"start": float(i), "end": float(i) + 0.5, "words": len(t["text"].split()), "raw": 1, "doubt": 0}]}
            for i, t in enumerate(turns)]
    head = f.header(wglib.TAG_WATSON, "X101", "Wizards", "Debate", [("#alchemy", "Explain folklore.")])
    ctx = f.context(" ".join(["magic"] * 30))
    rows, _ = bd.class_rows(full, lambda seg: head, lambda at: ctx)
    profs = [i for i, t in enumerate(turns) if t["who"] == "Professor"]
    assert len(rows) == len(profs)
    for i, r in zip(profs, rows):
        assert r["prompt"] == f.with_context(head, ctx, f.watson_body(turns, i))


def test_class_so_far_is_eval_contexts():
    need_brady_gpt()
    import eval_context

    from watson import wgformat as f

    c = f.brady_prompt(SESSION, _turns(5), 5, full=False, tag=wglib.TAG_BRADY)
    block = f.render_history(_turns(3), "Debate")
    assert f.insert_history(c, block) == eval_context.insert_history(c, block)


def test_turn_shaping():
    from watson import wgdebate as d

    ok, why = d.shape("One two three four. Five six seven eight nine? Ten eleven twelve thirteen", 3, 10)
    assert why is None and ok == "One two three four. Five six seven eight nine?"     # the unfinished tail is cut
    assert d.shape("One two three.\nProfessor: four five six.", 1, 20)[0] == "One two three."   # no other speaker's line
    assert d.shape("Hello [NAME] there friend.", 1, 20)[1] == "mask"
    assert d.shape("It is very very very good.", 1, 20)[1] == "loop"
    assert d.shape("Short one.", 5, 20)[1] == "too short"
    assert d.shape("A sentence that is far too long for the limit here.", 1, 5)[1].startswith("no complete")
    assert d.shape("Hey man, so. And more words follow here.", 2, 20, "Hey man, so.")[1] is None
    assert d.shape("Hey man, so.", 2, 20, "Hey man, so.")[1] == "nothing written after the forced words"
    assert d.unmask("Fine words. Ask [NAME] now. More words.") == "Fine words. More words."
    assert d.join("Hey man,", "what") == "Hey man, what" and d.join("Hey man,", " what") == "Hey man, what"


def test_debate_scoring_and_ranking():
    from watson import wgdebate as d

    cfg = d.load_config(Path(wglib.__file__).with_name("debate") / "wizards.toml")
    t = lambda sp, text, pos=None, flags=(): {"speaker": sp, "text": text, "words": len(text.split()),  # noqa: E731
                                              "forced_position": pos, "flags": list(flags)}
    turns = [t("watson", "Hey man, is magic just engineering in disguise today?", "start"),
             t("brady", "I think magic is engineering with better marketing honestly."),
             t("watson", "Engineering needs experiments, not folklore about learning rates."),
             t("brady", "But folklore about hyperparameters works more than it should.", flags=["x"])]
    s = d.score_debate(turns, cfg)
    assert s["on_topic"] == 1.0 and s["catchphrase"] == 1.0 and s["failures"] == 1 and s["responsive"] > 0.6
    w = cfg["scoring"]["weights"]
    assert abs(s["score"] - sum(w[k] * s[k] for k in w)) < 1e-12
    same = {"score": 1.0}
    assert [r[0] for r in d.rank([(5, [], same), (2, [], same), (9, [], {"score": 2.0})])] == [9, 2, 5]


def test_copy_check_and_catchphrase_counts():
    from watson import wgdebate as d

    row = {"prompt": [{"role": "user", "content": "x"}],
           "completion": [{"role": "assistant", "content": "one two three four five six seven eight nine ten eleven twelve thirteen"}]}
    idx = d.copy_index([row])
    assert d.copy_flags("so one two three four five six seven eight nine ten eleven twelve okay", idx, "T")
    assert not d.copy_flags("one two three four five six seven eight nine ten eleven", idx, "T")
    c = d.catchphrase_counts(["Hey man, what is it.", "so hey, man you there", "nothing here at all"])
    assert c["uses"] == 2 and c["texts_with_it"] == 2 and c["starts_with_it"] == 1 and c["words"] == 14


def test_two_active_adapters_equal_the_merged_model(tmp_path):
    """The debate engine (base + SFT and DPO adapters both active) gives the logits of the merged
    model Brady-GPT's own code builds (SFT merged, then DPO merged): LoRA deltas add up."""
    try:
        import peft  # noqa: F401
        import torch
    except ImportError:
        skip("no peft here: use Brady-GPT's .venv")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import tiny
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from watson import wgdebate as d

    tok = tiny.tokenizer()
    tiny.tiny_model(tmp_path / "base", tok)
    tiny.random_adapter(tmp_path / "base", tmp_path / "sft", 1)
    tiny.random_adapter(tmp_path / "base", tmp_path / "dpo", 2, below=tmp_path / "sft")
    tiny.random_adapter(tmp_path / "base", tmp_path / "other", 3)
    load = lambda: AutoModelForCausalLM.from_pretrained(tmp_path / "base", dtype=torch.float32)  # noqa: E731
    merged = PeftModel.from_pretrained(load(), str(tmp_path / "sft")).merge_and_unload()
    merged = PeftModel.from_pretrained(merged, str(tmp_path / "dpo")).merge_and_unload().eval()
    eng = d.Engine(load(), tok, {"m": [tmp_path / "sft", tmp_path / "dpo"], "o": [tmp_path / "other"]})
    ids = torch.tensor([[5, 9, 12, 30, 7, 41, 3]])
    with torch.no_grad():
        want = merged(input_ids=ids).logits
        with eng.use("o"):
            eng.model(input_ids=ids)
        with eng.use("m"):
            got = eng.model(input_ids=ids).logits
        with eng.use("base"):
            plain = eng.model(input_ids=ids).logits
        ref = load().eval()(input_ids=ids).logits
    assert torch.allclose(got, want, atol=1e-5) and torch.allclose(plain, ref, atol=1e-6)
    assert not torch.allclose(got, plain, atol=1e-3)


# ----------------------------------------------------------------------------- natural turns, engagement, placements


def test_mid_start_leak_and_engagement_rules():
    from watson import wgdebate as d

    assert d.mid_start("and then the model learns.") and d.mid_start("Which is why it fails.") and d.mid_start("...right.")
    assert not d.mid_start("So I think it is magic.") and not d.mid_start("But that is engineering.")
    assert not d.mid_start("I disagree completely.") and not d.mid_start("")
    inst = "Respond directly to what Brady just said, then make your own point."
    assert d.instruction_leak("Okay, respond directly to what Brady said earlier.", inst)
    assert not d.instruction_leak("Brady said something I respond to directly.", inst)
    prev = "Gradient descent is just alchemy. Why does tuning feel like magic?"
    e = d.engage_score("Tuning feels like magic because nobody checks. Alchemy had experiments too.", prev, None)
    assert e["answered"] == 1.0 and e["question"] > 0 and e["uptake"] > 0 and e["mid_start"] == 0
    assert abs(e["score"] - (e["uptake"] + 0.5 * e["question"] + 0.25)) < 1e-12
    rep = d.engage_score("Tuning feels like magic because nobody checks.", prev,
                         "Tuning feels like magic because nobody checks.")
    assert rep["self_repeat"] == 1.0 and rep["score"] < e["score"]
    assert d.engage_score("and tuning is magic.", prev, None)["mid_start"] == 1.0


def test_natural_turn_shaping():
    from watson import wgdebate as d

    ok = "I think so. The data is the wizard here."
    assert d.shape_natural(ok, True, 3, 150) == (ok, None, True)
    assert d.shape_natural(ok + "\nBrady: and more", False, 3, 150)[1:] == (None, True)       # ended at another speaker
    assert d.shape_natural(ok + " and it goes on", False, 3, 150)[1:] == ("ran past the budget", False)
    assert d.shape_natural("and the data is the wizard.", True, 3, 150)[1] == "starts mid-sentence"
    assert d.shape_natural("and the data is the wizard.", True, 3, 150, guard=False)[1] is None
    assert d.shape_natural("The data is the wizard", True, 3, 150)[1] == "no full stop at the end"
    assert d.shape_natural("The data is the wizard", True, 3, 150, full_stop=False)[1] is None
    long = "The " + " ".join(f"word{i}" for i in range(20)) + "."
    assert d.shape_natural(long, True, 3, 10)[1] == "too long" and d.shape_natural("Yes.", True, 3, 10)[1] == "too short"
    assert d.shape_natural("Hey man, so. Then more words.", True, 3, 150, "Hey man, so.")[1] is None
    assert d.shape_natural("Hey man, so.", True, 1, 150, "Hey man, so.")[1] == "nothing written after the forced words"


def test_instruction_placements_parse_and_land_where_declared():
    from watson import wgformat as f

    inst = "Respond directly to what Brady just said, then make your own point."
    turns = _turns(4)
    ask = f.watson_prompt(SESSION, turns, 4, tag=wglib.TAG_WATSON, placement="ask", instruction=inst)
    assert ask.endswith(f"\n\n{inst}\n\nWhat do you say?")
    p = f.check_persona(f.parse_prompt(ask, inst), "watson", wglib.TAGS)
    assert p["instruction"] == inst and p["dialogue"][-1] == (turns[3]["who"], turns[3]["text"])
    try:
        f.parse_prompt(ask)                    # without being told, the extra block is refused
    except f.FormatError:
        pass
    else:
        raise AssertionError("an instruction block must not parse as a training prompt")
    act = f.brady_prompt(SESSION, turns, 3, tag=wglib.TAG_BRADY, placement="activity", instruction="Answer directly.")
    assert f.parse_prompt(act)["activity"] == "Debate Answer directly."
    rd = f.watson_prompt(SESSION, turns, 4, tag=wglib.TAG_WATSON, placement="readings", instruction="Answer directly.")
    assert f.parse_prompt(rd)["context"][0].endswith("magic Answer directly.")
    assert f.with_ask_block("What do you say?", inst) == f"{inst}\n\nWhat do you say?"   # nothing said yet


def test_debate_measures_known_values(tmp_path):
    from watson import wgdebate as d

    turns = [{"speaker": "watson", "text": "Hey man, is it magic?", "words": 5, "forced_position": "start",
              "forced_prefix": "Hey man,", "ended_naturally": True},
             {"speaker": "brady", "text": "and magic is just math.", "words": 5, "ended_naturally": True},
             {"speaker": "watson", "text": "Math is magic then.", "words": 4, "ended_naturally": False},
             {"speaker": "brady", "text": "No, it is engineering.", "words": 4, "ended_naturally": True}]
    m = d.debate_measures(turns)
    assert m["natural_end_share"] == 0.75 and abs(m["continuation_start_share"] - 1 / 3) < 1e-12
    assert m["words_median"] == 4.5 and m["words_min"] == 4 and m["words_max"] == 5
    for s in (0, 1):
        wglib.write_jsonl(tmp_path / f"cand_seed{s}.jsonl", [{**t, "seed": s, "turn": i, "attempts": 2, "flags": [],
                                                            "segment": 1} for i, t in enumerate(turns)])
    fm = d.folder_measures(tmp_path)
    assert fm["debates"] == 2 and fm["turns"] == 8 and fm["turns_per_segment"] == 4 and fm["attempts_per_turn"] == 2


def _name_rows():
    """Synthetic masked rows in the training layout (invented words, no real names)."""
    rows = []
    for c in ("c1", "c2", "c3"):
        prompt = ("<tag>\nClass discussion in Course - Title\nActivity: Debate\n\n"
                  "Readings and pre-class instructions: Read about Gaussian processes.\n"
                  "Professor: okay so the plan is what [NAME] said. Brilliantly.\n"
                  "Student 1: we will try it, brilliantly " + "brilliantly " * 6 + "done.\n\nWhat do you say?")
        rows.append({"class_id": c, "prompt": [{"role": "user", "content": prompt}],
                     "completion": [{"role": "assistant", "content": "Yeah. [NAME]. I think the plan will work, so we go."}]})
    return rows


def test_name_guard_rules():
    from watson import wgdebate as d

    v = d.name_vocab(_name_rows())
    assert v["lower"]["brilliantly"] >= 20 and v["callon"]["Brilliantly"] == 3 and "Gaussian" in v["material"]
    g = d.NameGuard(v, {"Wizards"})
    named = ["Yeah. Zorblat.", "Zorblat, you wanna start out?", "I agree with Zorblat on this.", "Zorblat's point is good.",
             "Go ahead, Zorblat.", "And Zorblat?", "Splendidly."]
    for t in named:
        assert g(t), t
    assert [r for r, _ in g("Yeah. Zorblat.")] == ["call-on"] and [r for r, _ in g("I agree with Zorblat.")] == ["unknown capital"]
    clean = ["Exactly.", "Right?", "Brilliantly.", "Brady, you wanna start?", "Thanks, Professor Watson.",
             "We love the Wizards here.", "Gaussian processes are neat.", "Hello [NAME], welcome.", "The plan will work.",
             "I asked Will about it."]
    for t in clean:
        assert not g(t), t
    v1 = d.name_vocab(_name_rows()[:1])                       # course material of one class only is not enough
    assert "Gaussian" not in v1["material"] and d.NameGuard(v1)("Gaussian processes are neat.")
    vg = d.name_vocab(_name_rows(), given={"will"})            # the optional given-names list
    assert d.name_hits("I asked Will about it.", vg) == [("given name", "Will")]
    assert not d.name_hits("Will it work?", vg)               # an opener that is not called on stays a word
    assert g.unname("We start now. Yeah. Zorblat. The plan will work.") == "We start now. Yeah. The plan will work."
    cfg = {"debate": {"opening": "so Wizards first."}, "catchphrase": {"phrase": "Hey man,"}, "names": {"allow": ["Merlin"]}}
    assert {"Wizards", "Hey", "Merlin", "Magic"} <= d.config_allow([(cfg, {"title": "Magic", "los": []})])


def test_name_guard_in_every_turn_path():
    from watson import wgdebate as d

    g = d.NameGuard(d.name_vocab(_name_rows()))
    p = d.NAME_PROBLEM
    assert max(d.SEVERITY, key=lambda k: d.SEVERITY[k]) == p and max(d.NATURAL_SEVERITY, key=lambda k: d.NATURAL_SEVERITY[k]) == p
    assert d.shape("We start now. Yeah. Zorblat.", 1, 20, guard=g)[1] == p
    assert d.shape("We start now. Yeah. Zorblat.", 1, 20)[1] is None             # the guard is what catches it
    assert d.shape_natural("We start now. Yeah. Zorblat.", True, 1, 150, names=g)[1] == p
    assert d.shape_natural("Zorblat, you start and it goes on", False, 1, 150, names=g)[1] == p   # worse than running on
    assert d.first_sentence("Thanks, Zorblat.", 15, g) is None and d.first_sentence("Thanks, everyone.", 15, g)

    class Eng:
        def __init__(self, texts):
            self.texts, self.guard = texts, g
            self.tok = lambda s, add_special_tokens=False: SimpleNamespace(input_ids=[])

        def sample(self, key, ids, n, max_new_tokens, temperature, top_p, seed, stops=None):
            return [([i], True) for i in range(len(self.texts))][:n]

        def decode(self, ids):
            return self.texts[ids[0]]

    cfg = {"debate": {"rounds": 2, "candidates": 2, "max_new_tokens": 10, "temperature": 1.0, "top_p": 0.95,
                      "natural_max_new_tokens": 50, "min_turn_words": 3, "max_turn_words": 150, "start_guard": True,
                      "require_full_stop": True, "pick": "first"}, "engage": {}}
    one_clean = Eng(["Yeah. Zorblat. You start now please.", "The plan is fine and we start now."])
    text, _, flags, info = d.make_turn(one_clean, "k", [], "", 3, 40, cfg, 0, 1)
    assert text == "The plan is fine and we start now." and not flags and info["rejected"] == {p: 1}
    text, _, flags, info = d.make_turn_natural(one_clean, "k", [], "", cfg, 0, 1, None, None, "")
    assert text == "The plan is fine and we start now." and not flags and info["rejected"] == {p: 1}
    all_named = Eng(["We start now with it. Yeah. Zorblat.", "Zorblat, you wanna start out? We go then."])
    for text, _, flags, info in (d.make_turn(all_named, "k", [], "", 3, 40, cfg, 0, 1),
                                 d.make_turn_natural(all_named, "k", [], "", cfg, 0, 1, None, None, "")):
        assert flags and not g(text) and "Zorblat" not in text and info["rejected"] == {p: 4}   # never kept


def test_namecheck_reads_debates_and_finds_the_professor(tmp_path):
    from watson import wgdebate as d

    wglib.write_jsonl(tmp_path / "cand_seed0.jsonl", [{"model": "watson", "text": "Hey man, so."},
                                                      {"model": "brady_b", "text": "Sure."}])
    assert d.debate_lines(tmp_path / "cand_seed0.jsonl") == [(1, "watson", "Hey man, so."), (2, "brady_b", "Sure.")]
    (tmp_path / "d.txt").write_text("AI-generated debate.\n\nProfessor: Hey man, so.   [forced: start]\nBrady: Sure.\n")
    assert d.debate_lines(tmp_path / "d.txt") == [(3, "Professor", "Hey man, so."), (4, "Brady", "Sure.")]
    raw = tmp_path / "raw"
    for c, tid in (("1", 7), ("2", 7), ("3", 8)):
        (raw / c).mkdir(parents=True)
        (raw / c / "listing.json").write_text(json.dumps({"class": {"teacher-user-id": tid}}))
    (raw / "1" / "outcome_assessments.json").write_text(json.dumps(
        [{"grader-user": {"id": 7, "first-name": "Quorvin", "last-name": "Zell"}},
         {"grader-user": {"id": 8, "first-name": "Other", "last-name": "Grader"}}]))
    (tmp_path / "split.csv").write_text("class_id,split\n1,train\n2,train\n3,test\n")
    assert d.professor_terms(tmp_path, SimpleNamespace(RAW_DIR=raw)) == {"quorvin", "zell"}
