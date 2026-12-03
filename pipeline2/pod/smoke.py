"""Pipeline 2's pod tooling, end to end, with no class data, no network and no GPU.

    cd ~/ai_lab/experiments/brady-gpt && uv run python ~/cs156-ml/pipeline2/pod/smoke.py [dir]

Fake data (train, validation, test) and a tiny random OLMo 3 with the real tokenizer. The real
build_jobs.py, run_jobs.py, like_check.py, analyze.py, run_today.sh and pull.sh run against Brady-GPT's
stand-in for vLLM (pod/fake_vllm). The pod is a folder with its own HOME, and ssh is a local
stand-in, as in Brady-GPT's smoke_context.py.

    1. the short run: test jobs built from a hand-written final configuration, with no validation
       stage; `run_today.sh check`, a crash and a resume, `short`, the like check, pull.sh, analyze
    2. the test set is opened once: no build without a configuration, none after outputs exist,
       and the pod refuses a second, different test run
    3. the validation stage (kept for later): the grid, the -100 bias check, the chosen configuration

It proves the plumbing. Only the pod can prove vLLM itself (the crosscheck) and that vLLM applies
`logit_bias`. dir defaults to a fresh temp folder, removed at the end if everything passed.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import p2lib

P2 = Path(__file__).resolve().parent
BG = p2lib.brady_gpt()
import common  # noqa: E402
import eval_context as ec  # noqa: E402
import smoke_context  # noqa: E402  (its ssh stand-in)

FAILED = []
WORDS = "evidence sample method model reading class assumption result bias variance".split()
EMBEDDER = "BAAI/bge-small-en-v1.5"  # cached on the Mac; the smoke test downloads nothing


N_CLASSMATES = 20  # fewer than my spoken test answers, so the draw's cap is exercised too


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def run(args, env, label=None, expect=0, cwd=None):
    r = subprocess.run([str(a) for a in args], env=env, capture_output=True, text=True, cwd=cwd or BG)
    if label:
        ok = r.returncode == expect if isinstance(expect, int) else r.returncode != 0
        check(label, ok, "" if ok else f"exit {r.returncode}: {r.stdout[-400:]} {r.stderr[-600:]}")
    return r


def fake_split(data, split, first_class, n_classes):
    """smoke_context.fake_data's rows, for any split, plus what retrieval and the PCW test need: a
    `My pre-class work: ` line on every other class, answers long enough to retrieve, grade fields."""
    rows, history = [], []
    for c in range(first_class, first_class + n_classes):
        for i in range(5):
            w, v = WORDS[c % 10], WORDS[i]
            ctx = f"Readings and pre-class instructions: {w} and {v}."
            if c % 2 == 0:
                ctx += f"\nMy pre-class work: (What is {v}?) I wrote that the {v} depends on the {w}."
            content = (f"{common.TAG_ME}\nClass in CS156 - fake {c}\n\n{ctx}\n\n"
                       f"Professor: What about {WORDS[(c + i) % 10]}?\nStudent 1: Maybe.")
            answer = (f"So I think the {v} matters, like the {w} too, because the {WORDS[(c + 2 * i) % 10]} "
                      f"changes how we read the {WORDS[(i + 3) % 10]}, yeah.")
            prompt = [{"role": "user", "content": content}]
            row = {"prompt": prompt, "completion": [{"role": "assistant", "content": answer}], "source": "class_turn",
                   "speaker": common.ME, "class_id": c, "los": [f"#lo{c % 3}"], "grade": None, "grade_z": None}
            rows.append(row)
            if i == 2:  # a written answer: scored on test, skipped wherever only spoken answers count
                rows.append({**row, "source": "pcw"})
            lines = [f"Student {k % 3}: The {WORDS[k % 10]} seems related to the {WORDS[(k + c) % 10]}." for k in range(i * 6)]
            history.append({"id": common.prompt_key(prompt), "class_id": c, "history": "\n".join(lines)})
    common.write_jsonl(data / f"sft/{split}.jsonl", rows)
    if split != "train":
        common.write_jsonl(data / f"context/{split}.jsonl", history)
    return rows


def tiny_model(path, tokenizer_dir):
    """smoke_context.tiny_model, with the tokenizer taken from a local folder (the 1B base it
    defaults to is not in this Mac's cache any more)."""
    from transformers import AutoTokenizer, Olmo3Config, Olmo3ForCausalLM

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    config = Olmo3Config(vocab_size=len(tok), hidden_size=32, num_hidden_layers=8, num_attention_heads=2,
                         num_key_value_heads=2, intermediate_size=64, sliding_window=32,
                         max_position_embeddings=65536, initializer_range=0.2)
    Olmo3ForCausalLM(config).save_pretrained(path)
    tok.save_pretrained(path)
    return tok


def unit_tests(tok):
    print("== logic")
    c = f"{common.TAG_ME}\nheader\n\nReadings and pre-class instructions: a b.\nMy pre-class work: (q) my answer.\nOn screen (poll): p\n\nProfessor: ask?\nStudent 1: reply"
    cut, changed = p2lib.remove_pcw(c)
    check("PCW line removed, the lines around it kept", changed and "My pre-class work" not in cut
          and "Readings and pre-class instructions: a b.\nOn screen (poll): p\n\nProfessor: ask?" in cut)
    only = f"{common.TAG_ME}\nheader\n\nMy pre-class work: (q) my answer.\n\nProfessor: ask?"
    check("a context block that was only the PCW line disappears cleanly", p2lib.remove_pcw(only)[0] == f"{common.TAG_ME}\nheader\n\nProfessor: ask?")
    last = f"{common.TAG_ME}\nheader\n\nReadings and pre-class instructions: a.\nMy pre-class work: (q) x.\n\nProfessor: ask?"
    check("PCW as the last context line leaves no blank line behind", p2lib.remove_pcw(last)[0] == f"{common.TAG_ME}\nheader\n\nReadings and pre-class instructions: a.\n\nProfessor: ask?")
    none = f"{common.TAG_ME}\nheader\n\nProfessor: My pre-class work: is not a context line here"
    check("no PCW line: untouched, and words in the ask don't count", p2lib.remove_pcw(none) == (none, False))
    check("the token ids in p2lib are this tokenizer's", (p2lib.word_ids(tok, "like"), p2lib.word_ids(tok, "think"), p2lib.capital_ids(tok, "I"))
          == (p2lib.LIKE_IDS, p2lib.THINK_IDS, p2lib.I_IDS) and len(tok) == p2lib.VOCAB)
    gen = {"kind": "gen", "unique_prompts": [[1, 2], [3]], "requests": {"prompt": [0, 0, 1], "temperature": [0.8, 1.0, 1.0],
           "like_bias": [0.0, -0.5, 0.0], "seed": [0, 0, 1]}, "like_ids": [7, 9], "top_p": 0.95, "max_new_tokens": 8,
           "eos_token_id": 5, "stop": ["x"], "max_model_len": 4096}
    e = p2lib.expand(gen)
    check("expand: a generation grid becomes one request per cell", e["prompts"] == [[1, 2], [1, 2], [3]] and e["temperatures"] == [0.8, 1.0, 1.0]
          and e["logit_biases"] == [None, {"7": -0.5, "9": -0.5}, None] and e["seeds"] == [0, 0, 1])
    score = {"kind": "score", "unique_prompts": [[1], [2]], "answers": [[8, 5], [8]], "items": [[1, 0], [1, 1], [0, 0]], "max_model_len": 4096}
    check("expand: scoring items point at their prompt and answer", p2lib.expand(score)["score"] ==
          [{"prompt": [2], "answer": [8, 5]}, {"prompt": [2], "answer": [8]}, {"prompt": [1], "answer": [8, 5]}])


def meta_ok(meta):
    """No text in a meta file: every value is a number, a flag or a short label."""
    allowed = {"k", "row", "id", "class_id", "source", "variant", "eos", "n_prompt", "n_answer", "has_history", "has_pcw",
               "retrieved", "shots", "temperature", "like_bias", "seed", "prompt", "speaker"}
    return all(set(m) <= allowed and all(not isinstance(v, str) or len(v) <= 16 for v in m.values()) for m in meta)


def read_job(work, name):
    return (p2lib.load_job(p2lib.job_path(work / "jobs", name)),
            json.loads((work / "jobs" / f"{name}.meta.json").read_text())["items"])


def make_pod(sy, name, tiny, work):
    """A pretend pod: Brady-GPT's code and the fake data, the four models (links to the tiny one),
    this folder as ~/p2 with the test jobs."""
    home = sy / name
    code = home / "brady-gpt"
    code.mkdir(parents=True)
    for f in BG.glob("*.py"):
        shutil.copy(f, code)
    for f in ("pyproject.toml", "uv.lock"):
        shutil.copy(BG / f, code)
    shutil.copytree(BG / "pod", code / "pod", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(sy / "data", code / "data")
    (home / "models").mkdir()
    for m in p2lib.MODELS:
        os.symlink(tiny, home / "models" / m)
    shutil.copytree(P2, home / "p2", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    send_jobs(work, home, "test")
    return home


def send_jobs(work, home, stage):
    (home / "p2/jobs").mkdir(parents=True, exist_ok=True)
    shutil.copy(work / "jobs" / f"{stage}.manifest.json", home / "p2/jobs")
    for name in p2lib.job_names(stage):
        shutil.copy(p2lib.job_path(work / "jobs", name), home / "p2/jobs")


def short_run(sy, tiny, tok, env, data, rows):
    print("== the short run: test jobs from a hand-written configuration, no validation stage")
    work = sy / "work"
    build = [sys.executable, P2 / "build_jobs.py", "test", "--data", data, "--work", work, "--tokenizer", tiny, "--embedder", EMBEDDER]
    r = run(build, env, "building test jobs without a final configuration is refused", expect="fail")
    check("and says why", "final" in (r.stderr + r.stdout))
    final = sy / "final_config.json"
    final.write_text(json.dumps({"prompt": "full", "temperature": 1.0, "like_bias": 0}))
    run(build + ["--final", final], env, "test jobs build from a hand-written configuration, with no validation outputs")

    R, S = len(rows["test"]), sum(r["source"] == "class_turn" for r in rows["test"])
    C = min(S, N_CLASSMATES + 7)  # the voice score's draw of classmates' answers
    want = {"dpobest-B": (2 * R + S + S + 2 * C, 2 * S), "base": (4 * R + C, 2 * S), "sft-B": (2 * R + S + 2 * C, S),
            "dpobest-A": (2 * R + C, S)}
    manifest = json.loads((work / "jobs/test.manifest.json").read_text())
    check("the manifest lists the eight jobs in order, with the configuration", list(manifest["jobs"]) == p2lib.job_names("test")
          and manifest["final"] == {"prompt": "full", "temperature": 1.0, "like_bias": 0.0})
    jobs = {}
    for model, (n_score, n_gen) in want.items():
        sj, sm = jobs[f"score {model}"] = read_job(work, f"test_score_{model}")
        gj, gm = jobs[f"gen {model}"] = read_job(work, f"test_gen_{model}")
        check(f"{model}: {n_score} scoring items and {n_gen} generations", (len(sj["items"]), len(gj["requests"]["prompt"])) == (n_score, n_gen),
              f"{len(sj['items'])}, {len(gj['requests']['prompt'])}")
        check(f"{model}: meta lines up with the items and holds no text", len(sm) == n_score and len(gm) == n_gen and meta_ok(sm) and meta_ok(gm))
        lengths = [len(sj["unique_prompts"][p]) for p, _ in sj["items"]]
        check(f"{model}: longest prompts are scored first", lengths == sorted(lengths, reverse=True))
        e = p2lib.expand(gj)
        check(f"{model}: one seed per ask, the final temperature, no bias", e["seeds"] == [m["k"] for m in gm] and set(e["temperatures"]) == {1.0}
              and not any(e["logit_biases"]) and set(m["k"] for m in gm) == set(range(S)))
    sj, sm = jobs["score dpobest-B"]
    row_of = rows["test"]
    good = True
    voice = {"voice_me_tagC": 0, "voice_cm_tagB": 0, "voice_cm_tagC": 0}
    for (p, a), m in zip(sj["items"], sm):
        if m["variant"].startswith("voice_"):
            voice[m["variant"]] += 1
            text = tok.decode(sj["unique_prompts"][p])
            tag = common.TAG_ME if m["variant"] == "voice_cm_tagB" else common.TAG_CLASSMATE
            good &= text.startswith(f"<|user|>\n{tag}\n") and text.endswith("<|assistant|>\n") and m["eos"]
            if m["variant"] == "voice_me_tagC":
                good &= tok.decode(sj["answers"][a]) == row_of[m["row"]]["completion"][0]["content"] + tok.eos_token
            else:
                good &= m["speaker"] == "classmate" and tok.decode(sj["answers"][a]).startswith("Their view")
            continue
        r = row_of[m["row"]]
        text, ans = tok.decode(sj["unique_prompts"][p]), tok.decode(sj["answers"][a])
        real = r["completion"][0]["content"]
        good &= ans == real + (tok.eos_token if m["eos"] else "") and text.endswith("<|assistant|>\n")
        if m["variant"] == "window":
            good &= text == tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        else:
            good &= m["variant"] == "full" and m["source"] == "class_turn" and ("Class so far:" in text) == m["has_history"] \
                and text.count(r["prompt"][0]["content"].split("\n\nProfessor: ")[1]) == 1
    check("dpobest-B: every scoring item decodes to its own row's prompt and answer (window and full; with and without eos)", good)
    check("voice score: my answers under the classmate tag, classmates' answers under both tags", voice == {"voice_me_tagC": S, "voice_cm_tagB": C, "voice_cm_tagC": C}, str(voice))
    check("voice score: A and the base score classmates' answers as stored", all(
        sum(m["variant"] == "voice_cm_stored" for m in jobs[f"score {x}"][1]) == C for x in ("base", "dpobest-A")))
    bj, bm = jobs["score base"]
    shots_ok = all(tok.decode(bj["unique_prompts"][p]).count("<|assistant|>") == m["shots"] + 1
                   and tok.decode(bj["unique_prompts"][p]).endswith(row_of[m["row"]]["prompt"][0]["content"] + "\n<|assistant|>\n")
                   for (p, _), m in zip(bj["items"], bm) if m["variant"] == "fewshot8")
    check("base: a few-shot prompt is my earlier answers as chat turns, then the ask", shots_ok and max(m["shots"] for m in bm if m["variant"] == "fewshot8") == p2lib.FEWSHOT)
    train_classes = {r["class_id"] for r in rows["train"]}
    check("few-shot examples come from other classes (the train split)", not train_classes & {r["class_id"] for r in row_of})
    gj, gm = jobs["gen dpobest-B"]
    check("dpobest-B generates as trained and with the final prompt; bias 0 builds no duplicate", sorted({m["variant"] for m in gm}) == ["final", "window"]
          and all(m["prompt"] == "full" for m in gm if m["variant"] == "final"))

    for script in ("push.sh", "pull.sh", "run_today.sh"):
        run(["bash", "-n", P2 / script], env, f"{script} parses (push.sh is not run here: it would read the real data)")
    print("== on a pretend pod: check, a crash, short, like")
    smoke_context.shims(sy / "bin")
    digest = subprocess.run(["shasum", "-a", "256", str(tiny / "model.safetensors")], capture_output=True, text=True).stdout.split()[0]
    home = make_pod(sy, "pod", tiny, work)
    pod = {**env, "PATH": f"{sy / 'bin'}:{env['PATH']}", "UV_PROJECT_ENVIRONMENT": str(BG / ".venv"), "UV_NO_SYNC": "1", "UV_OFFLINE": "1",
           "UV_CACHE_DIR": str(Path.home() / ".cache/uv"), "MODEL_SHA": digest, "TAIL": "16", "CROSSCHECK": "6",
           "HOME": str(home), "FAKE_POD_HOME": str(home), "FAKE_VLLM_LOG": str(home / "fake.log")}
    pod.pop("BRADY_GPT_DIR", None)
    out = home / "p2/out"
    r = run(["bash", "p2/run_today.sh", "check"], {**pod, "HF_TOKEN": "not-a-real-token"}, "check: models found, checksum and crosscheck pass", cwd=home)
    check("check: the attention backend is written down", (home / "brady-gpt/data/generations/7b/context-backend.txt").exists())
    check("check: nothing was downloaded and no marker is left", "-> ~/models/" not in r.stdout and not (out / "check.running").exists())
    calls = [json.loads(x) for x in (home / "fake.log").read_text().splitlines()]
    check("check: the login is dropped before any model runs", calls and not any(c["hf_token"] for c in calls))

    r = run(["bash", "p2/run_today.sh", "test"], {**pod, "FAKE_VLLM_CRASH_AFTER": "1"}, "a crash mid-scoring stops the test stage", expect="fail", cwd=home)
    partial = list(out.glob("*.partial"))
    check("the finished chunk survived the crash", len(partial) == 1 and len(json.loads(partial[0].read_text())) == 64)
    check("nothing is marked finished, and the stage is marked unfinished", not list(out.glob("*.out.json")) and (out / "test.running").exists()
          and "FAILED" in (home / "p2.log").read_text())
    (home / "fake.log").unlink()

    r = run(["bash", "p2/run_today.sh", "short"], pod, "short: check (already done), test, like, with no login", cwd=home)
    check("short: the crosscheck is not repeated", "already checked" in r.stdout)
    done = sorted(p.name for p in out.glob("*.out.json"))
    check("short: all eight test jobs finished", done == sorted(f"{n}.out.json" for n in p2lib.job_names("test")), str(done))
    calls = [json.loads(x) for x in (home / "fake.log").read_text().splitlines()]
    first = [c for c in calls if c["scoring"]][0]
    check("short: the crashed job resumed after its finished chunk", first["prompts"] == min(64, want["dpobest-B"][0] - 64), str(first["prompts"]))
    check("short: jobs ran with the backend the crosscheck chose", {c["backend"] for c in calls} == {(home / "brady-gpt/data/generations/7b/context-backend.txt").read_text().strip()})
    check("short: four like checks, and no marker left", len(list(out.glob("like_check_*.json"))) == 4 and not list(out.glob("*.running")) and (out / "test.done").exists())
    check("short: the log ends well", "short done" in (home / "p2.log").read_text())

    r = run(["bash", "p2/run_today.sh", "test"], pod, "running the test stage again runs nothing", cwd=home)
    check("and says each job is already done", r.stdout.count("already done") == 8)

    print("== pull.sh")
    mac = {**pod, "HOME": str(Path.home()), "P2_WORK": str(work)}
    r = run(["bash", P2 / "pull.sh", "user@pod", "22"], mac, "pull.sh brings the results back", cwd=sy)
    check("everything arrived, by checksum", "checksums match" in r.stdout and len(list((work / "out").glob("*.out.json"))) == 8
          and len(list((work / "out").glob("like_check_*.json"))) == 4, r.stdout[-200:])
    (out / "val.running").write_text("")
    r = run(["bash", P2 / "pull.sh", "user@pod", "22"], mac, cwd=sy)
    check("pull.sh says so when a stage is still running", "still running" in r.stdout and "checksums match" not in r.stdout)
    (out / "val.running").unlink()

    print("== the test set is opened once")
    r = run(build + ["--final", final], env, "rebuilding test jobs once outputs exist is refused", expect="fail")
    check("and says why", "opened once" in (r.stderr + r.stdout))
    other, final2 = sy / "work2", sy / "final2.json"
    final2.write_text(json.dumps({"prompt": "full", "temperature": 0.8, "like_bias": 0}))
    run([sys.executable, P2 / "build_jobs.py", "test", "--data", data, "--work", other, "--tokenizer", tiny, "--embedder", EMBEDDER, "--final", final2], env)
    send_jobs(other, home, "test")
    r = run(["bash", "p2/run_today.sh", "test"], pod, "the pod refuses a second, different test run", expect="fail", cwd=home)
    check("and says why", "opened once" in (r.stdout + r.stderr))
    send_jobs(work, home, "test")
    shutil.rmtree(other)

    print("== the numbers belong to their rows")
    model = common.load_model(name=str(tiny), attn="sdpa").eval()
    scores = json.loads((work / "out/test_score_dpobest-B.out.json").read_text())
    direct = ec.hf_means(model, [{"prompt": sj["unique_prompts"][p], "answer": sj["answers"][a]} for p, a in sj["items"]])
    gap = max(abs(x - y) for x, y in zip(scores, direct))
    check("each score is its own item's, through expanding, sorting and resuming", gap < 1e-3, f"largest gap {gap:.6f}")
    from voice_score import mean_logprobs

    spoken = [r for r in rows["val"] if r["source"] == "class_turn"]
    like = json.loads((work / "out/like_check_dpobest-B.json").read_text())
    want_loss = -sum(mean_logprobs(model, tok, [(r["prompt"], r["completion"][0]["content"]) for r in spoken])) / len(spoken)
    check("like check: its loss is the loss eval_compare.py would report", abs(like["mean_loss"] - want_loss) < 1e-3, f"{like['mean_loss']:.4f} vs {want_loss:.4f}")
    per = like["per_answer"]
    counted = [sum(t in p2lib.LIKE_IDS for t in tok(r["completion"][0]["content"] + tok.eos_token, add_special_tokens=False).input_ids) for r in spoken]
    check("like check: the actual count is the 'like' tokens in my answers", per["actual_like"] == counted and sum(counted) > 0)
    check("like check: expected counts are probabilities summed (0 < expected < tokens)", all(0 < e < n for e, n in zip(per["expected_like"], per["tokens"])))
    check("like check: one entry per spoken validation answer, by row index", per["row"] == [i for i, r in enumerate(rows["val"]) if r["source"] == "class_turn"])
    del model

    print("== analyze.py test and like")
    r = run([sys.executable, P2 / "analyze.py", "test", "--data", data, "--work", work], env, "analyze.py test runs")
    summary = json.loads((work / "results/test_summary.json").read_text())
    check("every model has a loss with and without the end token", all({"loss", "loss_without_eos", "mean_log_p_of_ending"} <= set(summary["models"][m]["window"]) for m in p2lib.MODELS))
    check("the planned comparisons are there", {"base window minus dpobest-B window", "base fewshot8 minus dpobest-B window", "base fewshot8 minus base window",
          "sft-B window minus dpobest-B window", "dpobest-A window minus dpobest-B window", "dpobest-B full minus dpobest-B window, spoken only"} <= set(summary["comparisons"]))
    c = summary["comparisons"]["sft-B window minus dpobest-B window"]["with_eos"]
    check("the same weights under two names differ by 0", abs(c["difference"]) < 1e-4 and max(map(abs, c["ci95"])) < 1e-4 and c["answers"] == R)
    check("voice AUC for the two B models and for A against the base", set(summary["voice_auc"]) == {"sft-B", "dpobest-B", "dpobest-A minus base"}
          and all(0 <= v["value"] <= 1 and v["n"] == [S, C] for v in summary["voice_auc"].values()), str(summary.get("voice_auc")))
    check("a detector AUC for each generating system", len(summary["detector_auc"]) == 6 and all(v is None or 0 <= v["value"] <= 1 for v in summary["detector_auc"].values()))
    check("perplexity beside each loss", all("perplexity" in summary["models"][m]["window"] for m in p2lib.MODELS))
    check("six generating systems", sorted(summary["generation"]) == sorted(["dpobest-B window", "dpobest-B final", "base window", "base fewshot8", "sft-B window", "dpobest-A window"]))
    blob = json.dumps(summary)
    check("the summary holds no text and no ids", "Professor" not in blob and "class_id" not in blob and all(r["completion"][0]["content"][:30] not in blob for r in row_of[:5]))
    check("answers for the rank page are written, privately", len(list((work / "results/rank").glob("*.jsonl"))) == 6)
    check("the like summary covers the four models", set(json.loads((work / "results/like_summary.json").read_text())) == set(p2lib.MODELS) and "expected / actual" in r.stdout)
    return work


def validation_stage(sy, tiny, tok, env, data, rows, work):
    print("== the validation stage (kept for later), through the stand-in")
    build = [sys.executable, P2 / "build_jobs.py", "val", "--data", data, "--work", work, "--tokenizer", tiny, "--embedder", EMBEDDER]
    run(build, env, "validation jobs build")
    S = sum(r["source"] == "class_turn" for r in rows["val"])
    P = sum(r["source"] == "class_turn" and "\nMy pre-class work: " in r["prompt"][0]["content"] for r in rows["val"])
    sj, sm = read_job(work, "val_score_dpobest-B")
    gj, gm = read_job(work, "val_gen_dpobest-B")
    cells = len(p2lib.GRID_TEMPERATURES) * len(p2lib.GRID_LIKE_BIAS)
    check(f"scoring: 4 variants x {S} answers + 2 x {P} with a PCW line", len(sj["items"]) == 4 * S + 2 * P == len(sm), str(len(sj["items"])))
    check(f"generation: 2 prompts x {cells} cells x {S} asks + the -100 check", len(gm) == 2 * cells * S + min(S, p2lib.CHECK_ASKS) == len(gj["requests"]["prompt"]))
    check("meta holds no text", meta_ok(sm) and meta_ok(gm))
    def together(order):
        seen, prev = set(), None
        for o in order:
            if o != prev and o in seen:
                return False
            seen.add(o)
            prev = o
        return True

    check("requests that share a prompt sit together (prefix cache)", all(
        together([p for p, m in zip(gj["requests"]["prompt"], gm) if m["variant"] == kind]) for kind in p2lib.GRID_PROMPTS))
    e = p2lib.expand(gj)
    check("the grid: every bias reaches vLLM as a map over the like ids", {tuple(sorted(b.items())) if b else None for b in e["logit_biases"]} ==
          {None} | {tuple(sorted((str(t), float(b)) for t in p2lib.LIKE_IDS)) for b in p2lib.GRID_LIKE_BIAS[1:] + (p2lib.CHECK_BIAS,)})
    no_pcw = [(sj["unique_prompts"][p], m) for (p, _), m in zip(sj["items"], sm) if m["variant"].endswith("_nopcw")]
    check("the _nopcw prompts have no PCW line, and only rows that had one get them", all(m["has_pcw"] and "My pre-class work" not in tok.decode(ids)
          for ids, m in no_pcw) and len(no_pcw) == 2 * P)

    fast = {**env, "FAKE_VLLM": "fast"}
    backend = sy / "backend.txt"
    backend.write_text("auto\n")
    models = sy / "models"
    models.mkdir(exist_ok=True)
    if not (models / "dpobest-B").exists():
        os.symlink(tiny, models / "dpobest-B")
    runner = [sys.executable, P2 / "run_jobs.py", "val", "--jobs", work / "jobs", "--out", work / "out", "--models", models,
              "--brady-gpt", BG, "--backend-file", backend]
    run(runner, fast, "validation jobs run")
    run([sys.executable, P2 / "analyze.py", "val", "--data", data, "--work", work, "--no-meaning"], env, "analyze.py val runs")
    report = json.loads((work / "results/val_summary.json").read_text())
    final = json.loads((work / "results/final_config.json").read_text())
    check("the -100 bias removed every 'like' (so the bias arrives)", report["bias_check"] == {"asks": min(S, p2lib.CHECK_ASKS), "like_per_1000_at_minus_100": 0, "bias_applied": True})
    grid = [g for g in report["generation"] if g["like_bias"] in p2lib.GRID_LIKE_BIAS]
    check("every grid cell is reported, and milder biases leave the stand-in's answers alone", len(grid) == 2 * cells and all(g["habits_per_1000"]["like"] > 0 for g in grid))
    check("a final configuration comes out of the rules, in the form the test stage reads",
          p2lib.validate_final(final) == report["final_config"] and final["prompt"] in p2lib.GRID_PROMPTS)
    check("PCW and retrieval comparisons are reported", {"full_nopcw minus full", "window_nopcw minus window", "full_retr2 minus full"} <= set(report["comparisons"])
          and report["comparisons"]["full_nopcw minus full"]["answers"] == P)
    r = run(build + ["--limit", "5"], env, "validation jobs rebuild (a smaller pass)")
    r = run(runner, fast, "the pod refuses changed validation jobs while outputs exist", expect="fail")
    check("and says how to start the stage again", "start this stage again" in (r.stdout + r.stderr))


def main():
    given = len(sys.argv) > 1
    sy = Path(sys.argv[1]) if given else Path(tempfile.mkdtemp())
    sy.mkdir(parents=True, exist_ok=True)
    data, tiny = sy / "data", sy / "tiny"
    print("== building fake data and a tiny OLMo 3")
    rows = {"train": fake_split(data, "train", 0, 8), "val": fake_split(data, "val", 100, 6), "test": fake_split(data, "test", 200, 6)}
    common.write_jsonl(data / "sft_classmates/test.jsonl", [
        {"prompt": [{"role": "user", "content": f"{common.TAG_CLASSMATE}\nClass in CS156 - fake {200 + n % 6}\n\nProfessor: What about {WORDS[n % 10]}?"}],
         "completion": [{"role": "assistant", "content": f"Their view number {n} is that the {WORDS[(n + 3) % 10]} matters most."}],
         "source": "class_turn", "speaker": "classmate", "class_id": 200 + n % 6, "los": []} for n in range(N_CLASSMATES + 7)])
    tok = tiny_model(tiny, BG / "checkpoints/7b/dpobest-B")
    unit_tests(tok)
    env = {**os.environ, "VLLM_PYTHON": sys.executable, "PYTHONPATH": str(BG / "pod/fake_vllm"), "TOKENIZERS_PARALLELISM": "false",
           "PYTORCH_ENABLE_MPS_FALLBACK": "1", "BRADY_GPT_DIR": str(BG)}
    work = short_run(sy, tiny, tok, env, data, rows)
    validation_stage(sy, tiny, tok, env, data, rows, work)
    print(f"\n{'ALL PASSED' if not FAILED else str(len(FAILED)) + ' FAILED: ' + '; '.join(FAILED)}  ({sy})")
    if not FAILED and not given:
        shutil.rmtree(sy, ignore_errors=True)
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
