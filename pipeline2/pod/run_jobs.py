"""On the POD: run the job files through vllm_sample.py, in order.

    cd ~/brady-gpt && uv run python ~/p2/run_jobs.py val     # or: test

For each job of the stage (jobs/<stage>.manifest.json): skip it if its output exists; point it at
~/models/<model>; pass the attention backend the crosscheck chose
(data/generations/7b/context-backend.txt, unless it says auto); let a scoring job save its
progress so a crash resumes; run vllm_sample.py in the vLLM environment ($VLLM_PYTHON, default
~/vllm-env/bin/python); check the result; then move it into place as out/<name>.out.json, whole
or not at all.

A stage's job files are pinned by checksum the first time it runs here. If the job files change
after that while outputs exist, it refuses: a different validation job would mix two runs, and a
different test job would be a second look at the test set. Standard library only.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import p2lib

HERE = Path(__file__).resolve().parent


def log(path, text):
    line = f"== {time.strftime('%H:%M:%S')} {text}"
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")


def write_expanded(job, extra, path):
    """The job vllm_sample.py reads, written with each distinct prompt encoded once (a grid job
    repeats every prompt a dozen times and would otherwise be built twice in memory here)."""
    run = p2lib.expand(job)
    key = "score" if job["kind"] == "score" else "prompts"
    rest = {k: v for k, v in run.items() if k != key} | extra
    enc = [json.dumps(p) for p in job["unique_prompts"]]
    with open(path, "w") as f:
        f.write(json.dumps(rest)[:-1] + f', "{key}": [')
        if key == "score":
            answers = [json.dumps(a) for a in job["answers"]]
            f.write(",".join(f'{{"prompt": {enc[p]}, "answer": {answers[a]}}}' for p, a in job["items"]))
        else:
            f.write(",".join(enc[i] for i in job["requests"]["prompt"]))
        f.write("]}")


def check(job, result):
    n = p2lib.n_items(job)
    if not isinstance(result, list) or len(result) != n:
        return f"{len(result) if isinstance(result, list) else 'no'} results for {n} items"
    if job["kind"] == "score":
        bad = sum(not (isinstance(x, (int, float)) and math.isfinite(x)) for x in result)
        return f"{bad} answers scored NaN or infinite" if bad else None
    bad = sum(not (isinstance(r, list) and len(r) == 1 and isinstance(r[0][0], str)) for r in result)
    return f"{bad} requests came back without exactly one answer" if bad else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["val", "test"])
    ap.add_argument("--jobs", type=Path, default=HERE / "jobs")
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--models", type=Path, default=Path.home() / "models")
    ap.add_argument("--brady-gpt", type=Path, help="default: $BRADY_GPT_DIR, the current folder, ~/brady-gpt")
    ap.add_argument("--backend-file", type=Path, help="default: data/generations/7b/context-backend.txt there")
    ap.add_argument("--only", help="run just this job")
    args = ap.parse_args()
    bg = p2lib.brady_gpt(args.brady_gpt)
    args.out.mkdir(parents=True, exist_ok=True)
    logfile = args.out / "run.log"
    manifest_path = args.jobs / f"{args.stage}.manifest.json"
    if not manifest_path.exists():
        sys.exit(f"no {manifest_path}: build the jobs on the Mac (build_jobs.py {args.stage}) and push them")
    manifest = json.loads(manifest_path.read_text())
    names = list(manifest["jobs"])
    for name in names:
        path = p2lib.job_path(args.jobs, name)
        if not path.exists() or p2lib.sha256(path) != manifest["jobs"][name]["sha256"]:
            sys.exit(f"{path.name} is missing or does not match the manifest (a partial copy?): push the jobs again")
    pin = {name: manifest["jobs"][name]["sha256"] for name in names}
    started = args.out / f"{args.stage}.started.json"
    if started.exists() and json.loads(started.read_text()) != pin:
        have = sorted(p.name for p in args.out.glob(f"{args.stage}_*.out.json"))
        sys.exit(f"the {args.stage} job files changed since this stage first ran here"
                 + (f", and outputs exist ({', '.join(have)})" if have else "") + ". "
                 + ("The test set is opened once: not running a second test." if args.stage == "test" else
                    f"Remove {args.out}/{args.stage}* (outputs and {started.name}) to start this stage again."))
    p2lib.save_json(started, pin)

    backend_file = args.backend_file or bg / "data/generations/7b/context-backend.txt"
    backend = backend_file.read_text().strip() if backend_file.exists() else "auto"
    python = os.environ.get("VLLM_PYTHON", str(Path.home() / "vllm-env/bin/python"))
    ran = 0
    for name in names:
        if args.only and name != args.only:
            continue
        out = args.out / f"{name}.out.json"
        if out.exists():
            log(logfile, f"{name}: already done, skipped")
            continue
        job = p2lib.load_job(p2lib.job_path(args.jobs, name))
        model = args.models / job["model"]
        if not (model / "config.json").exists():
            sys.exit(f"no model at {model}: run_today.sh val downloads the four models")
        extra = {"adapter": str(model.resolve())}
        if backend != "auto":
            extra["attention_backend"] = backend
        if job["kind"] == "score":
            extra["progress"] = str(args.out / f"{name}.partial")
        tmp_job, tmp_out = args.out / f"{name}.job.tmp.json", args.out / f"{name}.result.tmp.json"
        write_expanded(job, extra, tmp_job)
        log(logfile, f"{name}: {p2lib.n_items(job):,} items on {job['model']} (backend {backend})")
        tmp_out.unlink(missing_ok=True)  # never mistake an earlier attempt's file for this one's
        t0 = time.time()
        code = subprocess.run([python, str(bg / "vllm_sample.py"), str(tmp_job), str(tmp_out)], cwd=bg).returncode
        result = None
        if tmp_out.exists():
            try:
                result = json.loads(tmp_out.read_text())
            except ValueError:
                result = None
        # vLLM 0.32 can abort while shutting down ("terminate called without an active exception",
        # exit -6) after vllm_sample.py has written every result. The result file is only written
        # once all items are done, so a whole, valid file means the work finished: keep it and say so.
        if code and (result is None or check(job, result)):
            log(logfile, f"{name}: FAILED (exit {code}) after {time.time() - t0:.0f} s. Run again: finished work is kept.")
            sys.exit(code)
        if code:
            log(logfile, f"{name}: vLLM exited with {code} while shutting down, after writing a complete result; kept")
        problem = check(job, result)
        if problem:
            log(logfile, f"{name}: FAILED, {problem}. Nothing was saved as finished.")
            for p in (tmp_out, args.out / f"{name}.partial"):
                p.unlink(missing_ok=True)
            sys.exit(1)
        os.replace(tmp_out, out)
        for p in (tmp_job, args.out / f"{name}.partial"):
            p.unlink(missing_ok=True)
        ran += 1
        log(logfile, f"{name}: done in {time.time() - t0:.0f} s")
    left = [n for n in names if not (args.out / f"{n}.out.json").exists()]
    if not left:
        (args.out / f"{args.stage}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    log(logfile, f"{args.stage}: {ran} jobs run now, {len(names) - len(left)} of {len(names)} done"
        + ("" if left else f". Next, on the Mac: bash pull.sh, then analyze.py {args.stage}"))


if __name__ == "__main__":
    main()
