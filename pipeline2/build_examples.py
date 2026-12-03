"""Pick the real examples the notebook shows, by a fixed rule, and check them before they are public.

    ../.venv/bin/python build_examples.py                 # writes results/examples.json
    ../.venv/bin/python build_examples.py --add "Base model (pretrained only)" FILE.jsonl
                                                          # checks more answers to the same asks
                                                          # and writes results/examples_extra.json

The rule (nothing is picked by hand):
  1. Only validation classes: never trained on, and not the test split.
  2. Only my spoken answers of 30 to 80 words that both models answered.
  3. The eligible asks are shuffled with a fixed seed and taken in that order.
  4. Asks are dropped, and the next one taken, if any text that would be shown fails
     - the name scan (the same needles as brady-gpt/privacy_check.py: roster names, short forms,
       called-on names, hashed ids), or
     - the copying check on the model answers (brady-gpt/eval_regurgitation.py's rule: any
       12-word run of a classmate's or a professor's words, from any class; stricter than the
       gate, a passage quoted from the answer's own prompt also drops the example).

Shown per example: course and session title, the professor's question (masked, as stored), how
many turns came between the question and my answer (a count, never the words), my real answer,
and each model's sampled answer. No ids are written to results/.

Nothing here prints example text. The private file private/examples_source.json keeps the ask
ids, so more systems can answer the same asks later.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
BG = Path(os.environ.get("BRADY_GPT_DIR", "~/ai_lab/experiments/brady-gpt")).expanduser()
sys.path.insert(0, str(BG))

import common  # noqa: E402
import eval_regurgitation as er  # noqa: E402
from names import is_ambiguous, is_common_word_name, needles, nickname_re, unrostered_names  # noqa: E402

SEED, N, MIN_WORDS, MAX_WORDS, LOOK = 156, 5, 30, 80, 60
GEN = BG / "data/generations/7b"
SYSTEMS = {"Brady-GPT (variant B, SFT + DPO)": GEN / "B-val-dpobest-plain.jsonl",
           "SFT only (variant B)": GEN / "B-val-plain.jsonl"}
SAMPLING = "one sampled answer per ask, temperature 0.8, top-p 0.95, up to 256 new tokens, the prompt as trained"
SPLIT = HERE.parent / "pipeline1/data/03_split/split.csv"
ASK_WORDS = 150  # prepare_data.py keeps the last 150 words of the professor's turn


def name_hits(nd, text, header=False):
    """(definite, ambiguous) hits, sorted the way privacy_check.py sorts them."""
    definite = ambiguous = 0
    for kind, term, start in nd.find(text):
        word = kind == "name" and is_common_word_name(term)
        if word and (header or is_ambiguous(text, start, start + len(term))):
            ambiguous += 1
        else:
            definite += 1
    if not header:
        if nickname_re():
            definite += sum(1 for _ in nickname_re().finditer(text))
        definite += len(unrostered_names(text))
    return definite, ambiguous


def parse(content):
    """Course and session title, the professor's question, and counts of the turns after it."""
    head = content.split("\n\n")[0].split("\n")
    assert head[0] == common.TAG_ME and head[1].startswith("Class discussion in "), "unexpected prompt header"
    k = content.find("\n\nProfessor: ")
    main, sep, _ = content[k + 2:].rpartition("\n\nWhat do you say?")
    assert k >= 0 and sep, "unexpected prompt body"
    lines = main.split("\n")
    question = lines[0][len("Professor: "):]
    after = [ln for ln in lines[1:] if ln.strip()]
    return {"course_and_session": head[1][len("Class discussion in "):],
            "question": question, "question_is_the_end_of_a_longer_turn": len(question.split()) >= ASK_WORDS,
            "turns_between": {"classmates": sum(ln.startswith(("Student ", "Speaker:")) for ln in after),
                              "professor": sum(ln.startswith("Professor:") for ln in after),
                              "mine": sum(ln.startswith(f"{common.ME}:") for ln in after)}}


def copied(answers):
    """Which of `answers` ({key: text}) contain a 12-word run of someone else's speech. One pass
    over the masked class documents, looking only for the answers' own windows (small memory)."""
    want = {}
    for key, text in answers.items():
        for w in er.windows(text):
            want.setdefault(w, set()).add(key)
    hit = set()
    for path in sorted((common.DATA / "transcripts").glob("*.parquet")):
        for doc in pd.read_parquet(path)["text"]:
            for line in doc.split("\n"):
                m = er.SPEAKER.match(line)
                if m:
                    for w in er.windows(m.group(2)) & want.keys():
                        hit |= want[w]
    return hit


def load_rows(path):
    return {r["id"]: r for r in common.read_jsonl(path) if r["source"] == "class_turn"}


def build():
    gens = {name: load_rows(path) for name, path in SYSTEMS.items()}
    first = next(iter(gens.values()))
    split = pd.read_csv(SPLIT).set_index("class_id")["split"]
    ids = sorted(set.intersection(*(set(g) for g in gens.values())))
    assert all(split[first[i]["class_id"]] == "validation" for i in ids), "an ask is not from a validation class"
    eligible = [i for i in ids if MIN_WORDS <= len(first[i]["real"].split()) <= MAX_WORDS]
    random.Random(SEED).shuffle(eligible)
    looked = eligible[:LOOK]
    hits = copied({(i, name): gens[name][i]["samples"][0] for i in looked for name in gens})
    nd, kept, source = needles(), [], []
    dropped = {"name scan": 0, "copying check": 0}
    ambiguous_kept = examined = 0
    for i in looked:
        if len(kept) == N:
            break
        examined += 1
        row = first[i]
        shown = parse(row["prompt"][0]["content"])
        answers = {name: gens[name][i]["samples"][0].strip() for name in gens}
        texts = [(shown["course_and_session"], True), (shown["question"], False), (row["real"], False)]
        texts += [(a, False) for a in answers.values()]
        scans = [name_hits(nd, t, header=h) for t, h in texts]
        if any(d for d, _ in scans):
            dropped["name scan"] += 1
            continue
        if any((i, name) in hits for name in gens):
            dropped["copying check"] += 1
            continue
        ambiguous_kept += sum(a for _, a in scans)
        kept.append({**shown, "my_answer": row["real"].strip(),
                     "answers": {name: {"text": answers[name], "ended_on_its_own": bool(gens[name][i]["finished"][0])}
                                 for name in gens}})
        source.append({"id": i, "class_id": int(row["class_id"])})
    assert len(kept) == N, f"only {len(kept)} examples passed among the first {LOOK}"
    # How alike the two models' answers are over every shared ask (they were sampled with one seed).
    names_ = list(gens)
    pairs = [(gens[names_[0]][i]["samples"][0].strip(), gens[names_[1]][i]["samples"][0].strip()) for i in ids]
    lead = sorted(next((k for k, (x, y) in enumerate(zip(a.split(), b.split())) if x != y),
                       min(len(a.split()), len(b.split()))) for a, b in pairs)
    alike = {"shared_asks": len(ids), "identical_share": sum(a == b for a, b in pairs) / len(ids),
             "median_shared_leading_words": lead[len(lead) // 2]}
    out = {"rule": f"validation classes only; my spoken answers of {MIN_WORDS}-{MAX_WORDS} words that both models "
                   f"answered; shuffled with seed {SEED} and taken in order; an ask is dropped if any shown text "
                   "fails the name scan or a model answer fails the copying check",
           "eligible_asks": len(eligible), "examined": examined, "dropped": dropped,
           "ambiguous_name_words_in_kept_examples": ambiguous_kept,
           "name_scan": "brady-gpt/names.py needles, as privacy_check.py applies them",
           "copying_check": "any 12-word run of a classmate's or a professor's words, from any class "
                            "(brady-gpt/eval_regurgitation.py's windows)",
           "sampling": SAMPLING, "the_two_models_answers": alike, "examples": kept}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/examples.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    (HERE / "private").mkdir(exist_ok=True)
    (HERE / "private/examples_source.json").write_text(json.dumps(source, indent=1) + "\n")
    print(f"examples: {len(eligible)} eligible asks, {examined} examined, dropped {dropped}, kept {len(kept)}; "
          f"ambiguous name-words in kept text: {ambiguous_kept}")
    print("wrote results/examples.json (public) and private/examples_source.json (ask ids)")


def add(label, path):
    """Answers by another system to the same asks: checked the same way, then written to
    results/examples_extra.json ({"answers": [per example, {label: {...}} or {}]})."""
    source = json.loads((HERE / "private/examples_source.json").read_text())
    rows = {r["id"]: r for r in common.read_jsonl(path)}
    answers = {s["id"]: rows[s["id"]]["samples"][0].strip() for s in source if s["id"] in rows}
    hits, nd = copied(answers), needles()
    extra_path = HERE / "results/examples_extra.json"
    extra = json.loads(extra_path.read_text()) if extra_path.exists() else {"answers": [{} for _ in source]}
    kept = failed = 0
    for k, s in enumerate(source):
        text = answers.get(s["id"])
        if text is None:
            continue
        if name_hits(nd, text)[0] or s["id"] in hits:
            failed += 1
            extra["answers"][k].pop(label, None)
            continue
        fin = rows[s["id"]].get("finished", [True])[0]
        extra["answers"][k][label] = {"text": text, "ended_on_its_own": bool(fin)}
        kept += 1
    extra_path.write_text(json.dumps(extra, indent=1, ensure_ascii=False) + "\n")
    print(f"{label}: {kept} answers added, {failed} failed a check and were left out; wrote {extra_path.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", nargs=2, metavar=("LABEL", "GENERATIONS_JSONL"))
    args = ap.parse_args()
    add(args.add[0], Path(args.add[1])) if args.add else build()
