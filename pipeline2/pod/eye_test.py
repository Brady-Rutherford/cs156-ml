"""On the MAC: draw the 30 "eye test" moments the notebook shows (Pipeline 2, 3 Dec 2026).

    cd ~/ai_lab/experiments/brady-gpt
    uv run --project ~/cs156-ml python ~/cs156-ml/pipeline2/pod/eye_test.py

Run after `analyze.py test`, which writes each system's generated answers to
pipeline2/private/pod/results/rank/ (class text, private). This picks 30 spoken TEST asks by a
seeded shuffle (seed 0), nothing by hand, and writes them with every system's answer and my
real answer to pipeline2/results/eye_test.json, which the notebook's viewer reads.

The rule (PREREG.md): an ask is replaced by the next one in the seeded order only if the text
that would be shown fails one of two checks:
  names    the privacy gate's own scan (names.py: roster names, short forms, called-on names)
           finds a definite hit in the question, my answer or any system's answer, or the CS156
           scanner (oncue.privacy, every roster of every class) flags a word that is not one of
           the most common English words;
  copying  a system's answer repeats a 12-word passage of a classmate's or a professor's speech
           that is not in its own prompt (eval_regurgitation.py's rule).
Test classes were never trained on, so nothing shown is training data. Classmates' replies are
given as a count, never as text. Runs in the CS156 environment (names.py needs it). Prints
counts only.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import p2lib

SYSTEMS = (("base", "base__window", "Pretrained only (base OLMo 3 7B)"),
           ("base_fewshot8", "base__fewshot8", "Pretrained + 8 of my past answers in the prompt"),
           ("sft_B", "sft-B__window", "Fine-tuned, before DPO (SFT-B)"),
           ("dpo_A", "dpobest-A__window", "Fine-tuned on my data only (DPO-A)"),
           ("dpo_B_window", "dpobest-B__window", "Brady-GPT (DPO-B), prompt as trained"),
           ("dpo_B_final", "dpobest-B__final", "Brady-GPT (DPO-B), whole class in the prompt"))
N, SEED = 30, 0
ENDING = "\n\nWhat do you say?"


def parts(content):
    """(course, session, question, number of classmates' replies) from a spoken-answer prompt."""
    head, _, _ = content.partition("\n\n")
    line = head.split("\n")[1] if "\n" in head else ""
    where = line.partition(" in ")[2] or line
    course, _, session = where.partition(" - ")
    k = content.find("\n\nProfessor: ")
    body = content[k + 2:] if k >= 0 else ""
    if body.endswith(ENDING):
        body = body[:-len(ENDING)]
    lines = [x for x in body.split("\n") if x.strip()]
    question = lines[0][len("Professor: "):] if lines else ""
    return course.strip(), session.strip(), question.strip(), max(0, len(lines) - 1)


def name_hits(text, nd, names):
    """Definite hits, by the privacy gate's rules for a prompt or an answer (privacy_check.py)."""
    n = 0
    for kind, term, start in nd.find(text):
        if not (kind == "name" and names.is_common_word_name(term) and names.is_ambiguous(text, start, start + len(term))):
            n += 1
    if names.nickname_re():
        n += sum(1 for _ in names.nickname_re().finditer(text))
    return n + len(list(names.unrostered_names(text)))


def roster_hits(texts, roster, ids, privacy, zipf):
    """The CS156 scanner's own check (oncue.privacy: every roster name of every class, and hashed
    ids) on the text that would be shown. It also flags plain words that happen to be on a roster
    ("An", "Are", "More"), so a hit is ignored only when it is one of the most common English words
    (Zipf frequency 5.5 or more); anything rarer counts, even if it may be an ordinary word."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "shown.txt"
        path.write_text("\n".join(texts))
        report = privacy.scan_report([path], roster, ids)
    return sum(1 for h in report.hits if h.kind != "name" or zipf(str(h.term).lower(), "en") < 5.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", type=Path, default=p2lib.WORK)
    ap.add_argument("--out", type=Path, default=p2lib.HERE.parent / "results" / "eye_test.json")
    ap.add_argument("--data", type=Path, help="Brady-GPT data folder (default: its data/)")
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--no-copy-check", action="store_true", help="skip the 12-word check (smoke tests only)")
    args = ap.parse_args()
    bg = p2lib.brady_gpt()
    import common
    import names

    rank = args.work / "results" / "rank"
    by_system = {}
    for key, stem, _ in SYSTEMS:
        path = rank / f"{stem}.jsonl"
        if not path.exists():
            sys.exit(f"no {path}: run analyze.py test first")
        by_system[key] = {r["id"]: r for r in common.read_jsonl(path) if r["source"] == "class_turn"}
    ids = sorted(set.intersection(*(set(v) for v in by_system.values())))
    if len(ids) < args.n:
        sys.exit(f"only {len(ids)} spoken asks have an answer from every system")
    order = ids[:]
    random.Random(SEED).shuffle(order)

    nd = names.needles()
    from oncue import config as oncue_config, privacy
    from wordfreq import zipf_frequency

    roster = privacy.load_roster(oncue_config.RAW_DIR)
    hashed = privacy.load_hashed_ids(oncue_config.TABLES_DIR)
    seen = None
    if not args.no_copy_check:
        import eval_regurgitation as er

        seen = er.others_windows(args.data or common.DATA)
    examples, dropped = [], {"names": 0, "copying": 0}
    for i in order:
        if len(examples) == args.n:
            break
        ref = by_system["dpo_B_window"][i]
        content = ref["prompt"][0]["content"]
        course, session, question, replies = parts(content)
        answers = {key: by_system[key][i]["samples"][0] for key, _, _ in SYSTEMS}
        shown = [question, ref["real"], *answers.values()]
        if any(name_hits(t, nd, names) for t in shown) or roster_hits(shown, roster, hashed, privacy, zipf_frequency):
            dropped["names"] += 1
            continue
        if seen is not None:
            copied = False
            for key, _, _ in SYSTEMS:
                own = er.windows("\n".join(m["content"] for m in by_system[key][i]["prompt"]))
                copied |= bool((er.windows(answers[key]) & seen) - own)
            if copied:
                dropped["copying"] += 1
                continue
        examples.append({"course": course, "session": session, "minute": None, "question": question, "replies": replies,
                         "mine": ref["real"], "answers": answers,
                         "cut_off": {key: not by_system[key][i]["finished"][0] for key, _, _ in SYSTEMS}})
    if len(examples) < args.n:
        sys.exit(f"only {len(examples)} asks passed the checks ({dropped})")
    rule = (f"{args.n} spoken asks from the test classes, drawn by a seeded shuffle (seed {SEED}) of the {len(ids)} asks every "
            f"system answered; none picked by hand. An ask was replaced by the next in that order only if a name scan "
            f"({dropped['names']} replaced) or the 12-word copying check ({dropped['copying']} replaced) failed on the text shown.")
    p2lib.save_json(args.out, {"rule": rule, "systems": [{"key": k, "label": label} for k, _, label in SYSTEMS],
                               "examples": examples}, indent=1, ensure_ascii=False)
    print(f"wrote {args.out}: {len(examples)} asks; replaced for names {dropped['names']}, for copying {dropped['copying']}; "
          f"Brady-GPT folder {bg.name}")


if __name__ == "__main__":
    main()
