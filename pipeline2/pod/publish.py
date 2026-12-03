"""On the MAC: copy the pod run's aggregate results into pipeline2/results/, in the shape the
notebook reads (results/SCHEMA.md).

    python3 ~/cs156-ml/pipeline2/pod/publish.py

Reads pipeline2/private/pod/results/{test_summary.json, like_summary.json} (written by analyze.py)
and writes pipeline2/results/{test_scores.json, like_check.json}. Aggregates only: it refuses to
write anything that holds a prompt, an answer or a class id. Standard library only.
"""

import json
import sys
from pathlib import Path

import p2lib

RESULTS = p2lib.HERE.parent / "results"
# analyze.py's "<model> <variant>" -> the notebook's system keys
SYSTEM = {"base window": "base", "base fewshot8": "base_fewshot8", "sft-B window": "sft_B", "dpobest-A window": "dpo_A",
          "dpobest-B window": "dpo_B_window", "dpobest-B final": "dpo_B_final"}
VOICE = {"dpobest-B": ("dpo_B_window", "tag contrast"), "sft-B": ("sft_B", "tag contrast"),
         "dpobest-A minus base": ("dpo_A", "trained minus base")}
WINS = {"base window minus dpobest-B window": "base", "base fewshot8 minus dpobest-B window": "base_fewshot8",
        "sft-B window minus dpobest-B window": "sft_B", "dpobest-A window minus dpobest-B window": "dpo_A",
        "dpobest-B full minus dpobest-B window, spoken only": "dpo_B_final"}
# final_config has a "prompt" setting ("full"); what must never appear is a prompt's text (a list of messages)
FORBIDDEN = ('"prompt": [', '"content"', '"class_id"', '"real"', '"samples"', "Professor:", "Answer as:")


def measure(v, **more):
    """analyze.py's {"value", "ci95", "n": [mine, theirs]} -> the notebook's M."""
    if not v:
        return None
    n = v.get("n")
    out = {"value": v["value"], **({"ci95": v["ci95"]} if v.get("ci95") else {}),
           **({"n": n[0], "n_other": n[1]} if isinstance(n, list) else ({"n": n} if n is not None else {})), **more}
    return out


def share(v):
    return v and {"value": v["share_called_me"], "n": v["n"], "mean_p_me": v["mean_p_me"]}


def main():
    src = p2lib.WORK / "results"
    test_path, like_path = src / "test_summary.json", src / "like_summary.json"
    if not test_path.exists():
        sys.exit(f"no {test_path}: run analyze.py test first")
    t = json.loads(test_path.read_text())
    out = {k: v for k, v in t.items() if k not in ("voice_auc", "detector_auc", "sounds_like_me")}

    out["win_rate"] = {}
    for name, system in WINS.items():
        c = (t["comparisons"].get(name) or {}).get("with_eos")
        if c:  # a minus b: "a better" is this system predicting my answer better than Brady-GPT as trained
            out["win_rate"][system] = {"value": c["a_better_on_share"], "n": c["answers"], "against": "dpo_B_window"}
    out["voice_auc"] = {VOICE[k][0]: measure(v, method=VOICE[k][1]) for k, v in (t.get("voice_auc") or {}).items() if v and k in VOICE}
    out["detector_auc"] = {SYSTEM.get(k, k): measure(v) for k, v in (t.get("detector_auc") or {}).items() if v}
    s = t.get("sounds_like_me") or {}
    if s:
        out["sounds_like_me"] = {
            "classifier_auc": measure(s.get("validity_auc_on_real_test_answers")),
            "mine": share(s.get("my_real_test_answers")), "classmates": share(s.get("classmates_real_test_answers")),
            "trained_on": s.get("trained_on"),
            "systems": {SYSTEM.get(k, k): share(v) for k, v in (s.get("systems") or {}).items()}}

    blob = json.dumps(out)
    bad = [w for w in FORBIDDEN if w in blob]
    if bad:
        sys.exit(f"not writing test_scores.json: it would hold {bad}")
    p2lib.save_json(RESULTS / "test_scores.json", out, indent=1)
    print(f"wrote {RESULTS / 'test_scores.json'}: {len(out['models'])} models, {len(out['comparisons'])} comparisons, "
          f"{len(out['generation'])} generating systems; voice AUC for {sorted(out['voice_auc'])}; "
          f"detector AUC for {len(out['detector_auc'])}; win rates for {sorted(out['win_rate'])}")
    if like_path.exists():
        like = json.loads(like_path.read_text())
        if any(w in json.dumps(like) for w in FORBIDDEN):
            sys.exit("not writing like_check.json: it would hold text or ids")
        p2lib.save_json(RESULTS / "like_check.json", like, indent=1)
        print(f"wrote {RESULTS / 'like_check.json'}: {sorted(like)}")
    else:
        print("no like_summary.json yet: like_check.json not written")


if __name__ == "__main__":
    main()
