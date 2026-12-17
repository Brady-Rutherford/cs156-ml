"""The finished debate, tested with instruments trained or fixed on REAL data only: whose words, whose voice, line by line."""
import json, sys, os, re, glob
from pathlib import Path
import numpy as np
sys.path.insert(0, "."); from watson import analyze as AN, wglib
from sklearn.metrics import roc_auc_score
test, train = AN.local_rows(Path(os.path.expanduser("~/ai_lab/experiments/brady-gpt")), Path("private/data/watson"))
A = AN.answer
def clean(t): return re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", " ", re.sub(r"\bBrady\b|\bhey,? man\b", " ", t, flags=re.I))).strip()      # the forced catch-phrase and my name would give it away
Xtr = [clean(A(r)) for p in ("brady", "watson") for r in train[p]]; ytr = np.r_[np.ones(len(train["brady"])), np.zeros(len(train["watson"]))]
bt = [A(r) for r in test["brady"].values() if r["source"] == "class_turn"]; wt = [A(r) for r in test["watson"].values()]
out = {"trained_on_real_turns": {"brady": len(train["brady"]), "watson": len(train["watson"])}, "real_test_turns": {"brady": len(bt), "watson": len(wt)}}
rd = lambda f: [json.loads(l) for l in open(f)]
D = Path("private/runs/watson/out/debate")
sets = {"debate_in_the_video": rd("private/voices/scripts/debate_C_hybrid.jsonl"),
        "all_16_natural_debates": [r for d in ("natural", "natural8") for f in sorted(glob.glob(str(D / d / "brady_b-vs-watson/cand_seed*.jsonl"))) for r in rd(f)],
        # the first debate run (one topic, 8 turns of at most 45 words): the same settings with our models and with the pretrained one
        "early_debates_our_models": rd(D / "brady_b-vs-watson/debates.jsonl"),
        "pretrained_control_debates": rd(D / "base-vs-base/debates.jsonl")}
for name, make in (("logistic_char_ngrams", AN.text_classifier), ("naive_bayes_words", AN.naive_bayes)):
    c = make().fit(Xtr, ytr); s = lambda X: c.predict_proba([clean(x) for x in X])[:, 1]
    sr = s(bt + wt); y = np.r_[np.ones(len(bt)), np.zeros(len(wt))]; res = {"real_test": {"auc": float(roc_auc_score(y, sr)), "accuracy": float(((sr > .5) == y).mean())}}
    for k, rows in sets.items():
        y = np.array([r["speaker"] == "brady" for r in rows], float); p = s([r["text"] for r in rows])
        ok = (p > .5) == y; res[k] = {"turns": len(rows), "auc": float(roc_auc_score(y, p)), "right": int(ok.sum()), "accuracy": float(ok.mean()), "accuracy_brady": float(ok[y == 1].mean()), "accuracy_watson": float(ok[y == 0].mean())}
    out[name] = res
# ---- the voices of the 34 lines
src = open("voices/cross_person.py").read(); exec(src[:src.index("def score(")].replace('print("index keys:"', 'None and print("index keys:"'))
def sc(p): e = emb(p); return {q: float(np.mean([e @ v for v in E[q].values()])) for q in E}
L = sorted(glob.glob("private/voices/pod/out/speak/debate_C_hybrid/AIGEN_line_*.wav")); V = [(("brady" if "_brady" in f else "watson"), sc(f)) for f in L]
out["voice_of_each_line"] = {"lines": len(V), "right": int(sum((v["brady"] > v["watson"]) == (p == "brady") for p, v in V)), **{f"{p}_lines_to_{q}": float(np.mean([v[q] for pp, v in V if pp == p])) for p in ("brady", "watson") for q in ("brady", "watson")}}
json.dump(out, open("private/runs/watson/out/video_test.json", "w"), indent=1); print(json.dumps(out, indent=0))
