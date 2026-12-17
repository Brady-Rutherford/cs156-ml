"""Collect the Final Pipeline's results into results/, the only folder the notebook and the paper read.

    ../.venv/bin/python build_results.py        # from pipeline3/, on the Mac (reads private/)

Everything written here is an aggregate, a measurement of generated text or audio, or generated
text with no class content: no transcripts, no names of classmates, no faces, no voices.
"""
from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
P, OUT = HERE / "private", HERE / "results"
J = lambda f: json.loads((P / f).read_text())
JL = lambda f: [json.loads(x) for x in (P / f).read_text().splitlines() if x.strip()]


def save(name, obj):
    f = OUT / name
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(f, index=False)
    else:
        f.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
    print(f"{name:28} {f.stat().st_size / 1000:7.1f} kB")


def hand_token():
    e, f = J("runs/fold0/evaluation.json"), J("runs/fold0_frozen/vs_finetuned.json")
    rows = [("Random ranking", "base rate", e["random_AP_w"], None, None)]
    for k, name, kind in (("gbt", "Trees", "Pipeline 1"), ("tcn", "TCN", "Pipeline 1"), ("mlp", "Content MLP", "Pipeline 1"),
                          ("mlp_tcn_lr", "MLP + TCN (Pipeline 1's final)", "Pipeline 1")):
        m = e["models"][k]
        rows.append((name, kind, m["AP_w"], *m["AP_w_ci"]))
    rows.append(("7B frozen + hand token", "untrained 7B", f["frozen"]["ap_w"], f["frozen"]["low"], f["frozen"]["high"]))
    for k, name in (("now", "7B fine-tuned, next-word ✋"), ("hand", "7B fine-tuned + hand token"), ("hand+p1", "Hand token + Pipeline 1")):
        m = e["models"][k]
        rows.append((name, "this pipeline", m["AP_w"], *m["AP_w_ci"]))
    save("hand_models.csv", pd.DataFrame(rows, columns=["model", "group", "ap", "low", "high"]))
    sw = pd.read_csv(P / "runs/fold0/threshold_sweep.csv")
    sw.columns = ["flag_top_pct", "model", "pct_flagged", "warnings_per_class", "pct_right", "raises_warned", "of", "pct_raises_warned"]
    save("hand_sweep.csv", sw)
    log = JL("runs/fold0/log.jsonl")
    save("hand_log.csv", pd.DataFrame([{"step": r["eval"], "val_ap_hand": r["val_ap_w_hand"], "val_ap_marker": r["val_ap_w_now"]} for r in log if "eval" in r]))
    from figures import results as R
    ap = R.hand_ap("fold0")
    cfg = J("runs/fold0/config.json")
    d = e["models"]["hand+p1"]["final_minus_this_AP_w"]               # combination: logistic regression cross-fitted by class
    save("hand_token.json", {"classes": e["sessions"], "moments": e["moments"], "positives": e["positives"], "train_classes": cfg["n_train_classes"],
                             "val_classes": cfg["n_val_classes"], "trained_numbers": cfg["trainable"], "lora_numbers": cfg["trainable_lora"],
                             "loss_weights": cfg["loss"], "steps": cfg["total_steps"], "minus_pipeline1": ap["hand"]["minus_ref"],
                             "minus_frozen": f["fine-tuned"]["minus_ref"],
                             "both_minus_pipeline1": {"mean": -d[0], "low": -d[2], "high": -d[1], "share_above_0": 1 - e["models"]["hand+p1"]["final_better_in"]}})


def voices():
    fr = []
    for f in ("scores", "scores_ft_r1", "scores_ft_r2", "scores_ft_watson_r1"):
        fr.append(pd.DataFrame(JL(f"voices/pod/out/checks/{f}.jsonl")))
    d = pd.concat(fr)
    d = d[~d.duplicated(["model", "task", "person", "file"])].rename(columns={"wavlm_large_sv.sim_heldout": "own", "wavlm_large_sv.sim_other": "other"})
    pick = [("Real recordings", "real", "heldout", None), ("Base model, cloning from a clip", "voxcpm2-ft-r1-s000000@accent+long", "accent", "brady"),
            ("Base model, cloning from a clip", "voxcpm2-ft-watson-r1-s000000@heyman", "accent", "watson"),
            ("Fine-tuned (step 650)", "voxcpm2-ft-r2-s000650@accent+long", "accent", "brady"),
            ("Fine-tuned (step 650)", "voxcpm2-ft-watson-r1-s000650@heyman", "accent", "watson"),
            ("Second base model (Qwen3-TTS)", "qwen3tts", "listen", None),
            ("Base model, long clip", "voxcpm2-ft-watson-r1-s000000@long", "accent", "watson"), ("Fine-tuned, long clip", "voxcpm2-ft-watson-r1-s000650@long", "accent", "watson"), ("Base model, long clip", "voxcpm2@long", "accent", "brady")]
    rows = []
    for name, m, task, who in pick:
        for p in ("brady", "watson"):
            if who and who != p:
                continue
            g = d[(d.model == m) & (d.task == task) & (d.person == p)]
            q = "watson" if p == "brady" else "brady"
            rows.append({"voice": name, "person": p, "clips": len(g), f"sim_{p}": g["own"].mean(), f"sim_{q}": g["other"].mean(), "wer": g["wer"].mean()})
    save("voice_cross.csv", pd.DataFrame(rows))
    x = pd.read_csv(P / "voices/pod/out/checks/xvector_cross.csv")
    x["person"] = x.voice.str.split("_").str[-1]
    x["kind"] = x.voice.str.replace(r"_(brady|watson)$", "", regex=True)
    save("voice_noref.csv", x.groupby(["kind", "person"]).agg(clips=("item", "size"), to_brady=("brady", "mean"), to_watson=("watson", "mean"),
                                                             nearest_is_brady=("closer_to", lambda s: (s == "brady").mean())).reset_index())
    cur = []
    for p, run in (("brady", "r1"), ("watson", "r1")):
        c = pd.read_csv(P / f"voices/pod/runs/ft/{p}/{run}/results.csv")
        c = c[c.ref == ("accent+long" if p == "brady" else "heyman")]
        cur.append(pd.DataFrame({"person": p, "step": c.step, "val_loss": c.val_loss, "sim_own": c.sim_heldout}))
    save("voice_curve.csv", pd.concat(cur))
    b, w, r2 = J("voices/ft/brady/summary.json"), J("voices/ft/watson/summary.json"), J("voices/pod/runs/ft/brady/r2/prepared.json")
    save("voice_data.json", {"brady": {"train_minutes": r2["train_min"], "clips": r2["train_clips"], "own_extra_recordings": r2["extra_clips_in_train"], "classes": b["by_split"]["train"]["classes"]},
                             "watson": {"train_minutes": w["by_split"]["train"]["minutes"], "clips": w["by_split"]["train"]["clips"], "classes": w["by_split"]["train"]["classes"]},
                             "lora_numbers_each": 18087936, "model_numbers": 2290004544, "rank": 32, "alpha": 32, "learning_rate": 1e-4, "step_used": 650})


def faces():
    A = P / "faces/ae_out"
    r = []
    for px, f in ((48, "eval"), (96, "eval_stage")):
        t = pd.read_csv(A / f / "recon_table.csv")
        t = t[t.person == "all"]
        r.append(t.assign(pixels=px)[["pixels", "model", "k", "n", "psnr", "ssim", "sharp"]])
    lat = pd.read_csv(A / "latent_eval/table.csv")
    lat = lat[(lat.split == "test") & (lat.display == 96) & (lat.person == "all")]
    lat = lat[lat.model.str.startswith("lpca_joint") | lat.model.str.startswith("lae_joint") | (lat.model == "vae")]
    lat["k"] = lat.model.str.extract(r"_k(\d+)$")[0].fillna(0).astype(int)
    lat["model"] = lat.model.str.replace(r"_joint_k\d+$", "", regex=True).map({"lpca": "pretrained latent + PCA", "lae": "pretrained latent + network", "vae": "pretrained autoencoder alone"})
    save("faces_ladder.csv", pd.concat(r + [lat.assign(pixels=96)[["pixels", "model", "k", "n", "psnr", "ssim", "sharp"]]]))
    c = J("faces/ae_out/cross_person.json")
    save("faces_cross.json", c)


def debates():
    v = J("runs/watson/out/video_test.json")
    save("video_test.json", v)
    pt = J("runs/watson/out/debate/pilot/pilot_table.json")
    save("debate_pilot.json", pt)
    rows = JL("voices/scripts/debate_C_hybrid.jsonl")
    from watson import wgformat as F
    segs = [tomllib.loads((P / f"debate/{n}.toml").read_text()) for n in ("1_stochastic_wizards", "2_best_model", "3_perfect_day")]
    i = 23                                                         # my last turn on the second topic
    s2 = segs[1]["session"]
    meta = json.loads((P / "talk/video/AIGEN_debate_final.json").read_text())
    save("debate_example.json", {
        "note": "Every word below was written by the two models or by me for the invented session; no class text.",
        "session": {"title": s2["title"], "activity": s2["activity"], "study_guide": s2["study_guide"]},
        "turns": [{"line": k, "speaker": rows[k]["speaker"], "text": rows[k]["text"]} for k in range(19, 24)],
        "candidates_for_line_23": [{k: c.get(k) for k in ("words", "engage", "problem", "chosen")} for c in rows[i]["candidates"]]})
    tr = [r for r in rows]
    save("video.json", {"seconds": meta["total_s"], "lines": len(rows), "words": sum(len(r["text"].split()) for r in rows),
                        "words_by": {p: sum(len(r["text"].split()) for r in rows if r["speaker"] == p) for p in ("brady", "watson")},
                        "topics": len({r["segment"] for r in rows}), "ended_naturally": sum(bool(r.get("ended_naturally")) for r in rows),
                        "replies_sampled": sum(int(r["attempts"]) for r in rows), "hand_raises_shown": len(meta["hands"]),
                        "hand_raises_model_wanted": sum(bool(t.get("raise_model")) for t in J("runs/live/C_hybrid/hand_top2.json")["turns"]),
                        "professor_turns": sum(r["speaker"] == "watson" for r in rows),
                        "hands_at_s": [h["t"] for h in meta["hands"]],
                        "timeline": [{"speaker": l["speaker"], "start_s": l["start_s"], "end_s": l["end_s"], "topic": rows[l["i"]]["segment"]} for l in meta["lines"]]})


def who_said_it():
    d = pd.read_csv(OUT / "who_said_it.csv")
    g = lambda test, comp: d[(d.test == test) & (d.comparison == comp)].iloc[0]
    L = "likelihood: brady_a vs watson"
    rows = [("Length alone", g("simple features", "length only, fitted (log words)"), False), ("Length and seven surface features", g("simple features", "surface features, fitted"), False),
            ("Naive Bayes on words", g("full text", "words: naive_bayes_words"), False), ("Logistic regression on letters", g("full text", "words: logistic_char_ngrams"), False),
            ("Brady-GPT against Watson-GPT", g("full text", L + ", prompts as written"), True), ("The same, turns of equal length", g("length-matched turns", L), True)]
    save("head_to_head_auc.json", [{"test": n, "auc": float(r.auc), "low": float(r.ci_low), "high": float(r.ci_high), "ours": o} for n, r, o in rows])


def watson_data():
    s = {k: J(f"runs/watson/runs/{r}/summary.json") for k, r in (("A", "watson"), ("B", "watsonB"))}
    save("watson_data.json", {"rows": {"train": 1759, "val": 239, "test": 807}, "classes": 36, "copies_per_row": 3,
                              "mixture": {k: s[k]["sft"]["mixture"] for k in s}})


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (hand_token, who_said_it, voices, faces, debates, watson_data):
        f()
