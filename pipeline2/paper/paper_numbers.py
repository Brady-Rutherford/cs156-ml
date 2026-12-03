"""Every number in the paper, read from ../results/ and written as LaTeX macros.

    cd pipeline2/paper
    ../../.venv/bin/python paper_numbers.py        # writes numbers.tex, prints what is still waiting
    ../../.venv/bin/python make_figs.py      # redraws figs/ from the same files
    ../../.venv/bin/python wordcount.py      # writes wordcount.tex
    tectonic paper.tex

`paper.tex` holds no result typed by hand: counts, losses, intervals and shares are macros
defined here, each from a file in `results/` (their `source` columns say where those came
from). Three result files arrive after the first draft: `test_scores.json` (the test split),
`like_check.json` and `cv_handraise.json`. Until one exists its switch (`\\ifTestIn`,
`\\ifLikeIn`, `\\ifCvIn`, `\\ifCvLargeIn`, `\\ifCvAdaptedIn`) is false and the paper prints a marked note in its
place; once it exists, the sentences are built here from the numbers, so they read correctly
whichever way a comparison came out. Standard library only. Aggregates only: no text, no ids.
"""

import csv
import json
import math
import statistics as st
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE.parent / "results"
M = {}          # macro name -> LaTeX text
WAITING = []    # (group, what it fills)


def rows(name):
    with open(R / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def put(name, value):
    assert name.isalpha(), f"macro names are letters only: {name}"
    assert name not in M, f"macro defined twice: {name}"
    M[name] = str(value)


def n(x):
    return f"{int(round(float(x))):,}"


def half_up(x, d):
    """Round the way a reader does (0.0135 -> 0.014), not the way binary floats do."""
    return Decimal(str(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)


def f(x, d=3):
    return f"{half_up(float(x), d):.{d}f}"


def signed(x, d=3):
    v = half_up(float(x), d)
    if v == 0:
        return f"\\ensuremath{{{0:.{d}f}}}"
    return f"\\ensuremath{{{'-' if v < 0 else '+'}{abs(v):.{d}f}}}"


def pct(x, d=0):
    return f"{100 * float(x):.{d}f}\\%"


def interval(lo, hi, d=3):
    return f"{signed(lo, d)} to {signed(hi, d)}"


def one(table, **where):
    hit = [r for r in table if all(r[k] == v for k, v in where.items())]
    assert len(hit) == 1, f"{where}: {len(hit)} rows"
    return hit[0]


# ----------------------------------------------------------------------------- data
counts = {r["split"]: r for r in rows("data_counts")}
for split, tag in (("train", "Train"), ("validation", "Val"), ("test", "Test")):
    c = counts[split]
    put(f"N{tag}Classes", n(c["classes_with_transcripts"]))
    put(f"N{tag}SpokenClasses", n(c["classes_with_my_spoken_answers"]))
    put(f"NMy{tag}", n(c["my_examples"]))
    put(f"N{tag}Spoken", n(c["my spoken (class turns)"]))
    put(f"N{tag}Pcw", n(c["my pre-class work"]))
    put(f"N{tag}Polls", n(c["my polls"]))
    put(f"N{tag}PcwLine", n(c["my spoken prompts that carry my pre-class work"]))
    put(f"N{tag}Classmates", n(c["classmates' turns (variant B)"]))
put("NAllClasses", n(sum(int(c["classes_with_transcripts"]) for c in counts.values())))
put("NValAnswerClasses", n(counts["validation"]["classes_with_my_examples"]))
put("NTestAnswerClasses", n(counts["test"]["classes_with_my_examples"]))
put("ClassmateRatio", f(int(counts["train"]["classmates' turns (variant B)"]) / int(counts["train"]["my_examples"]), 1))
filters = {r["what"]: r["count"] for r in rows("data_filters")}
put("NDisclosure", n(filters["personal disclosure"]))

# ----------------------------------------------------------------------------- LoRA and runs
lora = rows("lora_params")
total = one(lora, part="all 32 blocks (224 adapters)")
put("LoraTotal", n(total["total_lora_numbers"]))
put("LoraLogged", n(total["logged_trainable_params"]))
put("LoraShare", f(100 * float(total["trainable_share"]), 3) + "\\%")
put("ModelBillions", f(int(total["logged_all_params"]) / 1e9, 1))
put("LoraAttnBlock", n(lora[0]["lora_numbers_per_block"]))
put("LoraMlpBlock", n(lora[1]["lora_numbers_per_block"]))
put("LoraBlock", n(total["lora_numbers_per_block"]))
put("Vocab", n(total["vocab_size"]))

runs = rows("runs")
sft_a, sft_b = one(runs, run="7B SFT A (class context)"), one(runs, run="7B SFT B (class context)")
dpo_a = one(runs, run="7B DPO A (length-normalized loss + SFT term)")
dpo_b = one(runs, run="7B DPO B (length-normalized loss + SFT term)")
put("SftASteps", n(sft_a["steps"]))
put("SftBSteps", n(sft_b["steps"]))
put("SftARows", n(sft_a["train_rows"]))
put("SftBRows", n(sft_b["train_rows"]))
put("SftAMinutes", n(sft_a["minutes"]))
put("SftBMinutes", n(sft_b["minutes"]))
put("DpoBMinutes", n(float(dpo_b["train_seconds"]) / 60))
put("SpinPairsA", n(dpo_a["spin_pairs"]))
put("SpinPairsB", n(dpo_b["spin_pairs"]))
put("SpinCutA", n(dpo_a["spin_skipped_cut_off"]))
put("SpinCutB", n(dpo_b["spin_skipped_cut_off"]))
put("SpinEligible", n(int(dpo_b["spin_pairs"]) + int(dpo_b["spin_skipped_cut_off"])))
put("OneBSftAVal", f(one(runs, run="1B SFT A (class context)")["kept_checkpoint_val_loss"]))
put("OneBSftAMinutes", n(one(runs, run="1B SFT A (class context)")["minutes"]))

curves = rows("learning_curves")
va = [(float(r["epoch"]), float(r["loss"])) for r in curves if r["run"] == sft_a["run"] and r["kind"] == "validation"]
tr = [(float(r["epoch"]), float(r["loss"])) for r in curves if r["run"] == sft_a["run"] and r["kind"] == "train"]
best = min(va, key=lambda x: x[1])
put("CurveValFirst", f(va[0][1]))
put("CurveValBest", f(best[1]))
put("CurveValBestAt", pct(best[0]))
put("CurveValLast", f(va[-1][1]))
end = max(e for e, _ in tr)
thirds = [st.mean(l for e, l in tr if lo * end < e <= hi * end + 1e-9) for lo, hi in ((-1, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1))]
put("CurveTrainFirstThird", f(thirds[0], 2))
put("CurveTrainLastThird", f(thirds[2], 2))
put("TrainValGap", f(va[-1][1] - thirds[2], 2))
acc = [float(r["mean_token_accuracy"]) for r in curves if r["run"] in (sft_a["run"], sft_b["run"]) and r["kind"] == "train"
       and float(r["epoch"]) > 0.9]
put("TokenAccLow", pct(min(acc)))
put("TokenAccHigh", pct(max(acc)))
plain = [r for r in curves if r["run"] == "1B DPO A (plain SPIN)"]
put("PlainPairsWon", pct(st.mean(float(r["pairs_won"]) for r in plain[-3:])))
norm = [r for r in curves if r["run"] == dpo_b["run"]]
put("NormPairsWonEnd", pct(st.mean(float(r["pairs_won"]) for r in norm[-5:])))

# ----------------------------------------------------------------------------- validation
val = rows("validation_loss")
loss = {(r["model"], r["scope"]): float(r["mean_loss"]) for r in val}
for model, tag in (("7B SFT-A", "SftA"), ("7B SFT-B", "SftB"), ("7B SFT+DPO-A", "DpoA"), ("7B SFT+DPO-B", "DpoB")):
    put(f"ValAll{tag}", f(loss[(model, "all answers")]))
    put(f"ValSpoken{tag}", f(loss[(model, "spoken")]))
put("ValOneBSftA", f(loss[("1B SFT-A", "all answers")]))
put("ValOneBSftB", f(loss[("1B SFT-B", "all answers")]))
put("SizeGapA", f(loss[("1B SFT-A", "all answers")] - loss[("7B SFT-A", "all answers")], 2))
put("SizeGapB", f(loss[("1B SFT-B", "all answers")] - loss[("7B SFT-B", "all answers")], 2))
put("PplSevenB", f(math.exp(loss[("7B SFT-B", "all answers")]), 0))
put("PplOneB", f(math.exp(loss[("1B SFT-B", "all answers")]), 0))
put("ValPcwDpoB", f(loss[("7B SFT+DPO-B", "pre-class work")], 2))
put("ValPollsDpoB", f(loss[("7B SFT+DPO-B", "polls")], 2))
put("ValSpokenDpoBShort", f(loss[("7B SFT+DPO-B", "spoken")], 2))

paired = rows("validation_paired")
ba = one(paired, comparison="B vs A, SFT", scope="spoken")
put("BvsA", signed(ba["mean_difference"]))
put("BvsAAbs", f(abs(float(ba["mean_difference"]))))
put("BvsACi", interval(ba["ci95_low"], ba["ci95_high"]))
put("BvsACiAbs", f"{f(abs(float(ba['ci95_high'])))} to {f(abs(float(ba['ci95_low'])))}")
put("BvsAWins", pct(ba["first_better_share"]))
put("BvsAAll", signed(one(paired, comparison="B vs A, SFT", scope="all answers")["mean_difference"]))
ds = one(paired, comparison="DPO vs SFT, variant B", scope="spoken")
put("DpoVsSft", signed(ds["mean_difference"]))
put("DpoVsSftCi", interval(ds["ci95_low"], ds["ci95_high"]))
put("DpoVsSftWins", pct(ds["first_better_share"]))

voice = rows("voice_auc")
put("VoiceAucVal", f(one(voice, model="7B variant B (tag contrast)")["auc"]))
put("VoiceAucValN", n(one(voice, model="7B variant B (tag contrast)")["mine"]))
put("VoiceAucOneBA", f(one(voice, model="1B variant A, no class context (adapter vs base)")["auc"]))

habits = rows("habits")
HAB = (("like per 1,000 words", "Like"), ("I think per 1,000 words", "Think"),
       ("So at sentence start per 1,000 words", "So"), ("yeah / yep per 1,000 words", "Yeah"))
for who, tag in (("Me (real answers)", "Me"), ("Classmates (real answers)", "Mates"), ("7B SFT+DPO-B", "Gpt")):
    h = one(habits, who=who, scope="spoken")
    for col, name in HAB:
        put(f"Hab{name}{tag}", f(h[col], 1))
me, gpt = one(habits, who="Me (real answers)", scope="spoken"), one(habits, who="7B SFT+DPO-B", scope="spoken")
put("LikeRatio", f(float(gpt[HAB[0][0]]) / float(me[HAB[0][0]]), 1))
put("ThinkRatio", f(float(gpt[HAB[1][0]]) / float(me[HAB[1][0]]), 1))
likes = [float(one(habits, who=w, scope="spoken")[HAB[0][0]]) for w in ("7B SFT-A", "7B SFT-B", "7B SFT+DPO-A", "7B SFT+DPO-B")]
put("LikeLowAll", f(min(likes), 0))
put("LikeHighAll", f(max(likes), 0))

four = {r["model"]: r for r in rows("four_models_spoken")}
put("LenSftB", f(four["7B SFT-B"]["length_vs_mine"], 2))
put("LenDpoB", f(four["7B SFT+DPO-B"]["length_vs_mine"], 2))
put("LenDpoA", f(four["7B SFT+DPO-A"]["length_vs_mine"], 2))
put("CutDpoB", pct(four["7B SFT+DPO-B"]["cut_off_share"]))

drift = rows("drift")
sweep = {r["dpo_setting"]: r for r in drift if r["size"] == "1B" and r["variant"] == "A"}
for key, tag in (("fix", "Fix"), ("leash", "Leash"), ("lenmatch", "Match"), ("lennorm", "Norm")):
    put(f"Sweep{tag}Len", f(sweep[key]["length_vs_mine"], 2))
    put(f"Sweep{tag}Cut", pct(sweep[key]["cut_off_share"]))

memo = [r for r in rows("memorization") if r["size"] == "7B"]
put("RecallTrainMax", pct(max(float(r["recall_train"]) for r in memo), 1))
put("RecallUnseenMax", pct(max(float(r["recall_never_seen"]) for r in memo), 1))
regurg = one(rows("regurgitation"), step="[7b] regurgitation [dpobest]")
put("CopyHits", n(regurg["answers_repeating_others"]))
put("CopyChecked", n(regurg["answers_checked"]))

# ----------------------------------------------------------------------------- the prompt test
ctx = {r["variant"]: r for r in rows("context_test")}
put("CtxWindowLoss", f(ctx["window"]["loss"]))
put("CtxTail", signed(ctx["tail"]["loss_vs_window"]))
put("CtxFull", signed(ctx["full"]["loss_vs_window"]))
put("CtxFullAbs", f(abs(float(ctx["full"]["loss_vs_window"]))))
put("CtxFullCi", interval(ctx["full"]["ci95_low"], ctx["full"]["ci95_high"]))
put("CtxFullCiAbs", f"{f(abs(float(ctx['full']['ci95_high'])))} to {f(abs(float(ctx['full']['ci95_low'])))}")
put("CtxFullWins", pct(ctx["full"]["better_than_window_share"]))
put("CtxFullTop", signed(ctx["full-top"]["loss_vs_window"]))
put("CtxFullTag", signed(ctx["full-tag"]["loss_vs_window"]))
put("CtxWindowTokens", n(ctx["window"]["prompt_tokens_median"]))
put("CtxFullTokens", n(ctx["full"]["prompt_tokens_median"]))
put("CtxWindowLen", f(ctx["window"]["median_length_vs_mine"], 2))
put("CtxFullLen", f(ctx["full"]["median_length_vs_mine"], 2))
put("CtxWindowLoops", n(ctx["window"]["answers_in_a_loop"]))
put("CtxFullLoops", n(ctx["full"]["answers_in_a_loop"]))
put("CtxWindowMeaning", pct(ctx["window"]["closer_in_meaning_to_my_answer_share"]))
put("CtxFullMeaning", pct(ctx["full"]["closer_in_meaning_to_my_answer_share"]))
put("CtxOverlap", pct(ctx["full"]["content_word_overlap"]))
put("CtxOverlapOther", pct(ctx["full"]["content_word_overlap_unrelated_answer"]))
put("CtxFullLong", signed(one(rows("context_by_length"), prompt_plus_answer_tokens="over 8,192", variant="full")["loss_vs_window"]))
put("CrosscheckGap", f(one(rows("context_crosscheck"), prompts="all")["mean_abs_gap"], 4))
pcw = rows("context_pcw")[0]
put("CtxPcw", signed(pcw["loss_vs_full"]))
put("CtxPcwCi", interval(pcw["ci95_low"], pcw["ci95_high"]))
put("CtxPcwN", n(pcw["answers_whose_prompt_changed"]))

temp = {r["who"]: r for r in rows("temperature_test")}
put("TempDistinctHot", pct(temp["temperature 1.0"]["distinct_word_share"], 1))
put("TempDistinctCool", pct(temp["temperature 0.8"]["distinct_word_share"], 1))
put("TempDistinctMe", pct(temp["Me (real answers)"]["distinct_word_share"], 1))
put("TempLoopsHot", n(temp["temperature 1.0"]["answers_in_a_loop"]))
put("TempLoopsCool", n(temp["temperature 0.8"]["answers_in_a_loop"]))
put("TempLikeHot", f(temp["temperature 1.0"][HAB[0][0]], 0))
put("TempLikeMe", f(temp["Me (real answers)"][HAB[0][0]], 0))

prose = {r["what"]: r["value"] for r in rows("from_prose")}
put("BlindPicks", prose["blind picks won by DPO-B"])
put("GradeSpearman", prose["grade model: Spearman with professors' grades (152 answers)"])

# Pipeline 1's own results, from its paper (18 Oct 2026); not recomputed here.
put("PoneApw", "0.076")
put("PoneApwCi", "0.059 to 0.096")
put("PoneRaises", "533")
put("PoneTestSessions", "86")
put("PoneTreesAp", "0.0270")
put("PoneMlpAp", "0.0276")


# ----------------------------------------------------------------------------- results that arrive later
def load_json(name):
    path = R / name
    return json.loads(path.read_text()) if path.exists() else None


def switch(name, on):
    M[f"__if{name}"] = "true" if on else "false"


def diff_clause(c, first, second, d=3):
    """One clause about a paired loss difference (first minus second), right whichever way it came out."""
    lo, hi = c["ci95"]
    gap, share = abs(float(c["difference"])), float(c["a_better_on_share"])
    low, high = sorted((abs(float(lo)), abs(float(hi))))
    span = f"95\\% interval {f(low, d)} to {f(high, d)}" if (lo > 0 or hi < 0) else f"95\\% interval {interval(lo, hi, d)}"
    if lo > 0:
        return f"{second} is better than {first} by {f(gap, d)} per token ({span}; ahead on {pct(1 - share)} of answers)"
    if hi < 0:
        return f"{first} is better than {second} by {f(gap, d)} per token ({span}; ahead on {pct(share)} of answers)"
    return (f"{first} and {second} cannot be told apart on loss (difference {signed(c['difference'], d)}, {span}; "
            f"{first} ahead on {pct(share)} of answers)")


def measure(m, d=3):
    if not m:
        return None
    ci = f" (95\\% interval {f(m['ci95'][0], d)} to {f(m['ci95'][1], d)})" if m.get("ci95") else ""
    return f"{f(m['value'], d)}{ci}"


def guarded(name, switches, fill):
    """Fill one late group. If its file is not shaped as expected, say so loudly, switch the group off
    (its sentences stay as pending notes) and carry on, so one surprise cannot block the whole paper."""
    before = set(M)
    for s in switches:
        switch(s, False)
    try:
        fill()
    except Exception as e:  # noqa: BLE001
        for k in set(M) - before:
            del M[k]
        for s in switches:
            switch(s, False)
        WAITING.append((name, f"COULD NOT BE READ ({type(e).__name__}: {e}). Its sentences stay as pending notes: fix the reader here"))


def fill_test():
    test = load_json("test_scores.json")
    switch("TestIn", bool(test))
    if not test:
        WAITING.append(("test_scores.json", "Final performance; pretrained against fine-tuned; few-shot against fine-tuning; "
                                             "the voice AUC, detector AUC and 'sounds like me' on test; the test figures"))
    else:
        models, comps, gen = test["models"], test["comparisons"], test.get("generation", {})
        final = models["dpobest-B"]
        put("TestRows", n(test.get("rows", final["window"]["answers"])))
        put("TestBradyLoss", f(final["window"]["loss"]))
        put("TestBradyPpl", f(math.exp(final["window"]["loss"]), 1))
        put("TestBradyNoEos", f(final["window"]["loss_without_eos"]))
        gap = final["window"]["loss"] - loss[("7B SFT+DPO-B", "all answers")]
        # No threshold was set in advance for this gap (pod/PREREG.md), so it is only reported.
        put("TestVsVal", f"{abs(gap):.3f} {'higher' if gap > 0 else 'lower'} than on validation")
        spoken_test = final["window"].get("loss_by_source", {}).get("class_turn")
        src = final["window"].get("loss_by_source", {})
        v = {k: loss[("7B SFT+DPO-B", k)] for k in ("spoken", "polls", "pre-class work")}
        worst = max((("pcw", "pre-class work"), ("class_turn", "spoken"), ("poll", "polls")), key=lambda kv: src.get(kv[0], 0) - v[kv[1]])
        label = {"pre-class work": "my pre-class work answers", "spoken": "my spoken answers", "polls": "my poll answers"}[worst[1]]
        put("TestSpokenVsVal", (f"On spoken answers alone it is {f(spoken_test)} on test against {f(v['spoken'])} on validation, "
                                f"and on polls {f(src['poll'])} against {f(v['polls'])}; most of the gap comes from {label} "
                                f"({f(src[worst[0]])} against {f(v[worst[1]])}).") if spoken_test is not None and "poll" in src else "")
        by = final["window"].get("loss_by_source", {})
        put("TestBySource", ", ".join(f"{f(by[k], 2)} on {label}" for k, label in
                                      (("pcw", "my pre-class work"), ("class_turn", "what I say in class"), ("poll", "my poll answers")) if k in by))
        base = models["base"]
        put("TestBaseLoss", f(base["window"]["loss"]))
        put("TestBaseNoEos", f(base["window"]["loss_without_eos"]))
        put("TestBasePpl", f(math.exp(base["window"]["loss_without_eos"]), 1))
        put("TestFewNoEos", f(base["fewshot8"]["loss_without_eos"]))
        put("TestSftBLoss", f(models["sft-B"]["window"]["loss"]))
        put("TestDpoALoss", f(models["dpobest-A"]["window"]["loss"]))
        fair = lambda name: comps[name].get("without_eos") or comps[name]["with_eos"]  # noqa: E731
        put("TestBaseClause", diff_clause(fair("base window minus dpobest-B window"), "the pretrained model", "Brady-GPT"))
        put("TestFewClause", diff_clause(fair("base fewshot8 minus dpobest-B window"), "the pretrained model shown the 8 examples", "Brady-GPT"))
        put("TestFewVsBaseClause", diff_clause(fair("base fewshot8 minus base window"), "the prompt with 8 examples", "the plain prompt"))
        put("TestSftClause", diff_clause(comps["sft-B window minus dpobest-B window"]["with_eos"], "the SFT-only model", "Brady-GPT"))
        put("TestAClause", diff_clause(comps["dpobest-A window minus dpobest-B window"]["with_eos"], "variant A", "variant B"))
        full = comps.get("dpobest-B full minus dpobest-B window, spoken only", {}).get("with_eos")
        put("TestFullClause", diff_clause(full, "the whole-class prompt", "the trained prompt") if full else "the whole-class prompt was not scored")
        put("TestFullLoss", f(final["full"]["loss"]) if "full" in final else "n/a")

        def g(system, key, d=1, share=False):
            v = gen.get(system, {})
            for part in key.split("/"):
                v = v.get(part, {}) if isinstance(v, dict) else {}
            return "n/a" if v == {} else (pct(v) if share else f(v, d))

        for system, tag in (("dpobest-B final", "Final"), ("dpobest-B window", "Window"), ("base window", "Base"), ("base fewshot8", "Few")):
            put(f"Gen{tag}Like", g(system, "habits_per_1000/like"))
            put(f"Gen{tag}Len", g(system, "length_vs_mine", 2))
            put(f"Gen{tag}Stop", g(system, "stop_rule_share", share=True))
            put(f"Gen{tag}Cut", g(system, "cut_off_share", share=True))
        put("GenMyLike", g("dpobest-B final", "habits_mine_per_1000/like"))
        closer = {s: next(iter(v.get("meaning_closer_to_mine", {}).values()), None) for s, v in gen.items()}
        put("GenFinalMeaning", pct(closer["dpobest-B final"]) if closer.get("dpobest-B final") is not None else "n/a")
        put("GenBaseMeaning", pct(closer["base window"]) if closer.get("base window") is not None else "n/a")

        va, da, sl = test.get("voice_auc") or {}, test.get("detector_auc") or {}, test.get("sounds_like_me") or {}
        switch("MetricsIn", bool(va and da and sl))
        if va and da and sl:
            b = va.get("dpo_B_window") or va.get("dpobest-B")
            put("TestVoiceAuc", measure(b))
            put("TestVoiceVerdict", "above" if b["value"] >= 0.80 else "below")
            put("TestVoiceAucA", measure(va.get("dpo_A")) or "n/a")
            put("DetFinal", measure(da.get("dpo_B_final") or da.get("dpo_B_window"), 2))
            put("DetBase", measure(da.get("base"), 2))
            put("DetFew", measure(da.get("base_fewshot8"), 2) or "n/a")
            put("SlmAuc", measure(sl.get("classifier_auc"), 2) or "n/a")
            put("SlmMine", pct(sl["mine"]["value"]))
            put("SlmMates", pct(sl["classmates"]["value"]))
            sysm = sl.get("systems", {})
            put("SlmFinal", pct((sysm.get("dpo_B_final") or sysm.get("dpo_B_window"))["value"]))
            put("SlmBase", pct(sysm["base"]["value"]) if "base" in sysm else "n/a")
        else:
            WAITING.append(("test_scores.json (voice_auc, detector_auc, sounds_like_me)", "the measures beyond the loss on test"))


def fill_like():
    like = load_json("like_check.json")
    switch("LikeIn", bool(like))
    if not like:
        WAITING.append(("like_check.json", "the 'like' check (Comparisons, Discussion)"))
    else:
        b, base = like["dpobest-B"], like.get("base")
        ratio, (lo, hi) = b["like_expected_over_actual"]["ratio"], b["like_expected_over_actual"]["ci95"]
        put("LikeRatioCheck", f(ratio, 2))
        put("LikeRatioCi", f"{f(lo, 2)} to {f(hi, 2)}")
        put("LikeN", n(b["answers"]))
        put("LikeVerdict",
            "So training itself taught it too many, and the fix belongs in training" if lo > 1 else
            "So the extra ones appear only when it writes freely, and the fix belongs in how answers are sampled" if hi < 1 else
            "The interval includes 1, so the model is calibrated on my words and the extra ones build up when it writes "
            "freely: the fix belongs in how answers are sampled")
        put("LikeBaseRatio", f(base["like_expected_over_actual"]["ratio"], 2) if base else "n/a")
        t = b.get("think_after_I_expected_over_actual")
        put("ThinkRatioCheck", f"{f(t['ratio'], 2)} (95\\% interval {f(t['ci95'][0], 2)} to {f(t['ci95'][1], 2)})" if t else "n/a")


EMBEDDINGS = ("bge-small", "bge-large", "bge-large-adapted")
ALL = "all classes (out-of-fold)"


def cv_runs():
    cv = load_json("cv_handraise.json") or {}
    runs = {k: cv[k] for k in EMBEDDINGS if isinstance(cv.get(k), dict) and ALL in cv[k]}
    if not runs and ALL in cv:  # one run's metrics.json on its own
        runs = {"bge-small": cv}
    return cv, runs


def final_model(block):
    m = block["models"]["mlp_tcn_lr"]
    return m, f"{f(m['AP_w'])} (95\\% interval {f(m['AP_w_ci'][0])} to {f(m['AP_w_ci'][1])})"


def cv_difference(cv, a, b):
    """The paired AP_w difference a minus b as (d, low, high), whichever way round the file names it; None if absent."""
    pools = [cv] + [v for k, v in cv.items() if isinstance(v, dict) and "difference" in k.lower()]
    for pool in pools:
        for key, sign in ((f"{a} minus {b}", 1), (f"{b} minus {a}", -1)):
            v = pool.get(key)
            v = v.get("AP_w") if isinstance(v, dict) else None
            if isinstance(v, dict):
                v = [v.get("difference", v.get("value")), *(v.get("ci95") or [None, None])]
            if v and len(v) >= 3 and None not in v[:3]:
                d, lo, hi = (float(x) for x in v[:3])
                return (d, lo, hi) if sign == 1 else (-d, -hi, -lo)
    return None


def cv_moves(subject, d, over=""):
    """One clause about a paired AP_w difference, right whichever way it came out."""
    diff, lo, hi = d
    span = f"95\\% interval {signed(lo)} to {signed(hi)}"
    if lo > 0:
        return f"{subject} raises AP$_w$ by {f(abs(diff))}{over} ({span})"
    if hi < 0:
        return f"{subject} lowers AP$_w$ by {f(abs(diff))}{over} ({span})"
    return f"{subject} moves AP$_w$ by {signed(diff)}{over} ({span}), which includes zero"


def fill_cv():
    cv, runs = cv_runs()
    small = runs.get("bge-small")
    switch("CvIn", bool(small))
    if not small:
        WAITING.append(("cv_handraise.json", "the cross-validated hand-raise models (Comparisons, Discussion, figure)"))
        return
    everything, old_test = small[ALL], small.get("old test classes")
    m, text = final_model(everything)
    put("CvApw", text)
    put("CvSessions", n(everything["sessions"]))
    put("CvRaises", n(m["raises"]))
    put("CvWarned", n(m["raises_warned"]))
    put("CvRandom", f(everything["random_AP_w"]))
    put("CvTimesRandom", f(m["AP_w"] / everything["random_AP_w"], 1))
    right = float(m["pct_warnings_right"])
    put("CvRight", f(100 * right if right <= 1 else right, 1) + "\\%")
    if old_test:
        mo, text = final_model(old_test)
        put("CvOldTest", text)
        lo, hi = mo["AP_w_ci"]
        put("CvAgrees", "which agrees with" if lo <= 0.076 <= hi else "which does not contain")
    else:
        put("CvOldTest", "n/a")
        put("CvAgrees", "next to")


def fill_cv_large():
    cv, runs = cv_runs()
    small, large = runs.get("bge-small"), runs.get("bge-large")
    switch("CvLargeIn", bool(small and large))
    if not (small and large):
        WAITING.append(("cv_handraise.json (bge-large)", "the larger embedding (Comparisons)"))
        return
    _, text = final_model(large[ALL])
    put("CvLargeApw", text)
    d = cv_difference(cv, "bge-large", "bge-small")
    if d:
        put("CvLargeClause", cv_moves("The larger embedding", d))
        put("CvLargeReading",
            "so the size of the encoder was part of what limited Pipeline 1" if d[1] > 0 else
            "so a bigger encoder made these models worse, not better" if d[2] < 0 else
            "so the size of the encoder was not what limited Pipeline 1")
    else:
        put("CvLargeClause", f"On bge-large the final model scores {text}")
        put("CvLargeReading", "and with no paired difference in the results I only set the two intervals side by side")


def fill_cv_adapted():
    cv, runs = cv_runs()
    small, adapted = runs.get("bge-small"), runs.get("bge-large-adapted")
    switch("CvAdaptedIn", bool(small and adapted))
    if not (small and adapted):
        WAITING.append(("cv_handraise.json (bge-large-adapted)", "bge-large adapted to the class text (Comparisons)"))
        return
    _, text = final_model(adapted[ALL])
    put("CvAdaptedApw", text)
    # How the encoder was adapted, and the check that it learned the class text (no hand raises involved).
    ad = load_json("encoder_adaptation.json") or {}
    proto, r = str(ad.get("protocol", "")), ad.get("retrieval") or {}
    put("AdaptProtocol",
        " I adapted one encoder per fold, on that fold's training classes only, so no test class's text shaped the encoder that represents it."
        if proto.startswith(("per fold", "strict")) else
        " One encoder was adapted on the text of every class, with no labels, so this run has read its test classes' words."
        if proto else "")
    put("AdaptEvidence",
        (f" Each pass used about {n(round(ad['pairs'], -3))} pairs. On classes it had never read, the adapted encoder finds the true next "
         f"fragment among {n(r['candidates'])} candidates {pct(r['after']['top1'])} of the time, against {pct(r['before']['top1'])} before, "
         f"so it did learn the class text.") if r and ad.get("pairs") else "")
    over_large, over_small = cv_difference(cv, "bge-large-adapted", "bge-large"), cv_difference(cv, "bge-large-adapted", "bge-small")
    d, over = (over_large, " over plain bge-large") if over_large else (over_small, " over bge-small")
    if d:
        put("CvAdaptedClause", cv_moves("That", d, over))
        put("CvAdaptedReading",
            ("so an encoder that has read these classes carries something a general one does not" if over_large else
             "so the adapted encoder does better than the one Pipeline 1 used") if d[1] > 0 else
            "so adapting the encoder made these models worse" if d[2] < 0 else
            "so adapting the encoder to these classes made no measurable difference")
    else:
        put("CvAdaptedClause", f"With it the final model scores {text}")
        put("CvAdaptedReading", "and with no paired difference in the results I only set the intervals side by side")


guarded("test_scores.json", ("TestIn", "MetricsIn"), fill_test)
guarded("like_check.json", ("LikeIn",), fill_like)
guarded("cv_handraise.json", ("CvIn",), fill_cv)
guarded("cv_handraise.json (bge-large)", ("CvLargeIn",), fill_cv_large)
guarded("cv_handraise.json (bge-large-adapted)", ("CvAdaptedIn",), fill_cv_adapted)

# ----------------------------------------------------------------------------- write
lines = ["% Written by paper_numbers.py from ../results/. Do not edit by hand.", ""]
for key in sorted(k for k in M if k.startswith("__if")):
    name = key[4:]
    lines += [f"\\newif\\if{name}", f"\\{name}{M[key]}"]
lines.append("")
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items()) if not k.startswith("__if")]
(HERE / "numbers.tex").write_text("\n".join(lines) + "\n")
print(f"numbers.tex: {sum(not k.startswith('__if') for k in M)} macros, "
      f"{sum(k.startswith('__if') for k in M)} switches ({', '.join(k[4:] + '=' + M[k] for k in sorted(M) if k.startswith('__if'))})")
if WAITING:
    print("still waiting for results:")
    for name, what in WAITING:
        print(f"  {name}: {what}")
else:
    print("nothing is waiting: every result file is in.")
