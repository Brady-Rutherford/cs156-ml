"""Every chart of the Final Pipeline, drawn from results/ only. The notebook shows them and the
paper uses the same functions (figures/export.py writes the PDFs), so the two cannot disagree.
Colours: figures/palette.py. Me = blue, the professor = orange, everything earlier or untrained = grey."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures.palette import AQUA, AXIS, BLUE, BRADY, CHROME, GRID, INK, INK2, MUTED, ORANGE, P1GREY, SURFACE, WATSON, YELLOW, tint

RES = Path(__file__).resolve().parents[1] / "results"
plt.rcParams.update(CHROME)
SCALE = 1.0                                          # figures/export.py draws the paper versions smaller, so their text is larger
csv = lambda n: pd.read_csv(RES / f"{n}.csv")
js = lambda n: json.loads((RES / f"{n}.json").read_text())


def _clean(ax, grid="x"):
    ax.grid(False)
    if grid:
        ax.grid(True, axis=grid)
    ax.tick_params(length=0)


def hand_models():
    """AP within a class of every hand-raise model on the same 90 held-out classes."""
    d = csv("hand_models").iloc[::-1].reset_index(drop=True)
    col = {"base rate": MUTED, "Pipeline 1": P1GREY, "untrained 7B": "#8a6d3b", "this pipeline": BLUE}
    fig, (ax, b) = plt.subplots(1, 2, figsize=(9.2 * SCALE, 3.5 * SCALE), constrained_layout=True, width_ratios=[2.5, 1])
    for i, r in d.iterrows():
        c = col[r["group"]]
        if pd.notna(r.low):
            ax.plot([r.low, r.high], [i, i], color=tint(c, 0.45), lw=5, solid_capstyle="round", zorder=2)
        ax.scatter(r.ap, i, s=62, color=c, zorder=3, edgecolor=SURFACE, linewidth=1.2)
        ax.text((r.high if pd.notna(r.high) else r.ap) + 0.0022, i, f"{r.ap:.3f}", va="center", fontsize=9.5, color=INK, fontweight="bold" if r["group"] == "this pipeline" else None)
    ax.axvline(d.ap[d["group"] == "base rate"].iloc[0], color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(len(d)), [m.replace("✋", "hand mark") for m in d.model])
    for t, g in zip(ax.get_yticklabels(), d["group"]):
        t.set_color(INK if g == "this pipeline" else INK2)
    ax.set_xlim(0, 0.112)
    ax.set_xlabel("average precision within a class, with its 95% interval")
    ax.set_title("Test: 90 classes")
    _clean(ax)
    g = csv("hand_log")
    for c, n, col, y in (("val_ap_hand", "hand token", BLUE, 0.1135), ("val_ap_marker", "next-word mark", tint(BLUE, 0.6), 0.0655)):
        b.plot(g.step, g[c], color=col, lw=2.2, marker="o", ms=4)
        b.text(570, y, n, color=col, ha="right", va="center", fontsize=8.6, fontweight="bold")
    b.set_ylim(0.06, 0.117)
    b.set_xlabel("training step")
    b.set_title("Validation")
    _clean(b, "both")
    return fig


def hand_sweep():
    """Raises warned in time against how often the model warns."""
    d = csv("hand_sweep")
    fig, ax = plt.subplots(figsize=(8.4 * SCALE, 2.9 * SCALE), constrained_layout=True)
    for m, c, n in (("Pipeline 1", P1GREY, "Pipeline 1"), ("hand token", BLUE, "hand token")):
        g = d[d.model == m].sort_values("warnings_per_class")
        ax.plot(g.warnings_per_class, g.pct_raises_warned, color=c, lw=2.2, marker="o", ms=4.5)
        up = m == "Pipeline 1"
        ax.text(g.warnings_per_class.iloc[-1] + (0 if up else 0.8), g.pct_raises_warned.iloc[-1] + (1.6 if up else 0), n, color=c, va="bottom" if up else "center", ha="center" if up else "left", fontweight="bold")
    ax.set_xlabel("warnings per class")
    ax.set_ylabel("% of my raises warned")
    ax.set_xlim(0, d.warnings_per_class.max() * 1.18)
    ax.set_ylim(0, None)
    ax.set_title("Used as an alarm, neither is good enough on its own")
    _clean(ax, "both")
    return fig


def words_head_to_head():
    d = csv("head_to_head_loss")
    key = d.columns[0]
    fig, ax = plt.subplots(1, 2, figsize=(8.4 * SCALE, 2.7 * SCALE), constrained_layout=True, sharex=True)
    rows = [("base", "Untrained", MUTED), ("brady_a", "Brady-GPT", BRADY), ("watson", "Watson-GPT", WATSON)]
    for a, (col, title) in zip(ax, (("loss_on_brady", "On my held-out answers"), ("loss_on_watson", "On the professor's held-out turns"))):
        for i, (m, name, c) in enumerate(reversed(rows)):
            v = float(d.loc[d[key] == m, col].iloc[0])
            a.plot([2.3, v], [i, i], color=tint(c, 0.4), lw=5, solid_capstyle="round")
            a.scatter(v, i, s=62, color=c, zorder=3, edgecolor=SURFACE, linewidth=1.2)
            a.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=10, fontweight="bold" if m != "base" else None)
        a.set_yticks(range(3), [r[1] for r in reversed(rows)])
        a.set_ylim(-0.6, 2.6)
        a.set_xlim(2.3, 3.25)
        a.set_title(title)
        a.set_xlabel("loss per token (lower is better)")
        _clean(a)
    return fig


def who_said_it():
    d = js("head_to_head_auc")
    fig, ax = plt.subplots(figsize=(8.4 * SCALE, 2.9 * SCALE), constrained_layout=True)
    for i, r in enumerate(reversed(d)):
        c = BLUE if r["ours"] else (MUTED if r["auc"] < 0.6 else P1GREY)
        ax.plot([r["low"], r["high"]], [i, i], color=tint(c, 0.45), lw=5, solid_capstyle="round")
        ax.scatter(r["auc"], i, s=62, color=c, zorder=3, edgecolor=SURFACE, linewidth=1.2)
        ax.text(r["high"] + 0.008, i, f"{r['auc']:.2f}", va="center", fontweight="bold" if r["ours"] else None)
    ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(0.502, len(d) - 0.45, "guessing", color=MUTED, fontsize=8.5)
    ax.set_yticks(range(len(d)), [r["test"] for r in reversed(d)])
    ax.set_xlim(0.48, 1.06)
    ax.set_ylim(-0.6, len(d) - 0.1)
    ax.set_xlabel("AUC: how often the test tells my turn from his")
    ax.set_title("Who said it?")
    _clean(ax)
    return fig


def speech_patterns():
    d = csv("speech_patterns")
    return d


def cross_person():
    """The same test for words, voices and faces: each model on its own person and on the other."""
    h = csv("head_to_head_loss").set_index(csv("head_to_head_loss").columns[0])
    v = csv("voice_cross")
    ft = v[v.voice == "Fine-tuned (step 650)"].set_index("person")
    f = js("faces_cross")["cross48"]["k64"]
    M = [("Words\nloss per token, lower is better", [[h.loc["brady_a", "loss_on_brady"], h.loc["brady_a", "loss_on_watson"]], [h.loc["watson", "loss_on_brady"], h.loc["watson", "loss_on_watson"]]], -1, "{:.2f}"),
         ("Voice\nspeaker similarity, higher is better", [[ft.loc["brady", "sim_brady"], ft.loc["brady", "sim_watson"]], [ft.loc["watson", "sim_brady"], ft.loc["watson", "sim_watson"]]], 1, "{:.2f}"),
         ("Face\nreconstruction (dB), higher is better", [[f["brady"]["brady"], f["brady"]["watson"]], [f["watson"]["brady"], f["watson"]["watson"]]], 1, "{:.1f}")]
    fig, axs = plt.subplots(1, 3, figsize=(8.8 * SCALE, 3.0 * SCALE), constrained_layout=True)
    for ax, (title, m, sign, fmt) in zip(axs, M):
        m = np.array(m, float)
        for i in range(2):
            for j in range(2):
                best = m[:, j].argmax() if sign > 0 else m[:, j].argmin()
                c = (BRADY, WATSON)[i]
                ax.add_patch(plt.Rectangle((j + 0.03, 1 - i + 0.03), 0.94, 0.94, facecolor=tint(c, 0.85) if best == i else tint(c, 0.13), edgecolor="none"))
                ax.text(j + 0.5, 1.5 - i, fmt.format(m[i, j]), ha="center", va="center", fontsize=15, fontweight="bold", color="white" if best == i else INK2)
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
        ax.set_xticks([0.5, 1.5], ["real me", "real professor"])
        ax.set_yticks([1.5, 0.5], ["my model", "his model"] if ax is axs[0] else ["", ""])
        ax.set_title(title.split("\n")[0], pad=20)
        ax.text(0, 2.06, title.split("\n")[1], fontsize=8.6, color=INK2, va="bottom")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.grid(False)
        ax.tick_params(length=0)
    return fig


def voices():
    """Left: similarity to the right person, base against fine-tuned against real. Right: training."""
    v, c = csv("voice_cross"), csv("voice_curve")
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.8 * SCALE, 3.4 * SCALE), constrained_layout=True, width_ratios=[1.25, 1])
    rows = [("The other person", None, 0.22), ("Base model, same clip", "Base model, cloning from a clip", 0.4), ("Base model, a longer clip", "Base model, long clip", 0.4),
            ("Fine-tuned on the person", "Fine-tuned (step 650)", 1.0), ("Real recordings", "Real recordings", 0.65)]
    for k, p in enumerate(("brady", "watson")):
        for i, (name, key, depth) in enumerate(reversed(rows)):
            if key is None:
                val = v[(v.voice == "Real recordings") & (v.person == p)][f"sim_{'watson' if p == 'brady' else 'brady'}"].iloc[0]
            else:
                val = v[(v.voice == key) & (v.person == p)][f"sim_{p}"].iloc[0]
            ft = depth == 1.0
            y = i + (0.18 if k == 0 else -0.18)
            a.barh(y, val, height=0.32, color=tint((BRADY, WATSON)[k], depth))
            a.text(val + 0.012, y, f"{val:.2f}", va="center", fontsize=8.8, fontweight="bold" if ft else None)
    a.set_yticks(range(5), [r[0] for r in reversed(rows)])
    a.set_xlim(0, 0.95)
    a.set_xlabel("similarity to the real voice (blue: me, orange: the professor)")
    a.set_title("How close is the voice?")
    _clean(a)
    for p, col, n in (("brady", BRADY, "me"), ("watson", WATSON, "professor")):
        g = c[(c.person == p) & c.val_loss.notna()].sort_values("step")
        b.plot(g.step, g.val_loss, color=col, lw=2, marker="o", ms=4.5)
        b.text(0 + 25, g.val_loss.iloc[0] + 0.004, n, color=col, fontweight="bold", va="center")
    b.axvline(650, color=MUTED, lw=1, ls=(0, (4, 3)))
    b.text(662, b.get_ylim()[1], "used", color=INK2, fontsize=8.6, ha="left", va="top")
    b.set_xlim(-20, 900)
    b.set_xlabel("training step")
    b.set_title("Validation loss while training")
    _clean(b, "both")
    return fig


def faces_ladder():
    d, f = csv("faces_ladder"), js("faces_cross")["base96"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.8 * SCALE, 3.3 * SCALE), constrained_layout=True, sharey=True, width_ratios=[1, 1.25])
    L48 = [("pca", "PCA (= linear autoencoder)", BLUE), ("dense", "dense", "#8a6d3b"), ("conv", "convolutional", AQUA), ("vae", "variational", "#9b59b6")]
    L96 = [("pca", "PCA", BLUE), ("pretrained latent + PCA", "PCA in a pretrained latent space", "#7aa7e0"), ("conv", "convolutional", AQUA), ("dae", "denoising", "#c56b9a"), ("swap", "a decoder for each of us", INK2)]
    for ax, px, L in ((a, 48, L48), (b, 96, L96)):
        for m, n, c in L:
            g = d[(d.pixels == px) & (d.model == m)].sort_values("k")
            ax.plot(g.k, g.psnr, color=c, lw=2.2, marker="o", ms=4.5, label=n)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(d[d.pixels == px].k[lambda s: s > 0].unique()))
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlabel("numbers kept per face")
        _clean(ax, "both")
    th = [(int(k.split("_")[1]), v) for k, v in f.items() if k.startswith("thumbnail")]
    b.plot(*zip(*th), color=MUTED, lw=1.6, ls=(0, (4, 3)), label="shrink the photo to as many numbers")
    b.axhline(f["mean_face"], color=MUTED, lw=1)
    b.text(590, f["mean_face"] - 0.12, "the average face", color=INK2, fontsize=8.6, va="top", ha="right")
    b.axhline(f["nearest_training_photo"], color=MUTED, lw=1)
    b.text(590, f["nearest_training_photo"] - 0.12, "the most similar training photo", color=INK2, fontsize=8.6, va="top", ha="right")
    a.set_ylabel("reconstruction, dB (higher is better)")
    a.set_title("48-pixel faces")
    b.set_title("96-pixel faces, against base rates")
    a.legend(fontsize=8.6, loc="upper left")
    b.legend(fontsize=8.6, loc="upper left")
    a.set_ylim(15.5, 38.5)
    return fig


def video_test():
    v = js("video_test")
    c = v["naive_bayes_words"]
    rows = [("Real class turns, held out", c["real_test"]["accuracy"], INK2, f"{sum(v['real_test_turns'].values()):,} turns"),
            ("The debate in the video", c["debate_in_the_video"]["accuracy"], BLUE, f"{c['debate_in_the_video']['right']} of {c['debate_in_the_video']['turns']} turns"),
            ("All 16 generated debates", c["all_16_natural_debates"]["accuracy"], tint(BLUE, 0.6), f"{c['all_16_natural_debates']['turns']} turns"),
            ("First format: our models", c["early_debates_our_models"]["accuracy"], tint(BLUE, 0.6), f"{c['early_debates_our_models']['turns']} turns"),
            ("First format: untrained model", c["pretrained_control_debates"]["accuracy"], MUTED, f"{c['pretrained_control_debates']['turns']} turns")]
    fig, ax = plt.subplots(figsize=(8.4 * SCALE, 2.9 * SCALE), constrained_layout=True)
    for i, (n, x, col, note) in enumerate(reversed(rows)):
        ax.barh(i, x, height=0.62, color=col)
        ax.text(x + 0.012, i, f"{x:.0%}", va="center", fontweight="bold")
        ax.text(x + 0.105, i, note, va="center", color=INK2, fontsize=8.8)
    ax.axvline(0.5, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_yticks(range(5), [r[0] for r in reversed(rows)])
    ax.set_xlim(0, 1.2)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%\nguessing", "75%", "100%"])
    ax.set_title("Can a classifier that has only read real class turns tell who is speaking?")
    _clean(ax)
    return fig


def timeline():
    v = js("video")
    fig, ax = plt.subplots(figsize=(8.8 * SCALE, 1.75 * SCALE), constrained_layout=True)
    for l in v["timeline"]:
        k = l["speaker"] == "brady"
        ax.barh(1 if k else 0, l["end_s"] - l["start_s"], left=l["start_s"], height=0.72, color=BRADY if k else WATSON)
    names = ["my research project", "the best model of CS156", "the perfect day"]
    starts = [min(l["start_s"] for l in v["timeline"] if l["topic"] == t) for t in (1, 2, 3)] + [v["seconds"]]
    for t in range(3):
        if t:
            ax.axvline(starts[t] - 0.3, color=AXIS, lw=1)
        ax.text((starts[t] + starts[t + 1]) / 2, 2.0, names[t], ha="center", color=INK2, fontsize=9)
    for h in v["hands_at_s"]:
        ax.scatter(h, 1.52, marker="v", s=34, color=YELLOW, zorder=4)
    ax.set_yticks([0, 1], ["Watson-GPT", "Brady-GPT"])
    ax.set_ylim(-0.5, 2.35)
    ax.set_xlim(0, v["seconds"])
    ax.set_xticks(range(0, 541, 60), [f"{m}:00" for m in range(10)])
    _clean(ax, None)
    ax.spines["left"].set_visible(False)
    return fig


def scoreboard():
    """One row per model: its base rate, its result, and whether the difference is established."""
    hm = csv("hand_models").set_index("model").ap
    h, v, f, t = csv("head_to_head_loss"), csv("voice_cross"), js("faces_cross"), js("video_test")["naive_bayes_words"]
    h = h.set_index(h.columns[0])
    vx = lambda n, p: v[(v.voice == n) & (v.person == p)][f"sim_{p}"].iloc[0]
    lad = csv("faces_ladder")
    pca = lad[(lad.pixels == 96) & (lad.model == "pca") & (lad.k == 512)].psnr.iloc[0]
    bl = lambda p: v[(v.voice == "Base model, long clip") & (v.person == p)][f"sim_{p}"].iloc[0]
    real = lambda p, q: v[(v.voice == "Real recordings") & (v.person == p)][f"sim_{q}"].iloc[0]
    return pd.DataFrame([
        ("M1. Hand token", "when I raise my hand", "average precision", f"random {hm['Random ranking']:.3f} · frozen 7B {hm['7B frozen + hand token']:.3f} · Pipeline 1 {hm.iloc[4]:.3f}", f"{hm['7B fine-tuned + hand token']:.3f}"),
        ("M2. Brady-GPT", "what I would say", "loss on my answers", f"untrained {h.loc['base', 'loss_on_brady']:.2f} · Watson-GPT {h.loc['watson', 'loss_on_brady']:.2f}", f"{h.loc['brady_a', 'loss_on_brady']:.2f}"),
        ("M2. Watson-GPT", "what he would say", "loss on his turns", f"untrained {h.loc['base', 'loss_on_watson']:.2f} · Brady-GPT {h.loc['brady_a', 'loss_on_watson']:.2f}", f"{h.loc['watson', 'loss_on_watson']:.2f}"),
        ("M4. My voice", "how I sound", "similarity to me", f"other person {real('watson', 'brady'):.2f} · untrained {vx('Base model, cloning from a clip', 'brady'):.2f}, or {bl('brady'):.2f} with a longer clip", f"{vx('Fine-tuned (step 650)', 'brady'):.2f} (real: {real('brady', 'brady'):.2f})"),
        ("M4. His voice", "how he sounds", "similarity to him", f"other person {real('brady', 'watson'):.2f} · untrained {vx('Base model, cloning from a clip', 'watson'):.2f}, or {bl('watson'):.2f} with a longer clip", f"{vx('Fine-tuned (step 650)', 'watson'):.2f} (real: {real('watson', 'watson'):.2f})"),
        ("M5. Faces", "what we look like", "PSNR, dB", f"average face {f['base96']['mean_face']:.1f} · same-size thumbnail {f['base96']['thumbnail_507_numbers']:.1f}", f"{pca:.1f} (PCA)"),
        ("The class", "all of it together", "lines given to the right person", f"untrained model {t['pretrained_control_debates']['accuracy']:.0%} by words (ours {t['early_debates_our_models']['accuracy']:.0%} in the same format) · guessing 50%", f"{t['debate_in_the_video']['accuracy']:.0%} by words, 100% by voice"),
    ], columns=["model", "it stands in for", "measure", "base rates", "result"])


# ----------------------------------------------------------------------------- tables


def styled(d, fmt=None):
    """A plain table with its first column to the left."""
    s = d.style.hide(axis="index").format(fmt or {}, na_rep="")
    return s.set_properties(subset=[d.columns[0]], **{"text-align": "left"}).set_table_styles([{"selector": "th", "props": "text-align:left"}])


def table_hand():
    h = js("hand_token")
    row = lambda n, d: (n, d["mean"], f"{d['low']:+.3f} to {d['high']:+.3f}", "yes" if d["low"] > 0 else "not at 95%")
    return styled(pd.DataFrame([row("hand token: trained minus frozen 7B", h["minus_frozen"]), row("hand token minus Pipeline 1", h["minus_pipeline1"]),
                                row("hand token with Pipeline 1, minus Pipeline 1", h["both_minus_pipeline1"])],
                               columns=["difference in average precision", "mean", "95% interval", "established?"]), {"mean": "{:+.3f}"})


def table_speech():
    s = csv("speech_patterns").set_index("text")
    keep = {"Brady, real test answers": "me, real", "brady_a on brady's prompts (own tag)": "Brady-GPT", "Watson, real test turns": "the professor, real",
            "watson on watson's prompts (own tag)": "Watson-GPT", "watson on brady's prompts (swapped tag)": "Watson-GPT, given the prompts I answered"}
    cols = {"median_words": "median words", "'like' per 1000 words": "'like' per 1,000", "hedges_per_1000_words": "hedges per 1,000",
            "fillers_per_1000_words": "fillers per 1,000", "questions_per_100_words": "questions per 100"}
    d = s.loc[list(keep), list(cols)].rename(index=keep, columns=cols).rename_axis("who").reset_index()
    return styled(d, {c: "{:.0f}" if c == "median words" else "{:.1f}" for c in cols.values()})


def table_pilot():
    p = pd.DataFrame(js("debate_pilot")["table"].values())
    names = {"A": "cut every turn at 60 words", "B": "let it finish, keep the first good reply", "E": "let it finish, keep the reply that answers best (used)"}
    p = p[p.arm.isin(names)]
    d = pd.DataFrame({"how a turn is chosen (two debates each)": p.arm.map(names), "end naturally": p.natural_end_share, "median words": p.words_median, "takes up the other's point": p.engagement})
    return styled(d, {"end naturally": "{:.0%}", "median words": "{:.0f}", "takes up the other's point": "{:.2f}"})


def facts_video():
    v, t = js("video"), js("video_test")
    return (f"{v['seconds'] // 60:.0f} min {v['seconds'] % 60:.0f} s · {v['lines']} turns · {v['words']:,} words · {v['replies_sampled']} replies written, {v['lines']} kept · "
            f"every turn ended by the model itself · the hand token wanted my hand up in {v['hand_raises_model_wanted']} of the professor's {v['professor_turns']} turns; "
            f"the video shows the two strongest in each topic (yellow marks)")


def debate_excerpt():
    return "\n\n".join(f"> **{'Watson-GPT' if x['speaker'] == 'watson' else 'Brady-GPT'}:** {x['text']}" for x in js("debate_example")["turns"])
