"""The paper's result figures, drawn from ../results/ into figs/ (PDF).

    cd pipeline2/paper && ../../.venv/bin/python make_figs.py

Aggregates only. A figure whose result file has not arrived is skipped, and `paper.tex` leaves
its place empty until the file exists. Colours: the first three slots of the validated default
categorical palette (blue, orange, aqua; checked with the dataviz validator), grey for anything
that is context and not the subject. Every series is labelled directly or in a legend.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
R, OUT = HERE.parent / "results", HERE / "figs"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, GREY, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#9aa0a6", "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42})


def rows(name):
    with open(R / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def load(name):
    path = R / name
    return json.loads(path.read_text()) if path.exists() else None


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"  figs/{name}.pdf")


def smooth(values, k=5):
    return [sum(values[max(0, i - k + 1):i + 1]) / len(values[max(0, i - k + 1):i + 1]) for i in range(len(values))]


def learning():
    curves = rows("learning_curves")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, run, title in zip(axes, ("7B SFT A (class context)", "7B SFT B (class context)"),
                              ("7B, variant A (my answers only)", "7B, variant B (mine + classmates')")):
        tr = [(float(r["epoch"]), float(r["loss"])) for r in curves if r["run"] == run and r["kind"] == "train"]
        va = [(float(r["epoch"]), float(r["loss"])) for r in curves if r["run"] == run and r["kind"] == "validation"]
        ax.plot([e for e, _ in tr], smooth([l for _, l in tr]), color=BLUE, lw=1.6, label="training rows (mean of last 5 logs)")
        ax.plot([e for e, _ in va], [l for _, l in va], color=ORANGE, lw=1.6, marker="o", ms=4, label="validation rows")
        best = min(va, key=lambda x: x[1])
        ax.plot(*best, marker="*", ms=11, color=INK, ls="none", label="checkpoint kept")
        ax.annotate(f"{best[1]:.3f}", best, textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, color=INK)
        ax.set(title=title, xlabel="share of the epoch", ylabel="loss per token (lower is better)")
    axes[0].legend(frameon=False, loc="upper right")
    save(fig, "fig_learning")


def sweep():
    drift = {r["dpo_setting"]: r for r in rows("drift") if r["size"] == "1B" and r["variant"] == "A"}
    order = (("fix", "skip cut-off pairs + SFT term"), ("leash", "tighter leash (beta 0.3, SFT weight 2)"),
             ("lenmatch", "length-matched pairs (within 30%)"), ("lennorm", "length-normalized loss + SFT term"))
    fig, ax = plt.subplots(figsize=(6.4, 2.1))
    ax.axvspan(0.5, 1.5, color=BLUE, alpha=0.08, lw=0)
    ax.text(1.0, 3.62, "the gate: 0.5 to 1.5 times my length", ha="center", va="bottom", fontsize=7, color=MUTED)
    for y, (key, label) in enumerate(reversed(order)):
        d = drift[key]
        ok = d["verdict"] == "PASS"
        x = float(d["length_vs_mine"])
        ax.barh(y, x, height=0.55, color=BLUE if ok else GREY)
        ax.text(x + 0.04, y, f"{x:.2f}x, {100 * float(d['cut_off_share']):.0f}% cut off ({'passes' if ok else 'fails'})",
                va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(order)), [label for _, label in reversed(order)])
    ax.set(xlim=(0, 3.6), ylim=(-0.5, 3.9), xlabel="median answer length / my median length (1B, variant A)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_sweep")


def validation():
    val = [r for r in rows("validation_loss") if r["scope"] == "all answers"]
    names = {"1B SFT-A": "1B, SFT, variant A", "1B SFT-B": "1B, SFT, variant B", "1B SFT+DPO-A": "1B, SFT + DPO, variant A",
             "7B SFT-A": "7B, SFT, variant A", "7B SFT-B": "7B, SFT, variant B", "7B SFT+DPO-A": "7B, SFT + DPO, variant A",
             "7B SFT+DPO-B": "7B, SFT + DPO, variant B (Brady-GPT)"}
    val = sorted(val, key=lambda r: -float(r["mean_loss"]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.6), gridspec_kw={"width_ratios": [1.05, 1]})
    for y, r in enumerate(val):
        x = float(r["mean_loss"])
        a.plot(x, y, "o", ms=5.5, color=BLUE if r["size"] == "7B" else GREY)
        a.text(x + 0.012, y, f"{x:.3f}", va="center", fontsize=7.5, color=INK)
    a.set_yticks(range(len(val)), [names[r["model"]] for r in val])
    a.set(xlabel="loss on my 986 validation answers", title="Every model, same answers", xlim=(2.54, 2.80))
    a.grid(axis="y", visible=False)
    paired = [r for r in rows("validation_paired") if r["scope"] == "spoken"]
    label = {"B vs A, SFT": "variant B minus A (SFT)", "B vs A, SFT+DPO": "variant B minus A (SFT + DPO)",
             "DPO vs SFT, variant A": "DPO minus SFT (variant A)", "DPO vs SFT, variant B": "DPO minus SFT (variant B)"}
    for y, r in enumerate(reversed(paired)):
        d, lo, hi = float(r["mean_difference"]), float(r["ci95_low"]), float(r["ci95_high"])
        b.plot([lo, hi], [y, y], color=BLUE, lw=2)
        b.plot(d, y, "o", ms=5.5, color=BLUE)
        b.text(d, y + 0.22, f"{d + (1e-9 if d > 0 else -1e-9):+.3f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    b.axvline(0, color=MUTED, lw=0.8, ls="--")
    b.set_ylim(-0.5, len(paired) - 0.35)
    b.set_yticks(range(len(paired)), [label[r["comparison"]] for r in reversed(paired)])
    b.set(xlabel="paired loss difference, 618 spoken answers\n(left of 0: the first-named is better)", title="The two small effects", xlim=(-0.045, 0.03))
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig_validation")


def context():
    ctx = {r["variant"]: r for r in rows("context_test")}
    order = (("tail", "+ last 2,500 tokens of the class"), ("full", "+ whole class, before the ask (chosen)"),
             ("full-top", "+ whole class, at the very top"), ("full-tag", "whole class + voice tag repeated"),
             ("full-pcw", "whole class + all my pre-class work"))
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    for y, (key, text) in enumerate(reversed(order)):
        r = ctx[key]
        d, lo, hi = float(r["loss_vs_window"]), float(r["ci95_low"]), float(r["ci95_high"])
        c = BLUE if key == "full" else GREY
        ax.plot([lo, hi], [y, y], color=c, lw=2)
        ax.plot(d, y, "o", ms=6, color=c)
        ax.text(hi + 0.003, y, f"{d:+.3f}", va="center", fontsize=7.5, color=INK)
    ax.axvline(0, color=MUTED, lw=0.8, ls="--")
    ax.axvline(0.015, color=ORANGE, lw=0.9, ls=":")
    ax.text(0.0165, len(order) - 0.55, "limit +0.015", fontsize=7, color=MUTED, va="center")
    ax.text(0.001, -0.75, "the prompt as trained", fontsize=7, color=MUTED, va="center")
    ax.set_yticks(range(len(order)), [t for _, t in reversed(order)])
    ax.set(xlabel="loss minus the trained prompt's loss, 618 spoken validation answers (left is better)", xlim=(-0.12, 0.045), ylim=(-1.1, len(order) - 0.3))
    ax.grid(axis="y", visible=False)
    save(fig, "fig_context")


def habits():
    hab = {r["who"]: r for r in rows("habits") if r["scope"] == "spoken"}
    cols = (("like per 1,000 words", '"like"'), ("I think per 1,000 words", '"I think"'),
            ("So at sentence start per 1,000 words", '"So" starting\na sentence'), ("yeah / yep per 1,000 words", '"yeah" / "yep"'))
    who = (("Me (real answers)", "me (real answers)", BLUE), ("7B SFT+DPO-B", "Brady-GPT (sampled answers)", ORANGE),
           ("Classmates (real answers)", "my classmates (real answers)", AQUA))
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3))
    for ax, (col, title) in zip(axes, cols):
        for x, (key, label, c) in enumerate(who):
            v = float(hab[key][col])
            ax.bar(x, v, width=0.7, color=c, label=label)
            ax.text(x, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks([])
        ax.set_title(title, fontsize=8)
        ax.margins(y=0.15)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("per 1,000 words, spoken answers")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, "fig_habits")


SYSTEMS = (("base", "Pretrained only"), ("base_fewshot8", "Pretrained + 8 examples"), ("sft_B", "SFT only (variant B)"),
           ("dpo_A", "Variant A"), ("dpo_B_window", "Brady-GPT, prompt as trained"), ("dpo_B_final", "Brady-GPT, whole class in prompt"))


def test_set():
    t = load("test_scores.json")
    if not t:
        return print("  (no test_scores.json yet: fig_test, fig_metrics skipped)")
    m, comps = t["models"], t["comparisons"]
    pts = [("Pretrained only", m["base"]["window"], GREY), ("Pretrained + 8 examples", m["base"]["fewshot8"], GREY),
           ("Variant A", m["dpobest-A"]["window"], GREY), ("SFT only (variant B)", m["sft-B"]["window"], GREY),
           ("Brady-GPT", m["dpobest-B"]["window"], BLUE)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.5), gridspec_kw={"width_ratios": [1, 1.05]})
    xs = [e.get("loss_without_eos", e["loss"]) for _, e, _ in pts]
    pad = (max(xs) - min(xs)) * 0.04 + 0.004
    for y, ((name, e, c), x) in enumerate(zip(pts, xs)):
        a.plot(x, y, "o", ms=5.5, color=c)
        a.text(x + pad, y, f"{x:.3f}", va="center", fontsize=7.5, color=INK)
    a.set_yticks(range(len(pts)), [p[0] for p in pts])
    a.set(xlabel="loss on my test answers, end token left out", title="Test, scored once", ylim=(-0.6, len(pts) - 0.4),
          xlim=(min(xs) - 3 * pad, max(xs) + 9 * pad))
    a.grid(axis="y", visible=False)
    pairs = (("base window minus dpobest-B window", "Pretrained only"), ("base fewshot8 minus dpobest-B window", "Pretrained + 8 examples"),
             ("dpobest-A window minus dpobest-B window", "Variant A"), ("sft-B window minus dpobest-B window", "SFT only (variant B)"))
    shown = []
    for name, text in pairs:
        c = comps.get(name, {})
        c = c.get("without_eos") or c.get("with_eos")
        if c:
            shown.append((text, c))
    for y, (text, c) in enumerate(shown):
        lo, hi = c["ci95"]
        b.plot([lo, hi], [y, y], color=BLUE, lw=2)
        b.plot(c["difference"], y, "o", ms=5.5, color=BLUE)
        b.text(c["difference"], y + 0.2, f"{c['difference']:+.3f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    b.axvline(0, color=MUTED, lw=0.8, ls="--")
    b.set_yticks(range(len(shown)), [s[0] for s in shown])
    b.set(xlabel="its loss minus Brady-GPT's, same answers\n(right of 0: Brady-GPT is better)", title="Paired with Brady-GPT", ylim=(-0.6, len(shown) - 0.25))
    b.margins(x=0.12)
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig_test")

    det, slm = t.get("detector_auc") or {}, t.get("sounds_like_me") or {}
    if not (det and slm):
        return print("  (no detector_auc / sounds_like_me yet: fig_metrics skipped)")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.6))
    have = [(k, label) for k, label in SYSTEMS if det.get(k)]
    for y, (k, label) in enumerate(reversed(have)):
        v = det[k]
        c = BLUE if k.startswith("dpo_B") else GREY
        if v.get("ci95"):
            a.plot(v["ci95"], [y, y], color=c, lw=2)
        a.plot(v["value"], y, "o", ms=6, color=c)
        a.text(v["value"], y + 0.27, f"{v['value']:.2f}", ha="center", fontsize=7.5, color=INK)
    a.axvline(0.5, color=MUTED, lw=0.8, ls="--")
    a.set_yticks(range(len(have)), [label for _, label in reversed(have)])
    a.set(xlabel="detector AUC (0.5: cannot tell)", title="Can a classifier spot the model?",
          xlim=(0.45, 1.02), ylim=(-0.6, len(have) - 0.3))
    a.grid(axis="y", visible=False)
    sysm = slm.get("systems", {})
    have = [(k, label) for k, label in SYSTEMS if sysm.get(k)]
    for y, (k, label) in enumerate(reversed(have)):
        v = sysm[k]["value"]
        b.barh(y, v, height=0.55, color=BLUE if k.startswith("dpo_B") else GREY)
        b.text(v + 0.01, y, f"{100 * v:.0f}%", va="center", fontsize=7.5, color=INK)
    for key, text in (("mine", "my real answers"), ("classmates", "classmates' real answers")):
        if slm.get(key):
            b.axvline(slm[key]["value"], color=INK, lw=0.9, ls=":")
            b.text(slm[key]["value"], len(have) - 0.2, text, ha="center", fontsize=6.8, color=MUTED)
    b.set_yticks(range(len(have)), [""] * len(have))
    b.set(xlabel='share of answers called mine', title='The "sounds like me" classifier',
          xlim=(0, 1.05), ylim=(-0.6, len(have) + 0.2))
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig_metrics")


def like_check():
    like = load("like_check.json")
    if not like:
        return print("  (no like_check.json yet: fig_like skipped)")
    order = (("base", "Pretrained only", GREY), ("dpobest-A", "Variant A", GREY), ("sft-B", "SFT only (variant B)", GREY),
             ("dpobest-B", "Brady-GPT", BLUE))
    have = [(k, label, c) for k, label, c in order if k in like]
    fig, ax = plt.subplots(figsize=(6.0, 1.9))
    for y, (k, label, c) in enumerate(have):
        e = like[k]["like_expected_over_actual"]
        ax.plot(e["ci95"], [y, y], color=c, lw=2)
        ax.plot(e["ratio"], y, "o", ms=6, color=c)
        ax.text(e["ratio"], y + 0.27, f"{e['ratio']:.2f}", ha="center", fontsize=7.5, color=INK)
    ax.axvline(1, color=MUTED, lw=0.8, ls="--")
    ax.set_yticks(range(len(have)), [h[1] for h in have])
    ax.set(xlabel='"like"s the model expects reading my real answers / "like"s I said (1: calibrated)', ylim=(-0.6, len(have) - 0.3))
    ax.grid(axis="y", visible=False)
    save(fig, "fig_like")


def cross_validation():
    cv = load("cv_handraise.json")
    if not cv:
        return print("  (no cv_handraise.json yet: fig_cv skipped)")
    runs = {k: v for k, v in cv.items() if isinstance(v, dict) and "all classes (out-of-fold)" in v} or \
        ({"bge-small": cv} if "all classes (out-of-fold)" in cv else {})
    names = (("R", "Professor-question rule"), ("QT", "Question timing (LR)"), ("TFIDF", "TF-IDF + LR"), ("gbt", "Trees"),
             ("mlp", "Content MLP"), ("tcn", "TCN"), ("mlp_tcn_lr", "MLP + TCN (Pipeline 1's final model)"))
    colours = {"bge-small": BLUE, "bge-large": ORANGE, "bge-large-adapted": AQUA}
    fig, ax = plt.subplots(figsize=(6.4, 2.9 + 0.35 * (len(runs) - 1)))
    shown = [k for k, _ in names if any(k in r["all classes (out-of-fold)"]["models"] for r in runs.values())]
    offsets = {tag: (i - (len(runs) - 1) / 2) * 0.26 for i, tag in enumerate(runs)}
    for tag, run in runs.items():
        block = run["all classes (out-of-fold)"]
        for y, k in enumerate(shown):
            mdl = block["models"].get(k)
            if not mdl:
                continue
            yy, c = y + offsets[tag], colours.get(tag, GREY)
            if mdl.get("AP_w_ci"):
                ax.plot(mdl["AP_w_ci"], [yy, yy], color=c, lw=2)
            ax.plot(mdl["AP_w"], yy, "o", ms=5.5, color=c, label=tag if y == 0 else None)
        ax.axvline(block["random_AP_w"], color=MUTED, lw=0.8, ls="--")
    ax.text(next(iter(runs.values()))["all classes (out-of-fold)"]["random_AP_w"], len(shown) - 0.45, "random", fontsize=7, color=MUTED, ha="center")
    ax.set_yticks(range(len(shown)), [dict(names)[k] for k in shown])
    ax.set(xlabel="AP within a class, out-of-fold on every class (bars: 95% interval over classes)", ylim=(-0.6, len(shown) - 0.2))
    ax.grid(axis="y", visible=False)
    if len(runs) > 1:
        ax.legend(frameon=False, loc="lower right", title="embedding")
    save(fig, "fig_cv")


if __name__ == "__main__":
    print("drawing:")
    outputs = {test_set: ("fig_test", "fig_metrics"), like_check: ("fig_like",), cross_validation: ("fig_cv",)}
    for draw in (learning, sweep, validation, context, habits, test_set, like_check, cross_validation):
        try:
            draw()
        except Exception as e:  # noqa: BLE001  one figure must not block the paper: say so and leave its slot empty
            for stem in outputs.get(draw, ()):
                (OUT / f"{stem}.pdf").unlink(missing_ok=True)
            print(f"  FAILED {draw.__name__}: {type(e).__name__}: {e}  (its figure is left out of the paper; fix the reader here)")
