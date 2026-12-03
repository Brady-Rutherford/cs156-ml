"""Every figure of Pipeline 2, as separate files and as one file: figures/all_figures.pdf.

    cd pipeline2/figures && ../../.venv/bin/python build_figure_pack.py [--results ../results] [--no-notebook]

Three kinds of figure go in:
  1. the drawings: the pipeline diagram (pipeline.png) and the math visuals (math_*.png, built
     from math_*.tex with tectonic, see topng.sh);
  2. the notebook's own figures: its code cells are run here in order and every chart they draw is
     saved as fig_<number>.png / .pdf, numbered and captioned by the caption cell that follows it.
     A figure that waits for a result file (8.1, 8.2, 9.3, 9.4) appears once that file exists;
  3. additional charts (A.1, A.2, ...) drawn below from the aggregate tables in ../results, and a
     few more (T.*, L.*, C.*) that are drawn once results/test_scores.json, like_check.json and
     cv_handraise.json exist.
all_figures.pdf has one figure per page with its number, title and a short caption; INDEX.md
lists every file. Everything comes from aggregates: no class text, no names, no ids.
Colours: palette.py (roles) and the notebook's chart chrome.
"""

import argparse
import io
import json
import re
import sys
import textwrap
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from palette import AXIS, GRID, INK, INK2, MUTED, PALETTE, SURFACE, tint  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # the notebook's categorical slots 1-4
MINE, MODEL = PALETTE["cMine"], PALETTE["cModel"]
VARIANT = {"A": BLUE, "B": ORANGE}                                          # colour follows the variant everywhere
CHROME = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": AXIS,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110,
}
RING = dict(markeredgecolor=SURFACE, markeredgewidth=2)
HABITS = ["like per 1,000 words", "I think per 1,000 words", "So at sentence start per 1,000 words", "yeah / yep per 1,000 words"]
FIGURES = []   # (number, title, caption, file stem, source)


# ----------------------------------------------------------------------------- helpers


def new(w=9.4, h=4.4, ncols=1, nrows=1, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), constrained_layout=True, **kw)
    return fig, axes


def hbars(ax, labels, values, colours, fmt="{:.3f}", xlabel="", ref=None, ref_label=None, xmin=0.0):
    """Thin horizontal bars with a value at each bar's end; `colours` one per bar or one for all."""
    y = np.arange(len(labels))[::-1]
    colours = [colours] * len(labels) if isinstance(colours, str) else colours
    ax.barh(y, values, height=0.56, color=colours, edgecolor=SURFACE, linewidth=2)
    top = max([v for v in values if np.isfinite(v)] + [ref or 0]) or 1
    for yi, v in zip(y, values):
        if np.isfinite(v):
            ax.text(v + (top - xmin) * 0.015, yi, fmt.format(v), va="center", ha="left", fontsize=9, color=INK2)
    ax.set_yticks(y, labels)
    ax.set_xlim(xmin, xmin + (top - xmin) * 1.16)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    if ref is not None:
        ax.axvline(ref, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
        if ref_label:
            ax.text(ref, -0.72, ref_label, ha="center", va="top", fontsize=8, color=INK2,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))


def forest(ax, labels, mid, lo, hi, colours, xlabel="", zero=True, fmt="{:+.3f}"):
    """A dot and a 95% interval per row."""
    y = np.arange(len(labels))[::-1]
    colours = [colours] * len(labels) if isinstance(colours, str) else colours
    for yi, m, a, b, c in zip(y, mid, lo, hi, colours):
        if np.isfinite(a) and np.isfinite(b):
            ax.plot([a, b], [yi, yi], color=c, linewidth=2, solid_capstyle="round")
        ax.plot([m], [yi], "o", color=c, markersize=8, **RING)
        ax.text(max(b if np.isfinite(b) else m, m), yi + 0.28, fmt.format(m).replace("-", "−"), fontsize=8.5, color=INK2, ha="center")
    if zero:
        ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.6, len(labels) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)


def add(number, title, caption, fig, source, stem=None):
    """Save one chart as fig_<number>.png and .pdf, and remember it for the pack and the index."""
    stem = stem or "fig_" + number.replace(".", "_")
    fig.savefig(HERE / f"{stem}.pdf")
    fig.savefig(HERE / f"{stem}.png", dpi=200)
    plt.close(fig)
    FIGURES.append((number, " ".join(title.split()), " ".join(caption.split()), stem, source))


IMAGE_TITLES = {"math_lm": "How the pretrained model turns text into next-token probabilities", "math_block": "One transformer block of OLMo 3"}


def add_image(number, title, caption, stem, source):
    if (HERE / f"{stem}.png").exists():
        FIGURES.append((number, " ".join(IMAGE_TITLES.get(stem, title).split()), " ".join(caption.split()), stem, source))


def short(text, limit=330):
    """A caption cut at a sentence end, without Markdown."""
    text = re.sub(r"\*\*|\$|`", "", " ".join(text.split()))
    text = re.sub(r"\\[a-zA-Z]+", "", text)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    return cut[:cut.rfind(". ") + 1] if ". " in cut else cut + " ..."


# ----------------------------------------------------------------------------- 1. drawings and 2. the notebook's figures


def notebook_figures(nb_path):
    """Run the notebook's code cells in order; save each chart under the number of its caption cell."""
    nb = json.loads(nb_path.read_text())
    cells = nb["cells"]
    src = lambda c: "".join(c["source"])  # noqa: E731
    caption_re = re.compile(r"\*\*Figure (\d+\.\d+)[^.]*\.\s+(.+?)\.?\*\*\s*(.*)", re.S)
    ns = {"__name__": "__notebook__"}
    import os
    os.chdir(nb_path.parent)
    images = {"pipeline_diagram": ["pipeline"], "math_figure": None}
    for i, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        code = src(cell)
        with redirect_stdout(io.StringIO()):
            try:
                exec(compile(code, f"<cell {i}>", "exec"), ns)
            except Exception as e:  # noqa: BLE001 - a broken cell must not stop the other figures
                print(f"cell {i} failed here ({e.__class__.__name__}: {e}); its figure is skipped", file=sys.stderr)
                plt.close("all")
                continue
        nxt = cells[i + 1] if i + 1 < len(cells) else None
        m = caption_re.search(src(nxt)) if nxt is not None and nxt["cell_type"] == "markdown" else None
        figs = [plt.figure(n) for n in plt.get_fignums()]
        stems = re.findall(r"math_figure\(([^)]*)\)", code)
        if stems and m:      # a drawing: the PNG files named in the call
            names = re.findall(r"'([^']+)'|\"([^\"]+)\"", stems[0])
            names = [a or b for a, b in names]
            for k, name in enumerate(names):
                number = m.group(1) + ("abcdef"[k] if len(names) > 1 else "")
                add_image(number, m.group(2), short(m.group(3)), name, f"{name}.tex (tectonic)")
        elif "pipeline_diagram" in code and m:
            add_image(m.group(1), m.group(2), short(m.group(3)), "pipeline", "pipeline_diagram.py")
        elif figs and m:
            for k, fig in enumerate(figs):
                number = m.group(1) + ("abcdef"[k] if len(figs) > 1 else "")
                add(number, m.group(2), short(m.group(3)), fig, f"notebook cell {i}")
        plt.close("all")
    os.chdir(HERE)
    plt.rcParams.update(CHROME)


# ----------------------------------------------------------------------------- 3. additional charts


def extra_charts(R):
    load = lambda name: pd.read_csv(R / f"{name}.csv")  # noqa: E731
    n = [0]

    def num():
        n[0] += 1
        return f"A.{n[0]}"

    # --- data
    d = load("data_counts").set_index("split")
    fig, (a, b) = new(10.2, 3.9, ncols=2)
    x = np.arange(len(d))
    for k, (col, lab, c) in enumerate((("classes_with_transcripts", "with a transcript", MUTED), ("classes_with_my_examples", "with an example of mine", BLUE),
                                       ("classes_with_my_spoken_answers", "with a spoken answer of mine", AQUA))):
        a.bar(x + (k - 1) * 0.26, d[col], width=0.24, color=c, edgecolor=SURFACE, linewidth=2, label=lab)
        for xi, v in zip(x, d[col]):
            a.text(xi + (k - 1) * 0.26, v + 4, f"{v:.0f}", ha="center", fontsize=8.5, color=INK2)
    a.set_xticks(x, d.index)
    a.set_title("Classes in each split")
    a.legend(fontsize=8.5, loc="upper right")
    a.grid(axis="x", visible=False)
    words = d[["my spoken (class turns), words", "my pre-class work, words", "my polls, words"]] / 1000
    bottom = np.zeros(len(d))
    for col, lab, c in zip(words.columns, ("spoken", "pre-class work", "polls"), (BLUE, ORANGE, AQUA)):
        b.bar(x, words[col], bottom=bottom, width=0.5, color=c, edgecolor=SURFACE, linewidth=2, label=lab)
        for xi, v, b0 in zip(x, words[col], bottom):
            b.text(xi, b0 + v / 2, f"{v:.0f}k", ha="center", va="center", fontsize=8.5, color="white")
        bottom += words[col].to_numpy()
    b.set_xticks(x, d.index)
    b.set_title("My words in each split (thousands)")
    b.legend(fontsize=8.5)
    b.grid(axis="x", visible=False)
    add(num(), "The data behind Brady-GPT, by split", "Left: classes with a transcript, with any example of mine, and with a spoken answer of mine. "
        "Right: my words by kind of answer. Validation and test are whole classes the model never trained on.", fig, "data_counts.csv")

    f = load("data_filters")
    fig, ax = new(8.6, 3.6)
    hbars(ax, f["what"].tolist(), f["count"].tolist(), MUTED, fmt="{:,.0f}", xlabel="count")
    add(num(), "What the data preparation dropped or matched", "Counts logged by prepare_data.py: classmates' personal disclosures and "
        "self-introductions that were dropped, graded spoken answers matched to the transcript, and polls with and without a grade.", fig, "data_filters.csv")

    # --- LoRA
    lp = load("lora_params")
    fig, (a, b) = new(10.2, 3.2, ncols=2, gridspec_kw={"width_ratios": [1.15, 1]})
    parts = lp.iloc[:2]
    hbars(a, ["attention: q, k, v, o", "MLP: gate, up, down"], parts["lora_numbers_per_block"].tolist(), [PALETTE["cAttn"], PALETTE["cMLP"]],
          fmt="{:,.0f}", xlabel="trained numbers per block (rank 16)")
    a.set_title("Where the adapters' numbers sit, in one block")
    total, allp = float(lp["total_lora_numbers"].dropna().iloc[0]), float(lp["logged_all_params"].dropna().iloc[0])
    b.barh([0], [1], height=0.35, color=tint(PALETTE["cFrozen"], 0.35), edgecolor=SURFACE)
    b.barh([0], [total / allp * 12], height=0.35, color=PALETTE["cLoraB"], edgecolor=SURFACE)
    b.text(0.5, 0.42, f"frozen: {allp - total:,.0f} numbers", ha="center", fontsize=9, color=PALETTE["cFrozen"])
    b.text(0.0, -0.5, f"trained: {total:,.0f} = {100 * total / allp:.3f}%\n(the coloured sliver, drawn 12x wider than to scale)", ha="left", va="top",
           fontsize=9, color=PALETTE["cLoraB"])
    b.set_ylim(-1.3, 0.8)
    b.set_xlim(0, 1)
    b.axis("off")
    b.set_title("Trained against frozen, whole model")
    add(num(), "The size of the fine-tune", "Left: trained LoRA numbers per block, by half of the block (42% attention, 58% MLP). "
        "Right: all 224 adapters together are 0.55% of the model's 7.3 billion numbers.", fig, "lora_params.csv")

    # --- runs
    runs = load("runs")
    r = runs[(runs.stage == "SFT") & runs["minutes"].notna()]
    fig, (a, b) = new(10.4, 3.6, ncols=2)
    cols = [tint(VARIANT[v], 0.45) if s else VARIANT[v] for v, s in zip(r.variant, r.superseded)]
    hbars(a, r["run"].tolist(), r["minutes"].tolist(), cols, fmt="{:.0f} min", xlabel="minutes on the rented GPU")
    a.set_title("Time per fine-tuning run")
    hbars(b, r["run"].tolist(), r["tokens_per_s"].tolist(), cols, fmt="{:,.0f}", xlabel="tokens per second")
    b.set_yticklabels([])
    b.set_title("Training speed")
    add(num(), "What each fine-tuning run cost", "Left: minutes per SFT run (variant A blue, variant B orange; pale bars are runs that were redone). "
        "Right: tokens per second. Variant B has about three times the rows of A, and the 7B is about four times slower than the 1B.", fig, "runs.csv")

    # --- learning curves on one axis
    lc = load("learning_curves")
    sft = lc[(lc.stage == "SFT") & ~lc.superseded]
    fig, (a, b) = new(10.6, 4.2, ncols=2)
    for (run, size, variant), g in sft.groupby(["run", "size", "variant"]):
        style = dict(color=VARIANT[variant], linewidth=2 if size == "7B" else 1.2, linestyle="-" if size == "7B" else (0, (4, 2)))
        tr, va = g[g.kind == "train"], g[g.kind == "validation"]
        a.plot(tr.epoch, tr.loss.rolling(5, min_periods=1).mean(), label=f"{size}, variant {variant}", **style)
        b.plot(va.epoch, va.loss, marker="o", markersize=6, label=f"{size}, variant {variant}", **style, **RING)
        b.text(va.epoch.iloc[-1] + 0.02, va.loss.iloc[-1], f"{va.loss.iloc[-1]:.3f}", fontsize=8.5, color=INK2, va="center")
    a.set_title("Training loss (rolling mean of 5 logged steps)")
    b.set_title("Validation loss at each evaluation")
    for ax in (a, b):
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss per answer token")
    a.legend(fontsize=8.5)
    b.set_xlim(0, 1.13)
    add(num(), "All four fine-tuning runs on shared axes", "Left: training loss. Right: validation loss, labelled at the last evaluation. Solid lines are "
        "the 7B, dashed the 1B; blue is variant A, orange variant B. B's validation set also holds classmates' answers, so its level is not "
        "comparable with A's: the comparison on my answers alone is Figure 8.3.", fig, "learning_curves.csv")

    fig, (a, b) = new(10.6, 3.9, ncols=2)
    for (run, size, variant), g in sft.groupby(["run", "size", "variant"]):
        tr = g[g.kind == "train"]
        style = dict(color=VARIANT[variant], linewidth=2 if size == "7B" else 1.2, linestyle="-" if size == "7B" else (0, (4, 2)))
        a.plot(tr.epoch, tr.mean_token_accuracy.rolling(5, min_periods=1).mean(), label=f"{size}, variant {variant}", **style)
        b.plot(tr.epoch, tr.learning_rate * 1e4, label=f"{size}, variant {variant}", **style)
    a.set_title("Share of my next tokens guessed first (training)")
    a.set_ylabel("token accuracy")
    b.set_title("Learning rate (x 0.0001): warm-up, then cosine")
    for ax in (a, b):
        ax.set_xlabel("epoch")
    a.legend(fontsize=8.5)
    add(num(), "Token accuracy and the learning-rate schedule", "Left: how often the model's single most likely next token was the one I said, "
        "during training. Right: the learning rate, 3% warm-up then a cosine decay; the 1B used twice the 7B's rate.", fig, "learning_curves.csv")

    dpo = lc[(lc.stage == "DPO") & (lc["size"] == "1B") & (lc.variant == "A")]
    fig, (a, b) = new(10.6, 4.2, ncols=2)
    palette4 = [MUTED, ORANGE, AQUA, YELLOW, BLUE]
    for (tag, g), c in zip(dpo.groupby("tag", sort=False), palette4):
        keep = not g.superseded.iloc[0]
        a.plot(g.epoch, g.loss, color=c, linewidth=2.4 if keep else 1.4, label=tag + (" (kept)" if keep else ""))
        b.plot(g.epoch, g.reward_margin, color=c, linewidth=2.4 if keep else 1.4)
    a.set_title("DPO loss on the 1B, five settings")
    a.set_ylabel("loss")
    b.set_title("Margin between my answer's and the model's gain")
    b.set_yscale("symlog", linthresh=0.01)
    b.set_ylabel("reward margin (symmetric log scale)")
    for ax in (a, b):
        ax.set_xlabel("epoch")
    handles, labs = a.get_legend_handles_labels()
    fig.legend(handles, labs, loc="outside lower center", ncols=3, fontsize=8.2)
    add(num(), "Inside the preference stage on the 1B", "Left: the training loss of each DPO setting (the levels differ because the losses "
        "are built differently). Right: the reward margin. Plain SPIN's margin runs away, which is the model learning to win on length; "
        "the length-normalized loss keeps it near zero.", fig, "learning_curves.csv")

    # --- validation
    v = load("validation_loss")
    v7 = v[v["size"] == "7B"]
    scopes = ["spoken", "pre-class work", "polls", "all answers"]
    fig, ax = new(9.2, 4.0)
    for model, g in v7.groupby("model", sort=False):
        variant, dpo_ = g.variant.iloc[0], "DPO" in g.stage.iloc[0]
        ys = [len(scopes) - 1 - scopes.index(s) + (0.12 if variant == "A" else -0.12) + (0.05 if dpo_ else -0.05) for s in g.scope]
        ax.plot(g.mean_loss, ys, "o" if not dpo_ else "D", color=VARIANT[variant], markersize=8, label=model,
                markerfacecolor=VARIANT[variant] if dpo_ else SURFACE, markeredgecolor=VARIANT[variant], markeredgewidth=2)
    ax.set_yticks(range(len(scopes)), scopes[::-1])
    ax.set_xlabel("validation loss per token (lower = the model expected my words)")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8.5, ncols=2, loc="lower right")
    add(num(), "Validation loss by kind of answer", "The four 7B models on my 986 validation answers, split by kind. Written pre-class work "
        "is the most predictable and poll answers the least; the models differ by far less than the kinds do. Hollow circles are SFT only, "
        "filled diamonds SFT + DPO.", fig, "validation_loss.csv")

    allv = v[v.scope == "all answers"].sort_values("mean_loss")
    fig, ax = new(8.6, 3.7)
    hbars(ax, allv.model.tolist(), allv.mean_loss.tolist(), [BLUE if s == "7B" else MUTED for s in allv["size"]], fmt="{:.3f}",
          xlabel="validation loss per token, all 986 answers (the axis starts at 2.4)", xmin=2.4)
    add(num(), "Model size against everything else", "Every 7B (blue) sits about 0.16 below every 1B (grey), while variant and stage move the "
        "loss by 0.01 to 0.03. The axis starts at 2.4, so bar lengths show differences, not ratios.", fig, "validation_loss.csv")

    p = load("validation_paired")
    fig, ax = new(9.4, 4.2)
    labels = [f"{c}  ({s})" for c, s in zip(p.first_minus_second, p.scope)]
    forest(ax, labels, p.mean_difference, p.ci95_low, p.ci95_high, [BLUE if s == "spoken" else MUTED for s in p.scope],
           xlabel="difference in loss, first minus second (negative = the first predicts my words better)")
    add(num(), "Paired differences on validation, both scopes", "Each row is a difference in loss on the same answers, with a 95% interval from "
        "resampling whole classes: spoken answers in blue, all answers in grey. B beats A; DPO costs about 0.014 everywhere.", fig, "validation_paired.csv")

    fm = load("four_models_spoken")
    fig, axes = new(10.6, 3.3, ncols=3)
    cols = [BLUE if "-A" in m else ORANGE for m in fm.model]
    for ax, col, title, fmt, ref in zip(axes, ("spoken_loss", "length_vs_mine", "cut_off_share"),
                                        ("Loss on my spoken answers", "Median length against mine (dashed: mine)", "Share cut off at 256 tokens"),
                                        ("{:.3f}", "{:.2f}x", "{:.0%}"), (None, 1.0, None)):
        hbars(ax, fm.model.tolist(), fm[col].tolist(), cols, fmt=fmt, ref=ref)
        ax.set_title(title)
        if ax is not axes[0]:
            ax.set_yticklabels([])
    add(num(), "The four 7B models on my 618 spoken validation answers", "Left: loss. Middle: median answer length as a multiple of mine. "
        "Right: answers that hit the 256-token limit. Variant A blue, variant B orange.", fig, "four_models_spoken.csv")

    # --- gates
    dr = load("drift")
    fig, ax = new(8.8, 4.6)
    ax.axvspan(0.5, 1.5, ymin=0, ymax=0.25 / 0.36, color=tint(MINE, 0.14), zorder=0)
    ax.text(0.53, 0.238, "passes the gate: 0.5 to 1.5 times my length, at most 25% cut off", fontsize=8.5, color=MINE, va="top")
    for _, row in dr.iterrows():
        ok = row.verdict == "PASS"
        ax.plot(row.length_vs_mine, row.cut_off_share, "o", color=VARIANT[row.variant], markersize=9 if row["size"] == "7B" else 7,
                markerfacecolor=VARIANT[row.variant] if row["size"] == "7B" else SURFACE, markeredgecolor=VARIANT[row.variant], markeredgewidth=2)
        ax.annotate(f"{row['size']} {row.variant}, {row.dpo_setting}" + ("" if ok else "  (fails)"), (row.length_vs_mine, row.cut_off_share),
                    textcoords="offset points", xytext=(7, 5 if row.variant == "A" else -11), fontsize=8, color=INK2)
    ax.set_xlim(0.4, 3.1)
    ax.set_ylim(0, 0.36)
    ax.set_xlabel("median answer length, as a multiple of mine")
    ax.set_ylabel("share of answers cut off at 256 tokens")
    add(num(), "The length gate, every model that was checked", "Each point is one model: filled for the 7B, hollow for the 1B; variant A blue, B orange. "
        "The first three DPO settings on the 1B ran long and failed; the length-normalized loss and every 7B model pass.", fig, "drift.csv")

    me = load("memorization")
    fig, ax = new(9.0, 4.4)
    labels = [f"{s} {v}, {d_}" for s, v, d_ in zip(me["size"], me.variant, me.dpo_setting)]
    y = np.arange(len(me))[::-1]
    ax.plot(100 * me.recall_train, y, "o", color=ORANGE, markersize=8, label="asks it trained on", **RING)
    ax.plot(100 * me.recall_never_seen, y, "D", color=BLUE, markersize=7, label="asks it never saw", **RING)
    ax.set_yticks(y, labels)
    ax.set_xlim(-0.05, 1.0)
    ax.set_xlabel("answers that reproduce 12 words of my real answer in a row (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8.5, loc="lower right")
    add(num(), "The memorization gate", "Share of generated answers that repeat any 12-word run of my real answer, on asks the model trained on "
        "and on asks it never saw. Both stay under half a percent for every model, so the gap the gate limits (10 points) is nowhere near.",
        fig, "memorization.csv")

    rg = load("regurgitation")
    fig, ax = new(8.6, 3.0)
    names = ["1B, 31 Oct", "1B, 1 Nov (after the first DPO)", "1B, 1 Nov (after the fix)", "7B, SFT models", "7B, final models (SFT + DPO)"]
    labels = [f"{lab}  ({int(nc):,} answers)" for lab, nc in zip(names if len(rg) == len(names) else rg.step, rg.answers_checked)]
    hbars(ax, labels, rg.answers_repeating_others.tolist(), MODEL, fmt="{:.0f}", xlabel="answers repeating 12 words of a classmate or a professor")
    ax.set_xlim(0, 4)
    add(num(), "The copying check", "Answers, out of about 3,950 per check, that repeat a 12-word passage of someone else's speech. The three hits "
        "were read by hand: each quoted a passage from the answer's own prompt. The final models have none.", fig, "regurgitation.csv")

    va_ = load("voice_auc")
    fig, ax = new(8.8, 3.1)
    forest(ax, va_.model.tolist(), va_.auc, [np.nan] * len(va_), [np.nan] * len(va_), [MINE if a_ >= 0.8 else MUTED for a_ in va_.auc],
           xlabel="AUC: chance that one of my real answers outscores one of a classmate's", zero=False, fmt="{:.3f}")
    ax.axvline(0.8, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
    ax.set_ylim(-0.6, len(va_) + 0.35)
    ax.text(0.8, len(va_) - 0.05, "pass mark 0.80", ha="center", fontsize=8.5, color=INK2)
    ax.axvline(0.5, color=AXIS, linewidth=1)
    ax.text(0.5, len(va_) - 0.05, "chance", ha="center", fontsize=8.5, color=MUTED)
    ax.set_xlim(0.45, 0.92)
    add(num(), "Does the voice score separate me from my classmates?", "AUC on 300 of my real held-out answers against 300 of my classmates'. The tag "
        "contrast of variant B passes on both model sizes; variant A's adapter-minus-base score does not.", fig, "voice_auc.csv")

    # --- habits, temperature
    h = load("habits")
    hs = h[h.scope == "spoken"]
    fig, axes = new(10.8, 3.6, ncols=4)
    who = hs.who.tolist()
    cols = [MINE if w.startswith("Me") else MUTED if w.startswith("Classmates") else (BLUE if "-A" in w else ORANGE) for w in who]
    for ax, col in zip(axes, HABITS):
        hbars(ax, [w.replace(" (real answers)", "") for w in who], hs[col].tolist(), cols, fmt="{:.1f}")
        ax.set_title(col.replace(" per 1,000 words", ""), fontsize=9.5)
        if ax is not axes[0]:
            ax.set_yticklabels([])
    fig.supxlabel("times per 1,000 words, spoken answers", fontsize=9.5, color=INK2)
    add(num(), "Four verbal habits in spoken answers", "My real answers (green), my classmates' (grey) and the four 7B models' generated answers "
        "(variant A blue, B orange). The models copy the habits that set me apart from classmates and overdo \"like\" and \"I think\".", fig, "habits.csv")

    t = load("temperature_test")
    fig, axes = new(10.8, 3.3, ncols=4)
    tw = [w.replace(" (real answers)", "") for w in t.who]
    tc = [MINE] + [tint(ORANGE, a_) for a_ in (0.5, 0.75, 1.0)]
    for ax, col, title, fmt in zip(axes, ("like per 1,000 words", "I think per 1,000 words", "distinct_word_share", "answers_in_a_loop"),
                                   ("like per 1,000 words", "I think per 1,000 words", "distinct words (share)", "answers stuck in a loop"),
                                   ("{:.1f}", "{:.1f}", "{:.3f}", "{:.0f}")):
        hbars(ax, tw, t[col].tolist(), tc, fmt=fmt)
        ax.set_title(title, fontsize=9.5)
        if ax is not axes[0]:
            ax.set_yticklabels([])
    add(num(), "The temperature test (40 held-out spoken asks)", "My real answers (green) against Brady-GPT's at three sampling temperatures "
        "(darker = hotter). At 1.0 the vocabulary and \"I think\" reach my level and loops nearly vanish; \"like\" stays about 1.5 times mine at "
        "every temperature.", fig, "temperature_test.csv")

    # --- context test
    cb = load("context_by_length")
    order = ["tail", "full", "full-top", "full-tag"]
    vc = dict(zip(order, (BLUE, ORANGE, AQUA, YELLOW)))
    bins = list(dict.fromkeys(cb.prompt_plus_answer_tokens))
    fig, ax = new(9.6, 4.4)
    for k, v_ in enumerate(order):
        g = cb[cb.variant == v_].set_index("prompt_plus_answer_tokens").reindex(bins)
        ys = np.arange(len(bins))[::-1] + (1.5 - k) * 0.17
        ax.hlines(ys, g.ci95_low, g.ci95_high, color=vc[v_], linewidth=2)
        ax.plot(g.loss_vs_window, ys, "o", color=vc[v_], markersize=7.5, label=v_, **RING)
    ax.axvline(0, color=MUTED, linewidth=1)
    counts = cb.drop_duplicates("prompt_plus_answer_tokens").set_index("prompt_plus_answer_tokens").answers
    ax.set_yticks(np.arange(len(bins))[::-1], [f"{b_} tokens\n({counts[b_]} answers)" for b_ in bins])
    ax.set_xlabel("loss against the prompt as trained (negative = the added class helps)")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8.5, title="prompt", title_fontsize=8.5, loc="lower left")
    add(num(), "Adding the class to the prompt, by prompt length", "Loss against the trained prompt for four ways of adding the class so far, with "
        "95% class-bootstrap intervals, split by the length of the whole prompt and answer. The whole class before the ask (full) is best in "
        "every bin, including past 8,192 tokens.", fig, "context_by_length.csv")

    ct = load("context_test")
    ct = ct[ct.variant != "me"]
    fig, axes = new(10.8, 3.5, ncols=4)
    cc = [MUTED if v_ == "window" else BLUE for v_ in ct.variant]
    for ax, col, title, fmt, ref in zip(axes, ("median_length_vs_mine", "cut_off_share", "answers_in_a_loop", "closer_in_meaning_to_my_answer_share"),
                                        ("length against mine (dashed: mine)", "cut off at 256 tokens", "answers stuck in a loop", "closer in meaning (dashed: chance)"),
                                        ("{:.2f}x", "{:.1%}", "{:.0f}", "{:.0%}"), (1.0, None, None, 0.5)):
        hbars(ax, ct.variant.tolist(), ct[col].tolist(), cc, fmt=fmt, ref=ref)
        ax.set_title(title, fontsize=9.5)
        if ax is not axes[0]:
            ax.set_yticklabels([])
    add(num(), "The context test: how the generated answers read", "One sampled answer per ask under each prompt (the trained prompt in grey). "
        "With more of the class in the prompt there are fewer loops and the answers are closer in meaning to mine, but somewhat longer.", fig, "context_test.csv")

    cx = load("context_crosscheck")
    fig, (a, b) = new(9.6, 3.0, ncols=2)
    hbars(a, [f"{p_} prompts ({n_})" for p_, n_ in zip(cx.prompts, cx["items"])], cx.mean_abs_gap.tolist(), BLUE, fmt="{:.4f}",
          ref=float(cx.limit_mean_abs.iloc[0]), ref_label="limit 0.01")
    a.set_title("Mean absolute gap in loss")
    forest(b, cx.prompts.tolist(), cx.mean_signed_gap, [np.nan] * 3, [np.nan] * 3, BLUE, fmt="{:+.4f}")
    lim = float(cx.limit_signed.iloc[0])
    for s in (-lim, lim):
        b.axvline(s, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
    b.set_xlim(-lim * 1.5, lim * 1.5)
    b.set_yticklabels([])
    b.set_title("Mean signed gap (limits at +/- 0.005)")
    add(num(), "Is the fast engine right on long prompts?", "vLLM against plain Transformers on the same 30 prompts, 3-4 November. Left: mean absolute "
        "difference in loss, against the limit of 0.01. Right: the signed difference, which is what could bias a paired comparison.", fig, "context_crosscheck.csv")

    fp = load("from_prose").set_index("what")["value"]
    try:
        fig, (a, b) = new(9.8, 3.1, ncols=2)
        models = ["SFT-A", "SFT-B", "DPO-A", "DPO-B"]
        dist = [float(fp[[k for k in fp.index if k.startswith("word-mix distance to me, " + m_)][0]]) for m_ in models]
        hbars(a, models, dist, [BLUE, ORANGE, BLUE, ORANGE], fmt="{:.1f}", xlabel="word-mix distance to my answers (lower = closer)")
        a.set_title("Word mix")
        picks = [(k.replace("blind picks won by ", ""), v_) for k, v_ in fp.items() if k.startswith("blind picks won by")]
        share = [int(v_.split(" of ")[0]) / int(v_.split(" of ")[1]) for _, v_ in picks]
        hbars(b, [f"{k} ({v_})" for k, v_ in picks], share, MUTED, fmt="{:.0%}", ref=0.5, ref_label="half")
        b.set_xlim(0, 1)
        b.set_title("My blind picks")
        add(num(), "Two numbers copied from the 3 November write-up", "Left: distance between each model's word mix and mine. Right: how often I picked "
            "a model's answer in blind comparisons. These were not recomputed here; the counts are small.", fig, "from_prose.csv (not recomputed)")
    except Exception as e:  # noqa: BLE001
        print(f"from_prose chart skipped: {e}", file=sys.stderr)
        plt.close("all")


# ----------------------------------------------------------------------------- charts that wait for a result file


def pending_charts(R):
    def read(name):
        p = R / f"{name}.json"
        return json.loads(p.read_text()) if p.exists() else None

    waiting = []
    order = ["base", "base_fewshot8", "sft_B", "dpo_A", "dpo_B_window", "dpo_B_final"]
    alias = {"base window": "base", "base fewshot8": "base_fewshot8", "sft-B window": "sft_B", "dpobest-A window": "dpo_A",
             "dpobest-B window": "dpo_B_window", "dpobest-B final": "dpo_B_final", "dpobest-B": "dpo_B_window", "sft-B": "sft_B", "dpobest-A": "dpo_A"}
    name = {"base": "Pretrained only", "base_fewshot8": "Pretrained + 8 examples", "sft_B": "SFT-B", "dpo_A": "DPO-A",
            "dpo_B_window": "Brady-GPT, as trained", "dpo_B_final": "Brady-GPT, final"}
    colour = {"base": MUTED, "base_fewshot8": MUTED, "sft_B": tint(ORANGE, 0.55), "dpo_A": BLUE, "dpo_B_window": ORANGE, "dpo_B_final": ORANGE}
    key = lambda k: alias.get(k, k)  # noqa: E731

    t = read("test_scores")
    if t:
        gen = {key(k): v for k, v in (t.get("generation") or {}).items()}
        have = [k for k in order if k in gen]
        if have:
            mine = gen[have[0]].get("habits_mine_per_1000", {})
            fig, axes = new(10.8, 3.6, ncols=4)
            for ax, hk in zip(axes, ("like", "I think", "So at sentence start", "yeah / yep")):
                hbars(ax, ["Me"] + [name[k] for k in have], [mine.get(hk, np.nan)] + [gen[k]["habits_per_1000"].get(hk, np.nan) for k in have],
                      [MINE] + [colour[k] for k in have], fmt="{:.1f}")
                ax.set_title(hk, fontsize=9.5)
                if ax is not axes[0]:
                    ax.set_yticklabels([])
            fig.supxlabel("times per 1,000 words, on the same test asks", fontsize=9.5, color=INK2)
            add("T.1", "Verbal habits on the test asks, every system", "My real answers (green) against one generated answer per ask from each system. "
                "Grey is the pretrained model without and with examples; orange is variant B; blue is variant A.", fig, "test_scores.json")
            fig, axes = new(10.8, 3.4, ncols=4)
            for ax, col, title, fmt, ref in zip(axes, ("length_vs_mine", "cut_off_share", "loops_share", "content_overlap"),
                                                ("length against mine (dashed: mine)", "cut off at 256 tokens", "stuck in a loop", "content words shared with mine"),
                                                ("{:.2f}x", "{:.0%}", "{:.1%}", "{:.1%}"), (1.0, None, None, None)):
                hbars(ax, [name[k] for k in have], [gen[k].get(col, np.nan) for k in have], [colour[k] for k in have], fmt=fmt, ref=ref)
                ax.set_title(title, fontsize=9.5)
                if ax is not axes[0]:
                    ax.set_yticklabels([])
            add("T.2", "How the test answers read, every system", "Length, cut-offs, loops and overlap with my real answer, for one generated answer per test ask.",
                fig, "test_scores.json")
        blocks = [(b_, lab) for b_, lab in (("voice_auc", "voice AUC: my real answers against classmates'"),
                                            ("detector_auc", "detector AUC: its answers against my real ones (0.5 = cannot tell)")) if t.get(b_)]
        if blocks:
            fig, axes = new(10.4, 3.4, ncols=len(blocks), squeeze=False)
            for ax, (b_, lab) in zip(axes[0], blocks):
                d = {key(k): v for k, v in t[b_].items() if v}
                ks = [k for k in order if k in d]
                ci = [d[k].get("ci95") or [np.nan, np.nan] for k in ks]
                forest(ax, [name[k] for k in ks], [d[k]["value"] for k in ks], [c[0] for c in ci], [c[1] for c in ci], [colour[k] for k in ks],
                       xlabel=lab, zero=False, fmt="{:.3f}")
                ax.axvline(0.5, color=AXIS, linewidth=1)
            add("T.3", "Two AUCs on the test set", "Left: whether each model's voice score separates my real test answers from my classmates'. "
                "Right: whether a simple classifier can tell a system's answers from my real ones. Intervals resample whole classes.", fig, "test_scores.json")
    else:
        waiting += ["T.1-T.3 (results/test_scores.json)"]

    lk = read("like_check")
    if lk:
        ks = [k for k in ("base", "sft-B", "dpobest-A", "dpobest-B") if k in lk]
        fig, ax = new(8.8, 3.2)
        r = [lk[k]["like_expected_over_actual"] for k in ks]
        forest(ax, [name[key(k)] if key(k) in name else k for k in ks], [x["ratio"] for x in r], [x["ci95"][0] for x in r], [x["ci95"][1] for x in r],
               [MUTED if k == "base" else BLUE if "A" in k else ORANGE for k in ks], zero=False, fmt="{:.2f}",
               xlabel="expected \"like\" tokens under my real words / the number I actually said")
        ax.axvline(1, color=MUTED, linewidth=1)
        add("L.1", "The \"like\" check", "For each model: how many \"like\" tokens it expects at the positions of my real validation answers, divided by how many "
            "are there. Near 1 means the model is calibrated on my words and the overuse builds up in free generation; above 1 means training inflated it.",
            fig, "like_check.json")
    else:
        waiting += ["L.1 (results/like_check.json)"]

    cv = read("cv_handraise")
    if cv:
        runs = {k: v for k, v in cv.items() if isinstance(v, dict) and "settings" in v} or {(cv.get("settings") or {}).get("tag", "run"): cv}
        scope = "all classes (out-of-fold)"
        labels_ = {"mlp_tcn_lr": "MLP + TCN", "tcn": "TCN", "mlp": "MLP", "gbt": "trees", "TFIDF": "TF-IDF + LR", "QT": "question timing", "R": "professor-question rule"}
        try:
            fig, ax = new(9.4, 4.4)
            rows, mids, los, his, cols = [], [], [], [], []
            for (tag, m), c in zip(runs.items(), (BLUE, ORANGE, AQUA)):
                models = m[scope]["models"]
                for mk, lab in labels_.items():
                    if mk in models:
                        rows.append(f"{lab}  [{tag}]")
                        mids.append(models[mk]["AP_w"])
                        lo, hi = models[mk].get("AP_w_ci") or [np.nan, np.nan]
                        los.append(lo)
                        his.append(hi)
                        cols.append(c)
            forest(ax, rows, mids, los, his, cols, xlabel="within-session AP, out-of-fold on every class", zero=False, fmt="{:.3f}")
            rnd = next(iter(runs.values()))[scope].get("random_AP_w")
            if rnd:
                ax.axvline(rnd, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
            add("C.1", "The hand-raise models, cross-validated", "Within-session AP of Pipeline 1's models with 5 folds over whole classes, with 95% "
                "session-bootstrap intervals; one colour per embedding. The dashed line is a model with no information.", fig, "cv_handraise.json")
        except Exception as e:  # noqa: BLE001
            print(f"cross-validation chart skipped: {e}", file=sys.stderr)
            plt.close("all")
    else:
        waiting += ["C.1 (results/cv_handraise.json)"]
    return waiting


# ----------------------------------------------------------------------------- the pack and the index


def order_key(item):
    number = item[0]
    m = re.match(r"(\d+)\.(\d+)([a-z]?)", number)
    if m:
        return (0, int(m.group(1)), int(m.group(2)), m.group(3))
    letter, _, k = number.partition(".")
    return (1 + "ATLC".index(letter[0]), int(re.sub(r"\D", "", k) or 0), 0, "")


def build_pack(out):
    from PIL import Image

    with PdfPages(out) as pdf:
        for number, title, caption, stem, _ in sorted(FIGURES, key=order_key):
            im = Image.open(HERE / f"{stem}.png").convert("RGB")
            page = plt.figure(figsize=(11, 8.5))
            page.patch.set_facecolor("white")
            page.text(0.055, 0.945, f"Figure {number}.  {title}", fontsize=13, weight="bold", color=INK, va="top")
            ax = page.add_axes([0.055, 0.15, 0.89, 0.74])
            ax.imshow(im)
            ax.set_anchor("N")
            ax.axis("off")
            page.text(0.055, 0.115, "\n".join(textwrap.wrap(caption, 150)), fontsize=9.3, style="italic", color=INK2, va="top", linespacing=1.35)
            page.text(0.945, 0.03, f"{stem}.png", fontsize=7.5, color=MUTED, ha="right")
            pdf.savefig(page, dpi=200)
            plt.close(page)
    return len(FIGURES)


def write_index(waiting):
    rows = ["# Figures of Pipeline 2", "",
            "Built by `build_figure_pack.py`: it runs the notebook's own plotting cells (numbers 2.1 to 9.4), draws the additional",
            "charts (A.*, and T.*, L.*, C.* once their result file exists) from `../results/`, and puts every figure on its own page of",
            "`all_figures.pdf`. The drawings come from `pipeline_diagram.py` and the `math_*.tex` files (`tectonic`, then `topng.sh`).",
            "Colours: `palette.py` / `palette.tex`. Charts have a `.png` and a vector `.pdf`; drawings a `.png`, `.pdf` and `.tex`.", "",
            "| Figure | File | Title | From |", "|---|---|---|---|"]
    for number, title, _, stem, source in sorted(FIGURES, key=order_key):
        rows.append(f"| {number} | `{stem}.png` | {title} | {source} |")
    rows += ["", "Shared: `palette.py`, `palette.tex` (the 11 semantic colours), `mathstyle.tex` (preamble of the math visuals), `topng.sh`."]
    have = {f[0] for f in FIGURES}
    missing = [k for k in ("8.1", "8.2", "9.3", "9.4") if k not in have]
    if waiting or missing:
        rows += ["", "Waiting for a result file: " + "; ".join(waiting + ([f"the notebook's figures {', '.join(missing)}"] if missing else []))
                 + ". Re-run this script once the file is in `../results/`."]
    (HERE / "INDEX.md").write_text("\n".join(rows) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=HERE.parent / "results")
    ap.add_argument("--notebook", type=Path, default=HERE.parent / "brady_gpt_pipeline.ipynb")
    ap.add_argument("--no-notebook", action="store_true", help="skip the notebook's own figures (faster)")
    ap.add_argument("--out", type=Path, default=HERE / "all_figures.pdf")
    args = ap.parse_args()
    plt.rcParams.update(CHROME)
    for old in HERE.glob("fig_*.p*"):
        old.unlink()
    if not args.no_notebook:
        notebook_figures(args.notebook.resolve())
    plt.rcParams.update(CHROME)
    extra_charts(args.results.resolve())
    waiting = pending_charts(args.results.resolve())
    pages = build_pack(args.out)
    write_index(waiting)
    print(f"{pages} figures -> {args.out.name} ({args.out.stat().st_size / 1e6:.1f} MB); INDEX.md written" + (f"; waiting: {waiting}" if waiting else ""))


if __name__ == "__main__":
    main()
