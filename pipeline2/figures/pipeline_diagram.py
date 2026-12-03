"""Draw the Pipeline 2 diagram: figures/pipeline.png and figures/pipeline.svg.

    ../../.venv/bin/python pipeline_diagram.py        # from pipeline2/figures/

Grey boxes are reused from Pipeline 1, blue boxes are new in Pipeline 2, and orange boxes are
new steps whose result file is not in results/ yet (NEEDS below); they turn blue once it is. No
data is read: this is a drawing.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

SURFACE, INK, INK2, MUTED, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
FILL = {"reused": "#eceae4", "new": "#cde2fb", "pending": "#fbdccd"}
KEY = {"reused": "Reused from Pipeline 1", "new": "New in Pipeline 2", "pending": "New, result still to come"}

# (id, column, row, kind, text). Arrows only ever run along a row, straight down, or through
# the empty gutter between two rows, so no line crosses a box.
BOXES = [
    ("forum", 0, 0, "reused", "Forum\nclass records, events,\npolls, pre-class work"),
    ("asr", 1, 0, "reused", "Recordings\nDeepgram transcripts\non one clock"),
    ("mask", 2, 0, "reused", "Name masking\n+ privacy check"),
    ("split", 3, 0, "reused", "Split by whole class\n60 / 20 / 20 per course"),
    ("pairs", 4, 0, "new", "Ask → my answer\n+ class context\nvariants A and B"),

    ("hands", 0, 1, "reused", "Hand-raise labels\nfrom the icon\non my video tile"),
    ("base", 1, 1, "new", "OLMo 3 7B base\npretrained on web text,\nweights frozen"),
    ("sft", 2, 1, "new", "LoRA fine-tuning\n(SFT) on my answers"),
    ("dpo", 3, 1, "new", "SPIN pairs → DPO\nlength-normalized\n+ SFT term"),
    ("model", 4, 1, "new", "Brady-GPT\n7B, variant B,\nSFT + DPO"),

    ("p1", 0, 2, "pending", "Hand-raise models\nrerun 5-fold, bge-small\nvs bge-large"),
    ("gates", 1, 2, "new", "Gates\nmemorization, length,\ncopying, voice AUC"),
    ("cmp", 2, 2, "new", "Validation comparisons\n1B / 7B, A / B, SFT / DPO,\nprompt context"),
    ("test", 3, 2, "pending", "Test split, scored once\nfinal configuration,\nnamed in advance"),
    ("prompting", 4, 2, "pending", "Prompting vs fine-tuning\nbase model zero-shot\nand few-shot; \"like\" check"),
]
# A "pending" box is drawn as "new" once the result file it stands for exists.
NEEDS = {"p1": "cv_handraise.json", "test": "test_scores.json", "prompting": "test_scores.json"}
ROW_ARROWS = [("forum", "asr"), ("asr", "mask"), ("mask", "split"), ("split", "pairs"),
              ("base", "sft"), ("sft", "dpo"), ("dpo", "model"),
              ("gates", "cmp"), ("cmp", "test"), ("test", "prompting")]
DOWN_ARROWS = [("hands", "p1")]
# (from, [targets]): leave the bottom of `from`, run along the gutter below it, drop into each target.
GUTTER_ARROWS = [("asr", ["hands"]), ("pairs", ["sft"]), ("model", ["gates"])]
W, H, DX, DY = 2.5, 1.15, 3.05, 1.95


def centre(col, row):
    return col * DX + W / 2, -row * DY - H / 2


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, color=MUTED,
                                 linewidth=1.3, shrinkA=0, shrinkB=2))


def main(results=None, quiet=False):
    results = Path(results) if results is not None else Path(__file__).resolve().parent.parent / "results"
    kinds = set()
    with plt.rc_context({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 9.5}):
        _draw(results, kinds, quiet)


def _draw(results, kinds, quiet):
    fig, ax = plt.subplots(figsize=(13.6, 6.1), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    pos = {}
    for key, col, row, kind, text in BOXES:
        if kind == "pending" and (results / NEEDS[key]).exists():
            kind = "new"
        kinds.add(kind)
        x, y = col * DX, -row * DY - H
        pos[key] = (col, row)
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=0.10",
                                    facecolor=FILL[kind], edgecolor="none"))
        head, _, rest = text.partition("\n")
        ax.text(x + W / 2, y + H - 0.24, head, ha="center", va="center", color=INK, fontsize=9.8, fontweight="bold")
        ax.text(x + W / 2, y + (H - 0.36) / 2, rest, ha="center", va="center", color=INK2, fontsize=8.6, linespacing=1.25)
    for a, b in ROW_ARROWS:
        (xa, ya), (xb, yb) = centre(*pos[a]), centre(*pos[b])
        side = 1 if xb > xa else -1
        arrow(ax, (xa + side * (W / 2 + 0.06), ya), (xb - side * (W / 2 + 0.04), yb))
    for a, b in DOWN_ARROWS:
        (xa, ya), (xb, yb) = centre(*pos[a]), centre(*pos[b])
        arrow(ax, (xa, ya - H / 2 - 0.06), (xb, yb + H / 2 + 0.04))
    for a, targets in GUTTER_ARROWS:
        xa, ya = centre(*pos[a])
        gutter = ya - H / 2 - (DY - H) / 2
        xs = [centre(*pos[t])[0] for t in targets]
        ax.plot([xa, xa], [ya - H / 2 - 0.06, gutter], color=MUTED, linewidth=1.3, solid_capstyle="round")
        ax.plot([min(xs + [xa]), max(xs + [xa])], [gutter, gutter], color=MUTED, linewidth=1.3, solid_capstyle="round")
        for t, xt in zip(targets, xs):
            arrow(ax, (xt, gutter), (xt, centre(*pos[t])[1] + H / 2 + 0.04))
    for i, (kind, label) in enumerate((k, v) for k, v in KEY.items() if k in kinds):
        ax.add_patch(FancyBboxPatch((i * 3.3, 0.62), 0.34, 0.24, boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor=FILL[kind], edgecolor="none"))
        ax.text(i * 3.3 + 0.46, 0.74, label, ha="left", va="center", color=INK2, fontsize=9)
    ax.set_xlim(-0.55, 4 * DX + W + 0.1)
    ax.set_ylim(-2 * DY - H - 0.15, 1.05)
    ax.axis("off")
    out = Path(__file__).resolve().parent
    fig.savefig(out / "pipeline.png", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    fig.savefig(out / "pipeline.svg", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    if not quiet:
        print("wrote", out / "pipeline.png")


if __name__ == "__main__":
    plt.switch_backend("Agg")      # as a script: no window. Imported by the notebook, it leaves the backend alone.
    main()
