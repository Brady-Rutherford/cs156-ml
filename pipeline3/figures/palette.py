"""One palette for every diagram, coloured equation and chart of the Final Pipeline.

The roles and colours are Pipeline 2's (pipeline2/figures/palette.py, chosen there by search for
colour-blind separation and contrast on white), so the three write-ups read as one series. Four
roles are added for this pipeline: the two people and the two kinds of reference line. Identity
is always carried by a label as well, never by colour alone. figures/palette.tex defines the same
colours for LaTeX.
"""

PALETTE = {
    "cFrozen": "#4A3E46",  # pretrained weights: W, anything not trained
    "cLoraA":  "#934F00",  # LoRA matrix A
    "cLoraB":  "#B10074",  # LoRA matrix B
    "cPrompt": "#0072B2",  # context / prompt tokens x
    "cMine":   "#009E73",  # my real words
    "cModel":  "#D55E00",  # a model's own output
    "cRef":    "#4F6C54",  # a frozen reference model
    "cPolicy": "#9E0200",  # the model being trained
    "cAttn":   "#3C93AC",  # attention
    "cMLP":    "#765AD4",  # MLP
    "cProb":   "#613897",  # probabilities / the loss
    "cHand":   "#B07A00",  # the hand row and its score
}
# Chart chrome, as in Pipeline 2's notebook.
SURFACE, INK, INK2, MUTED, AXIS, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#e7e5df"
# Categorical slots, in a fixed order (Pipeline 2's notebook slots 1-4, then two more).
BLUE, ORANGE, AQUA, YELLOW, PINK, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#d55a9b", "#5f8f2f"
# The two people, the same in every chart: Brady blue, Watson orange; Pipeline 1 grey.
BRADY, WATSON, P1GREY = BLUE, ORANGE, "#8d8b86"
FILL = {"reused": "#eceae4", "new": "#cde2fb", "pending": "#fbdccd", "private": "#e4def7"}


def tint(colour, amount=0.18):
    """`colour` mixed toward white: amount 1 = the colour itself, 0 = white."""
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02X%02X%02X" % tuple(round(255 + (c - 255) * amount) for c in (r, g, b))


CHROME = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": AXIS,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110,
}
