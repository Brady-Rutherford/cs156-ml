"""One palette for every diagram, coloured equation and chart of Pipeline 2.

Semantic names, used identically everywhere (figures/palette.tex defines the same colours for
LaTeX / TikZ). Chosen by search, not by eye: every pair of roles that appears together in a
picture is at least 8 apart in OKLab x 100 under simulated protanopia and deuteranopia and at
least 14 apart in normal vision, and every colour has a contrast of at least 3.4 : 1 on white, so
coloured symbols in an equation stay readable (also in greyscale: identity is always carried by
the symbol or label as well, never by colour alone).
"""

PALETTE = {
    "cFrozen": "#4A3E46",  # pretrained weights: W, theta_0, anything not trained
    "cLoraA":  "#934F00",  # LoRA matrix A (r x d_in), trained
    "cLoraB":  "#B10074",  # LoRA matrix B (d_out x r), trained
    "cPrompt": "#0072B2",  # context / prompt tokens x
    "cMine":   "#009E73",  # my real answer y; "chosen" in DPO
    "cModel":  "#D55E00",  # the model's own answer; "rejected" in DPO
    "cRef":    "#4F6C54",  # the frozen reference model in DPO
    "cPolicy": "#9E0200",  # the model being trained
    "cAttn":   "#3C93AC",  # attention half of a transformer block
    "cMLP":    "#765AD4",  # MLP half of a transformer block
    "cProb":   "#613897",  # probabilities / the loss
}
MEANING = {
    "cFrozen": "frozen pretrained weights", "cLoraA": "LoRA matrix A", "cLoraB": "LoRA matrix B",
    "cPrompt": "prompt / context tokens", "cMine": "my real answer (chosen)",
    "cModel": "the model's own answer (rejected)", "cRef": "frozen reference model",
    "cPolicy": "the model being trained", "cAttn": "attention", "cMLP": "MLP", "cProb": "probability / loss",
}
# Chart chrome (the notebook's existing tokens): surface, primary / secondary / muted ink, axis.
SURFACE, INK, INK2, MUTED, AXIS, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#e7e5df"

globals().update(PALETTE)


def tint(colour, amount=0.18):
    """`colour` mixed toward white: amount 1 = the colour itself, 0 = white. For fills behind text."""
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02X%02X%02X" % tuple(round(255 + (c - 255) * amount) for c in (r, g, b))


def tex(name, body):
    r"""`body` wrapped for Markdown / MathJax: \color{#hex}{body} (Jupyter, Colab, VS Code)."""
    return r"{\color{%s}{%s}}" % (PALETTE[name], body)
