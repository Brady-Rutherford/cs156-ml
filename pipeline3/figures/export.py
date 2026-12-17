"""The charts as files for the paper: PDF for LaTeX, PNG for the Google Doc."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figures import charts  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
charts.SCALE = 0.84                                  # printed at the same width, so the text comes out larger
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
for n in ("hand_models", "who_said_it", "voices", "faces_ladder", "cross_person", "timeline", "video_test"):
    f = getattr(charts, n)()
    if len(f.axes) == 1:                             # the figure title is under the picture in the paper
        f.axes[0].set_title("")
    f.savefig(HERE / f"c_{n}.pdf")
    f.savefig(HERE / f"c_{n}.png", dpi=200)
