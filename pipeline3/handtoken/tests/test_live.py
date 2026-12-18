"""The debate laid out as a class stream, and the causal placing of raises (no model needed)."""

import numpy as np
import pandas as pd

from handtoken import live
from handtoken.stream import HAND

TURNS = [
    {"speaker": "watson", "text": "Hey man, so today we settle it. Brady, what is the budget for?", "segment": 1, "segment_title": "Wizards"},
    {"speaker": "brady", "text": "The budget keeps the wizard fair, I think.", "segment": 1, "segment_title": "Wizards"},
    {"speaker": "watson", "text": "Okay. But is it really fair? " + "Think about gravity for a second. " * 6, "segment": 2, "segment_title": "Best model"},
    {"speaker": "brady", "text": "Trees. Obviously trees.", "segment": 2, "segment_title": "Best model"},
]
CFG = live.LiveCfg()


def _lay():
    return live.layout(TURNS, CFG)


def test_layout_and_stream_text():
    lay = _lay()
    assert (lay["end_s"] > lay["start_s"]).all() and (lay["start_s"].diff().dropna() > 0).all()
    st = live.debate_stream(TURNS, lay, "HEAD\n", CFG)
    text = st.joined()
    assert text.index("\nProfessor:") < text.index("\nBrady:")
    assert "brady" not in text.replace("\nBrady:", "") and "hey man so today" in text      # names out, lower case
    assert text.count("[segment]") == 2 and "[minute 0]" in text
    assert (np.diff(st.emit_s) >= 0).all()
    d = st.decisions
    assert np.allclose(np.diff(d["t_s"]), 2.0) and not d["counted"].any()
    # a word is only in the stream once it has been said
    first_brady = lay.iloc[1].start_s
    assert "budget keeps" not in live.debate_stream(TURNS, lay, "", CFG).prefix(first_brady).joined()


def test_durations_override_the_speaking_rate():
    lay = live.layout(TURNS, CFG, {"0": 10.0})
    assert abs((lay.iloc[0].end_s - lay.iloc[0].start_s) - 10.0) < 1e-6


def test_hand_marker_is_placed_and_only_later_text_changes():
    lay = _lay()
    up = float(lay.iloc[2].start_s + 3)
    a = live.debate_stream(TURNS, lay, "", CFG)
    b = live.debate_stream(TURNS, lay, "", CFG, [up])
    assert b.joined().count(HAND) == 1 and a.joined().count(HAND) == 0
    assert a.prefix(up - 0.01).joined() == b.prefix(up - 0.01).joined()


def test_place_is_causal_and_uses_the_threshold():
    lay = _lay()
    seen = []

    def scorer(st):
        seen.append((float(st.emit_s.max()), st.joined().count(HAND)))
        t = st.decisions["t_s"].to_numpy()
        # high only in the long third line, peaking 6 s into it
        z = -5 + 6 * np.exp(-((t - (lay.iloc[2].start_s + 6)) ** 2) / 4)
        return pd.DataFrame({"t_s": t, "z": z, "lp_now": z})

    res = live.place(TURNS, lay, "", CFG, scorer, val_z=np.linspace(-6, 0, 1000))
    first, second = res["turns"]
    assert not first["raise"] and second["raise"]
    assert abs(second["best_t_s"] - (lay.iloc[2].start_s + 6)) <= 1.0
    assert second["hand_up_s"] <= lay.iloc[2].end_s - CFG.tail_s + 1e-6
    assert second["hand_up_s"] >= second["best_t_s"]
    assert res["hands_s"] == [second["hand_up_s"]]
    # each professor turn was scored on the class up to the end of that turn, no further
    assert seen[0][0] <= lay.iloc[0].end_s + 0.3 and seen[1][0] <= lay.iloc[2].end_s + 0.3
    assert seen[0][1] == 0 and seen[-1][1] == 1          # the final pass reads the placed marker
    assert len(res["moments"]) and {"t_s", "turn", "speaker", "z", "val_percentile"} <= set(res["moments"][0])
