"""The stream is causal, ordered, and gives every counted moment its own position."""

import numpy as np
import pytest

from oncue import causal, config as p1, text as p1text

from handtoken import encode, stream


def test_phrases_are_pipeline1_callons():
    for p in stream.PHRASES:
        assert p1.CALLON_RE.fullmatch(" ".join(p)), p


def test_callon_filter_matches_pipeline1_without_gaps():
    rng = np.random.default_rng(0)
    vocab = sorted({w for p in stream.PHRASES for w in p} | {"so", "the", "loss", "we", "it"})
    for _ in range(300):
        toks = list(rng.choice(vocab, size=int(rng.integers(1, 25))))
        avail = np.cumsum(rng.uniform(0.1, 0.4, len(toks)))          # never a 1.5 s gap
        keep, release = stream.callon_filter(toks, avail, np.zeros(len(toks), int))
        assert (keep == ~p1text.callon_mask(toks)).all(), toks
        assert (release >= avail - 1e-12).all()
        assert (np.diff(release[keep]) >= -1e-12).all()


def test_callon_is_not_removed_across_a_long_gap_or_a_speaker_change():
    keep, rel = stream.callon_filter(["go", "ahead"], np.array([1.0, 5.0]), [0, 0])
    assert keep.all() and rel[0] == pytest.approx(1.0 + stream.HOLD_S)
    keep, rel = stream.callon_filter(["go", "ahead"], np.array([1.0, 1.2]), [0, 1])
    assert keep.all() and rel[0] == pytest.approx(1.2)


def test_held_word_is_released_by_the_next_word():
    keep, rel = stream.callon_filter(["i", "think"], np.array([1.0, 1.3]), [0, 0])
    assert keep.all() and rel.tolist() == pytest.approx([1.3, 1.3])


def test_order_and_positions(streams):
    n_counted = n_pos = 0
    for st in streams:
        assert (np.diff(st.emit_s) >= 0).all()
        d = st.decisions
        c = d[d["counted"]]
        n_counted, n_pos = n_counted + len(c), n_pos + int((c["y"] == 1).sum())
        assert (c["item"] >= 0).all()
        assert c["item"].is_unique                       # one position per counted moment
        known = st.emit_s[c["item"].to_numpy()]
        assert (known <= c["t_s"].to_numpy() + 1e-9).all()
        nxt = np.minimum(c["item"].to_numpy() + 1, len(st) - 1)
        later = (st.emit_s[nxt] > c["t_s"].to_numpy()) | (nxt == c["item"].to_numpy())
        assert later.all()                               # nothing known at t comes after it
    assert n_counted > 300 and n_pos > 0


def test_no_names_or_callons_in_text(streams):
    for st in streams:
        body = st.joined()
        assert "[NAME]" not in body and "[ME]" not in body and "[name]" not in body


def test_stream_is_causal(classes, streams):
    """Rebuilding the stream from tables cut off at t gives exactly the stream up to t."""
    rng = np.random.default_rng(1)
    for c, full in zip(classes, streams):
        t_end = float(c["points"]["t_s"].max())
        for t in np.r_[rng.uniform(30, t_end, 12), [t_end * 0.5]]:
            cut = causal.truncate(c["tables"], float(t))
            cut["classes"] = c["tables"]["classes"]
            pts = c["points"][c["points"]["t_s"] <= t]
            part = stream.build(c["cid"], cut, pts, materials=c["materials"]).prefix(t)
            want = full.prefix(t)
            assert part.text == want.text, f"class {c['cid']} at t={t:.1f}"
            assert list(part.kind) == list(want.kind)
            assert np.allclose(part.emit_s, want.emit_s)
            assert (part.decisions["item"].to_numpy() == want.decisions["item"].to_numpy()).all()


def test_hand_marker_follows_the_raise(classes, streams):
    """A marker appears only once the live detector has confirmed the hand, so it can never
    sit before a moment that is still waiting for that raise."""
    for c, st in zip(classes, streams):
        ups = st.emit_s[st.kind == "hand"]
        pts = c["points"]
        pos = pts[(pts[stream.LABEL] == 1) & pts["at_risk"]]
        for t in pos["t_s"]:
            window = (ups > t - 1e-9) & (ups <= t + p1.G_S)
            assert not window.any()


def test_encoding_keeps_the_prefix_property(classes, streams, tokenizer):
    k = max(range(len(streams)), key=lambda i: int(streams[i].decisions["counted"].sum()))
    c, st = classes[k], streams[k]
    a = encode.encode(st, tokenizer)
    cnt = a["dec_counted"]
    assert (np.diff(a["dec_pos"][cnt]) > 0).all()
    assert len(a["ids"]) == len(a["wclass"]) == len(a["emit"])
    assert (a["emit"][a["dec_pos"]] <= a["dec_t"] + 1e-3).all()
    t = float(a["dec_t"][cnt][len(a["dec_t"][cnt]) // 2])
    part = encode.encode(st.prefix(t), tokenizer)
    n = len(part["ids"])
    assert n == a["dec_pos"][a["dec_t"] == t][0] + 1
    assert (a["ids"][:n] == part["ids"]).all()
    s = encode.summary(c["cid"], a)
    assert s["distinct_counted_pos"] == s["n_counted"]
    assert s["n_hand"] == len(a["hand_pos"]) and (a["ids"][a["hand_pos"]] ==
                                                  encode.marker_ids(tokenizer)["hand_first"]).all()
