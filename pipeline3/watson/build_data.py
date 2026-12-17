"""Watson-GPT's training data: the professor's turns in class, each with what led up to it.

The Brady-GPT recipe (~/ai_lab/experiments/brady-gpt/prepare_data.py) pointed at the professor.
The target is one of his turns; the prompt is the class header, the session's readings and the
last ~350 words said before it. Rows use Brady-GPT's own TRL prompt-completion format, so its
training code loads them with a new tag and variant.

    /Users/brady/cs156-ml/.venv/bin/python pipeline3/watson/build_data.py
    ... build_data.py --roots <data root> [<data root> ...] --out <dir>
    ... build_data.py --check          # re-check the written files, build nothing

Reads, from each data root (when a class is in several, the first root that has it wins):
    scribe/raw/<cid>/{listing,class_edit_page,class,events,focused_outcomes}.json
    transcripts/*/*_ids.{json,jsonl} and *_asr.json (diarized words with their clusters)
    03_split/split.csv, tables/polls.parquet   (first root only; Pipeline 1's split and polls)
and Brady-GPT's data/sft{,_classmates}/*.jsonl, for which classes it has seen.

Writes, under --out (git-ignored):
    sft/{train,val,test}.jsonl       one row per target, Brady-GPT's row format
    context/{train,val,test}.jsonl   {"id", "class_id", "history"}: the class before each window
    split.csv                        class_id, course, date, split, seen_by_brady_gpt, reason
    stats.json                       counts only

Steps, per class taught by the professor (found by the teacher id on the class page):
1. Speaker labels are re-checked against Forum's voice events of every room. A diarization
   cluster labelled professor (or nobody) whose speech is mostly covered by other people's voice
   events is someone else's: it is relabelled to Brady or to that student. Clusters partly
   covered are "doubtful": their words stay in the context but not in targets.
2. Utterances become turns with Brady-GPT's own merging and labels (Professor, Brady, Student N,
   Speaker) and masking (names.py: classmates and staff become [NAME], Brady stays Brady).
3. Each professor turn of 8 words or more is a target; one over 250 words is cut into pieces at
   sentence ends, and each later piece has the earlier part of the turn at the end of its prompt.
4. The split is by whole class, fixed by rule (assign_splits) and guarded against reshuffles.

Nothing here prints text, names or ids: only counts.
"""

import argparse
import bisect
import hashlib
import json
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROOTS = [REPO / "pipeline1/data", REPO / "pipeline3/private/data/p1_extra"]
DEFAULT_OUT = REPO / "pipeline3/private/data/watson"
BRADY_GPT = Path(os.environ.get("BRADY_GPT_DIR", "~/ai_lab/experiments/brady-gpt")).expanduser()

TAG_WATSON = "Answer as: Professor Watson"  # parallel to common.TAG_ME / TAG_CLASSMATE
KIND = "Class discussion"                    # Brady-GPT's header kind for spoken turns
SOURCE = "class_turn"                        # Brady-GPT's source for spoken turns (see README)
SPEAKER = "watson"
PROFESSOR = "Professor"
ME = "Brady"
TEACHER_OF = "CS156"        # the course whose teacher is modelled; all his classes are used
SPLITS = ("train", "val", "test")

MIN_TURN_WORDS = 8          # prepare_data.MIN_TURN_WORDS
MAX_TARGET_WORDS = 250      # longer turns are cut into pieces of at most this many words
WINDOW_WORDS = 350          # words said before the target, newest kept
ASK = "What do you say?"

# Attribution check (step 1). Shares of a cluster's speech time covered by other people's voice
# events: Watson's own main cluster sits at 0-7% in every class, and students' clusters in the
# rooms Pipeline 1 did not read at 66-100%.
RELABEL_COVER = 0.5         # at or above: the cluster is someone else's
DOUBT_COVER = 0.2           # from here to RELABEL_COVER: doubtful, never a target
MAX_DOUBT_SHARE = 0.1       # a target may carry at most this share of doubtful words
CLOCK_MIN_COVER = 0.5       # the clock is trusted when students' own words are this well covered
CLOCK_MIN_WORDS = 200       # ...measured on at least this many of their words
PARTITION_SLACK_S = 0.05    # utterance start vs its first ASR word

TEST_CLASSES = 10           # 9-10 in the plan
VAL_CLASSES = 3             # 3-4 in the plan
SHINGLE = 12                # words: an overlap this long between target and prompt is reported

SENTENCE_END = re.compile(r"(?<=[.?!])\s+")
NAME = "[NAME]"

sys.path.insert(0, str(BRADY_GPT))
import common  # noqa: E402  Brady-GPT's settings: standard library only, safe to import anywhere


def prompt_key(prompt):
    return common.prompt_key(prompt)


# ----------------------------------------------------------------------------- Brady-GPT helpers

_BG = None


def brady_gpt():
    """prepare_data.py and names.py, imported on first use: they read the CS156 archive (rosters,
    Pipeline 1's split) at import time, so the tests, which use synthetic data, never load them."""
    global _BG
    if _BG is None:
        import names
        import prepare_data
        from oncue import config
        from oncue.events import kebab, parse_voice, spk_hash, video_clock

        config.load_env()  # the ID salt, for speaker ids (names.py loads it too)
        _BG = SimpleNamespace(pd=prepare_data, names=names, config=config, kebab=kebab,
                              parse_voice=parse_voice, spk_hash=spk_hash, video_clock=video_clock)
    return _BG


# ----------------------------------------------------------------------------- pure helpers


def merge_intervals(spans):
    """Sorted, merged (starts, ends) of [(start, end)]."""
    out = []
    for s, e in sorted((s, e) for s, e in spans if e > s):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [s for s, _ in out], [e for _, e in out]


def covered(s, e, merged):
    """Seconds of [s, e] inside the merged intervals."""
    starts, ends = merged
    i, tot = bisect.bisect_right(ends, s), 0.0
    while i < len(starts) and starts[i] < e:
        tot += min(ends[i], e) - max(starts[i], s)
        i += 1
    return tot


def line_role(u):
    if u.get("is_me"):
        return "me"
    return u.get("speaker_role") or "none"


def clean_tokens(u, words):
    """The utterance's text_clean token for each of its ASR words (None for a dropped filler).
    text_clean is the raw text minus fillers; if the counts say otherwise, the raw tokens."""
    raw = (u.get("text") or "").split()
    clean = (u.get("text_clean") or "").split()
    if len(clean) == len(raw):
        return clean
    keep = [not w.get("filler") for w in words]
    if len(clean) == sum(keep):
        it = iter(clean)
        return [next(it) if k else None for k in keep]
    return raw


def relabel(lines, words, voice):
    """Re-check who said what against voice events of every room.

    lines: the transcript's utterances, in order (they partition the ASR words);
    words: ASR words {start, end, cluster, filler}; voice: [(person, start, end)], person "me"
    for Brady, else a student's speaker id (the professor's own events left out).
    Returns (lines, counts): utterances relabelled, and split where a relabelled cluster starts
    or stops inside one; each carries `_raw` (ASR words) and `_doubt` (of them, doubtful words)."""
    counts = Counter()
    n = sum(len((u.get("text") or "").split()) for u in lines)
    if n != len(words) or not voice:
        counts["relabel_unavailable"] += 1
        return [dict(u, _raw=len((u.get("text") or "").split()), _doubt=0) for u in lines], counts
    owner_of, k = [], 0
    for u in lines:
        m = len((u.get("text") or "").split())
        if m and abs(words[k]["start"] - u["start"]) > PARTITION_SLACK_S:
            counts["partition_offsets"] += 1
        owner_of += [line_role(u)] * m
        k += m
    if counts["partition_offsets"] > len(lines) // 20:
        counts["relabel_unavailable"] += 1
        return [dict(u, _raw=len((u.get("text") or "").split()), _doubt=0) for u in lines], counts

    people = defaultdict(list)
    for person, s, e in voice:
        people[person].append((s, e))
    merged = {p: merge_intervals(v) for p, v in people.items()}
    anyone = merge_intervals([x for v in people.values() for x in v])

    # Clock check: students' and Brady's own words should sit inside their voice events.
    stu = [w for w, r in zip(words, owner_of) if r in ("student", "me")]
    dur = sum(w["end"] - w["start"] for w in stu)
    share = sum(covered(w["start"], w["end"], anyone) for w in stu) / dur if dur else 0.0
    counts["clock_check_words"] = len(stu)
    counts["clock_check_permille"] = round(1000 * share)
    if len(stu) < CLOCK_MIN_WORDS or share < CLOCK_MIN_COVER:
        counts["relabel_unavailable"] += 1
        return [dict(u, _raw=len((u.get("text") or "").split()), _doubt=0) for u in lines], counts

    # Clusters of the words labelled professor or nobody: how much of each is someone else's.
    by_cluster = defaultdict(lambda: Counter())
    word_cover = {}
    for i, (w, r) in enumerate(zip(words, owner_of)):
        if r not in ("professor", "none"):
            continue
        c = (w.get("cluster"), r)
        d = max(w["end"] - w["start"], 1e-3)
        by_cluster[c]["speech"] += d
        by_cluster[c]["other"] += covered(w["start"], w["end"], anyone)
        per = {p: covered(w["start"], w["end"], m) for p, m in merged.items()}
        per = {p: x for p, x in per.items() if x > 0}
        word_cover[i] = per
        for p, x in per.items():
            by_cluster[c]["p:" + p] += x
    verdict = {}
    for c, agg in by_cluster.items():
        share = agg["other"] / agg["speech"]
        if share >= RELABEL_COVER:
            people_cover = {k[2:]: v for k, v in agg.items() if k.startswith("p:")}
            verdict[c] = ("relabel", max(people_cover, key=people_cover.get))
        elif share >= DOUBT_COVER and c[1] == "professor":
            verdict[c] = ("doubt", None)

    # New label for every word, then utterances split into runs of one label.
    out, k = [], 0
    for u in lines:
        m = len((u.get("text") or "").split())
        idx = list(range(k, k + m))
        k += m
        old = line_role(u)
        labels, doubt = [], []
        for i in idx:
            v = verdict.get((words[i].get("cluster"), old)) if old in ("professor", "none") else None
            labels.append(v[1] if v and v[0] == "relabel" else None)
            doubt.append(bool(v and v[0] == "doubt"))
        if not any(labels):
            out.append(dict(u, _raw=m, _doubt=sum(doubt)))
            continue
        # A run of relabelled words goes to whoever's events cover it most, else the cluster's owner.
        runs, start = [], 0
        for j in range(1, m + 1):
            if j == m or (labels[j] is None) != (labels[start] is None):
                runs.append((start, j))
                start = j
        tokens = clean_tokens(u, [words[i] for i in idx])
        for a, b in runs:
            seg = idx[a:b]
            if labels[a] is None:
                fields = {}
            else:
                cover = Counter()
                for i in seg:
                    cover.update(word_cover.get(i, {}))
                person = max(cover, key=cover.get) if cover else labels[a]
                fields = ({"is_me": True, "speaker_role": "student", "speaker_id": "me"} if person == "me"
                          else {"is_me": False, "speaker_role": "student", "speaker_id": person})
                key = f"{old}_to_{'brady' if person == 'me' else 'student'}_words"
                counts[key] += len(seg)
            if len(runs) == 1:
                text = {"text": u.get("text"), "text_clean": u.get("text_clean")}
            else:
                counts["utterances_split"] += 1
                toks = [t for t in tokens[a:b] if t]
                text = {"text": " ".join((u.get("text") or "").split()[a:b]), "text_clean": " ".join(toks)}
            out.append(dict(u, **fields, **text, start=words[seg[0]]["start"], end=words[seg[-1]]["end"],
                            _raw=len(seg), _doubt=sum(doubt[a:b])))
    counts["doubtful_professor_words"] = sum(u["_doubt"] for u in out)
    counts["clusters_relabelled"] = sum(1 for v in verdict.values() if v[0] == "relabel")
    counts["clusters_doubtful"] = sum(1 for v in verdict.values() if v[0] == "doubt")
    return out, counts


def merge_turns(lines, mask_fn, timeline):
    """Copied from prepare_data.speaker_turns (~/ai_lab/experiments/brady-gpt), extended so each
    turn keeps its utterances (times, word counts, doubtful words) for cutting long turns into
    timed pieces. main() checks the turns against the original, field by field."""
    starts = [seg["t"] for seg in timeline]
    labels, turns, seg_cache = {}, [], {}
    for u in lines:
        if u["is_me"]:
            who = ME
        elif u["speaker_role"] == "professor":
            who = PROFESSOR
        elif u["speaker_role"] == "student":
            who = labels.setdefault(u["speaker_id"], f"Student {len(labels) + 1}")
        else:
            who = "Speaker"
        text = (u.get("text_clean") or u.get("text") or "").strip()
        if not text:
            continue
        i = bisect.bisect_right(starts, u["start"]) - 1
        if i not in seg_cache:
            seg_cache[i] = mask_fn(timeline[i]["title"]) if i >= 0 else None
        segment = seg_cache[i]
        utt = {"start": u["start"], "end": u["end"], "words": len(text.split()),
               "raw": u.get("_raw", len(text.split())), "doubt": u.get("_doubt", 0)}
        if turns and turns[-1]["who"] == who and turns[-1]["segment"] == segment:
            turns[-1]["text"] += " " + text
            turns[-1]["end"] = u["end"]
            turns[-1]["utts"].append(utt)
        else:
            turns.append({"who": who, "text": text, "segment": segment,
                          "start": u["start"], "end": u["end"], "utts": [utt]})
    for t in turns:
        t["text"] = mask_fn(t["text"])
    return [t for t in turns if t["text"]]


def render_history(units):
    """Copied from prepare_data.class_so_far: activity markers and `Who: text` lines."""
    out, segment = [], object()
    for u in units:
        if u["segment"] != segment:
            segment = u["segment"]
            if segment:
                out.append(f"[{segment}]")
        out.append(f"{u['who']}: {u['text']}")
    return "\n".join(out)


def split_turn(text, max_words=MAX_TARGET_WORDS):
    """Consecutive pieces of at most max_words, cut at sentence ends where possible, each about
    the same length. A sentence longer than max_words is cut mid-sentence."""
    words = text.split()
    if len(words) <= max_words:
        return [words]
    units = []
    for s in SENTENCE_END.split(text):
        s = s.split()
        while len(s) > max_words:
            units.append(s[:max_words])
            s = s[max_words:]
        if s:
            units.append(s)
    pieces, i = [], 0
    while i < len(units):
        remaining = sum(map(len, units[i:]))
        if remaining <= max_words:
            pieces.append([w for u in units[i:] for w in u])
            break
        goal = remaining / math.ceil(remaining / max_words)
        best, total = None, 0
        for j in range(i, len(units)):
            total += len(units[j])
            if total > max_words:
                break
            if best is None or abs(total - goal) < abs(best[1] - goal):
                best = (j, total)
        pieces.append([w for u in units[i:best[0] + 1] for w in u])
        i = best[0] + 1
    return pieces


def time_at(turn, offset):
    """Class time of the word at `offset` (0-based, in the turn's masked words): words spread
    evenly over their utterance. Masking can change a turn's word count a little, so offsets
    are scaled to the utterances' own counts."""
    utts = turn["utts"]
    masked = max(len(turn["text"].split()), 1)
    total = sum(u["words"] for u in utts) or 1
    c = offset * total / masked
    for u in utts:
        if c < u["words"]:
            return u["start"] + (u["end"] - u["start"]) * c / u["words"]
        c -= u["words"]
    return utts[-1]["end"]


def doubt_share(turn, first, last):
    """Share of doubtful words among the turn's masked words first..last-1."""
    utts = turn["utts"]
    masked = max(len(turn["text"].split()), 1)
    total = sum(u["words"] for u in utts) or 1
    a, b = first * total / masked, last * total / masked
    doubt, pos = 0.0, 0
    for u in utts:
        lo, hi = max(a, pos), min(b, pos + u["words"])
        if hi > lo and u["raw"]:
            doubt += (hi - lo) * u["doubt"] / u["raw"]
        pos += u["words"]
    return doubt / max(b - a, 1e-9)


def class_rows(turns, head_fn, ctx_fn, *, intro=None, drop_intro=True, counts=None):
    """Every target of one class: (row fields, internals for the checks).

    head_fn(segment) -> the header block; ctx_fn(time) -> the readings block (may be "").
    intro: a regex for intro / check-in activity titles (prepare_data.INTRO)."""
    counts = Counter() if counts is None else counts
    out = []
    for i, t in enumerate(turns):
        if t["who"] != PROFESSOR:
            continue
        n_words = len(t["text"].split())
        if n_words < MIN_TURN_WORDS:
            counts["dropped_short_turn"] += 1
            continue
        if intro is not None and t["segment"] and intro.search(t["segment"]):
            counts["intro_segment_turns"] += 1
            if drop_intro:
                counts["dropped_intro_segment"] += 1
                continue
        pieces = split_turn(t["text"])
        if len(pieces) > 1:
            counts["turns_split"] += 1
            counts["pieces_from_split_turns"] += len(pieces)
        offset = 0
        for k, piece in enumerate(pieces):
            first, offset = offset, offset + len(piece)
            if len(piece) < MIN_TURN_WORDS:
                counts["dropped_short_piece"] += 1
                continue
            if doubt_share(t, first, offset) > MAX_DOUBT_SHARE:
                counts["dropped_doubtful_attribution"] += 1
                continue
            start = time_at(t, first)
            # What came before, oldest first: earlier turns, then the earlier part of this turn.
            units = [{"who": u["who"], "words": u["text"].split(), "segment": u["segment"],
                      "turn": u, "base": 0, "start": u["start"]} for u in turns[:i]]
            if first:
                units.append({"who": PROFESSOR, "words": t["text"].split()[:first], "segment": t["segment"],
                              "turn": t, "base": 0, "start": t["start"]})
            lines, budget, m, cut = [], WINDOW_WORDS, len(units), 0
            ctx_starts = []
            while m > 0 and budget > 0:
                u = units[m - 1]
                take = min(len(u["words"]), budget)
                cut = len(u["words"]) - take          # words of unit m-1 left for the history
                lines.insert(0, f"{u['who']}: {' '.join(u['words'][cut:])}")
                ctx_starts.append(time_at(u["turn"], u["base"] + cut) if cut else u["start"])
                budget -= take
                m -= 1
            older = [{"who": u["who"], "text": " ".join(u["words"]), "segment": u["segment"]} for u in units[:m]]
            if cut:
                u = units[m]
                older.append({"who": u["who"], "text": " ".join(u["words"][:cut]), "segment": u["segment"]})
            ctx_starts += [u["start"] for u in units[:m + (1 if cut else 0)]]
            body = "\n".join(lines + ["", ASK]) if lines else ASK
            prompt = "\n\n".join(x for x in (head_fn(t["segment"]), ctx_fn(start), body) if x)
            target = " ".join(piece)
            out.append({"prompt": prompt, "completion": target, "history": render_history(older),
                        "start_s": start, "ctx_last_start_s": max(ctx_starts, default=None),
                        "piece": [k + 1, len(pieces)], "same_turn_context": bool(first),
                        "window_lines": len(lines)})
    return out, counts


def leakage(rows):
    """Counts of rows breaking the leakage rules (all must be 0): context that starts at or after
    the target, a prompt holding the target, and (reported only) 12-word overlaps."""
    c = Counter()
    for r in rows:
        last = r["ctx_last_start_s"]
        if last is not None and not last < r["start_s"]:
            c["context_not_earlier"] += 1
        if r["completion"] in r["prompt"]:
            c["prompt_contains_target"] += 1
        if r["completion"] in r["history"]:
            c["history_contains_target"] += 1
        if shingles(r["completion"]) & shingles(r["prompt"]):
            c["rows_sharing_12_words_with_prompt"] += 1
    return c


def shingles(text, n=SHINGLE):
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {hash(tuple(w[i:i + n])) for i in range(len(w) - n + 1)}


def assign_splits(classes, seen, p1_split, n_test=TEST_CLASSES, n_val=VAL_CLASSES):
    """{class_id: (split, reason)}, a pure function of its inputs.

    classes: [{"class_id", "course", "date", "pool"}], pool True for classes transcribed in the
    first data root (the ones known when the split was fixed); seen: class ids in Brady-GPT's
    training data; p1_split: {class_id: Pipeline 1's split}.
    test = Pipeline 1's validation and test classes, then the newest unseen pool classes until
    there are n_test; val = the next newest unseen, at least n_val and both courses if possible
    (at most n_val + 1); train = the rest. Classes outside the pool are train by rule, so a class
    that arrives later never moves one that is already placed."""
    pool = [c for c in classes if c["pool"]]
    courses = {c["course"] for c in pool}
    out, test, val = {}, [], []
    for c in sorted(pool, key=lambda c: (c["date"], c["class_id"])):
        p1 = p1_split.get(c["class_id"])
        if p1 in ("validation", "test"):
            if c["class_id"] in seen:
                raise SystemExit(f"a Pipeline 1 {p1} class is in Brady-GPT's training data")
            test.append(c)
            out[c["class_id"]] = ("test", f"Pipeline 1 {p1} class (Brady-GPT {'val' if p1 == 'validation' else p1})")
    rest = sorted((c for c in pool if c["class_id"] not in out and c["class_id"] not in seen),
                  key=lambda c: (c["date"], c["class_id"]), reverse=True)
    while len(test) < n_test and rest:
        c = rest.pop(0)
        test.append(c)
        out[c["class_id"]] = ("test", "newest class not seen by Brady-GPT")
    while rest and len(val) < n_val + 1 and (len(val) < n_val or not courses <= {c["course"] for c in val}):
        c = rest.pop(0)
        val.append(c)
        out[c["class_id"]] = ("val", "next newest class not seen by Brady-GPT")
    for c in classes:
        if c["class_id"] in out:
            continue
        if not c["pool"]:
            why = "added after the split was fixed (not in the first data root): train by rule"
        elif c["class_id"] in seen:
            why = "in Brady-GPT's training data"
        else:
            why = "older class not seen by Brady-GPT"
        out[c["class_id"]] = ("train", why)
    return out


# ----------------------------------------------------------------------------- data access


def load_json(path):
    path = Path(path)
    return json.load(open(path)) if path.exists() else None


def teacher_id(raw_dir):
    """The class page's teacher-user-id (listing.json, else class_edit_page.json)."""
    listing = load_json(raw_dir / "listing.json") or {}
    tid = (listing.get("class") or {}).get("teacher-user-id")
    if tid is None:
        tid = (load_json(raw_dir / "class_edit_page.json") or {}).get("teacher-user-id")
    return None if tid is None else str(tid)


def class_meta(raw_dir):
    listing = load_json(raw_dir / "listing.json") or {}
    klass = load_json(raw_dir / "class.json") or {}
    section = klass.get("section") or {}
    course = listing.get("course_code") or (section.get("course") or {}).get("course-code")
    date = str((listing.get("class") or {}).get("date") or "")[:10]
    return {"course": course, "section": listing.get("section_id") or section.get("id"), "date": date}


def discover(roots):
    """Every class bundle and transcript in the roots: {cid: {...}}, first root first."""
    found = {}
    for r, root in enumerate(roots):
        raw_root = root / "scribe/raw"
        for raw_dir in sorted(raw_root.iterdir()) if raw_root.exists() else []:
            if not (raw_dir.is_dir() and raw_dir.name.isdigit()):
                continue
            cid = int(raw_dir.name)
            c = found.setdefault(cid, {"class_id": cid, "raw": None, "transcript": None})
            if c["raw"] is None and (raw_dir / "class.json").exists():
                c.update(raw=raw_dir, raw_root=r, teacher=teacher_id(raw_dir), **class_meta(raw_dir))
        for path in sorted(root.glob("transcripts/*/*_ids.jsonl")):
            meta_path = Path(str(path)[:-1])
            if not meta_path.exists():
                continue
            meta = json.load(open(meta_path))
            cid = int(meta["class"]["id"])
            c = found.setdefault(cid, {"class_id": cid, "raw": None, "transcript": None})
            if c["transcript"] is None:
                c.update(transcript=path, meta_path=meta_path, transcript_root=r,
                         transcript_date=meta["class"].get("date"))
    return found


def brady_gpt_classes(data):
    """{split: class ids} in Brady-GPT's SFT data (its own and classmates' rows)."""
    out = defaultdict(set)
    for name in ("sft", "sft_classmates"):
        for split in SPLITS:
            path = data / name / f"{split}.jsonl"
            if not path.exists():
                continue
            for line in open(path):
                m = re.search(r'"class_id":\s*(\d+)', line)
                if m:
                    out[split].add(int(m.group(1)))
    return out


def voice_for(bg, raw_dir, meta, klass, teacher):
    """[(person, start, end)] from Forum's voice events of every room on the transcript's clock
    (Pipeline 1's own parser, as prepare_data.spoken_grades uses it); the professor left out."""
    events = load_json(raw_dir / "events.json") or []
    cal = (meta.get("alignment") or {}).get("calibration")
    if not events or not cal:
        return []
    clock = bg.video_clock(None, cal, klass)
    ev = bg.parse_voice(events, clock).dropna(subset=["start_s", "end_s"])
    me = str(bg.pd.ME_ID)
    out, hashes = [], {}
    for uid, s, e in zip(ev["user_id"], ev["start_s"], ev["end_s"]):
        uid = str(uid)
        if uid == teacher:
            continue
        if uid not in hashes:
            hashes[uid] = "me" if uid == me else bg.spk_hash(uid)
        out.append((hashes[uid], float(s), float(e)))
    return out


def info_for(bg, c, course_by_section):
    """Brady-GPT's class_info (course, masked title, focused LOs/HCs, readings, polls, masker).
    Classes outside the first root get the same fields from their own bundle."""
    pdp = bg.pd
    if (pdp.SRC / f"scribe/raw/{c['class_id']}/class.json").exists():
        info = pdp.class_info(c["class_id"])
    else:
        raw_dir = c["raw"]
        klass = bg.kebab(load_json(raw_dir / "class.json") or {})
        roster = pdp.roster_from_class(klass, pdp.ME_ID)
        page = load_json(raw_dir / "class_edit_page.json") or {}
        prep = pdp.html_text((page.get("preparatory-assignment") or {}).get("description"))
        seen = {}
        for item in load_json(raw_dir / "focused_outcomes.json") or []:  # prepare_data.focused_los
            lo = item.get("learning-outcome") or {}
            tag = lo.get("hashtag")
            if tag and tag not in seen:
                seen[tag] = pdp.mask_names(" ".join((lo.get("description") or "").split()), header=True)
        info = {"course": "", "title": pdp.mask_names(str(klass.get("title") or f"class {c['class_id']}"), header=True),
                "los": list(seen.items())[:pdp.MAX_LOS], "klass": klass,
                "masker": pdp.RosterMasker(roster.names, roster.me_names),
                "prep": pdp.clip(prep, pdp.PREP_WORDS) if len(prep.split()) > 10 else "",
                "pcw": [], "polls": [], "_context_cache": {}}
    if c["class_id"] not in pdp.SPLIT.index:
        # Pipeline 1's split.csv names the course for its classes; others take it from a class of
        # the same section, so every class of one course has the same header line.
        info["course"] = course_by_section.get(c.get("section")) or info["course"] or "Unknown course"
    return info


# ----------------------------------------------------------------------------- privacy scan


def privacy_scan(bg, rows, histories):
    """privacy_check.py's rules (names.py's needles) over every field, counts only. The first
    header line is the tag, which names the professor on purpose, so it is left out."""
    nm = bg.names
    nd = nm.needles()
    definite, ambiguous = Counter(), Counter()

    def scan(field, text):
        for kind, term, start in nd.find(text):
            common_word = kind == "name" and nm.is_common_word_name(term)
            if common_word and (field == "header" or nm.is_ambiguous(text, start, start + len(term))):
                ambiguous[field] += 1
            else:
                definite[f"{field}:{kind}"] += 1
        if field != "header":
            if nm.nickname_re():
                definite[f"{field}:short_name"] += sum(1 for _ in nm.nickname_re().finditer(text))
            definite[f"{field}:called_on"] += len(nm.unrostered_names(text))

    for r in rows:
        head, _, body = r["prompt"][0]["content"].partition("\n\n")
        scan("header", head.split("\n", 1)[1] if "\n" in head else "")
        scan("prompt", body)
        scan("answer", r["completion"][0]["content"])
    for h in histories:
        scan("history", h["history"])
    return {"definite": sum(definite.values()), "definite_by_field": {k: v for k, v in definite.items() if v},
            "ambiguous": sum(ambiguous.values()), "ambiguous_by_field": dict(ambiguous)}


# ----------------------------------------------------------------------------- checks on files


def check_outputs(out):
    """Re-read the written files: split by class, keys, and the prompt never holding its target."""
    import csv

    problems = Counter()
    assigned = {int(r["class_id"]): r["split"] for r in csv.DictReader(open(out / "split.csv"))}
    classes = {}
    for split in SPLITS:
        rows = common.read_jsonl(out / f"sft/{split}.jsonl")
        hist = {h["id"]: h for h in common.read_jsonl(out / f"context/{split}.jsonl")}
        classes[split] = {r["class_id"] for r in rows}
        for r in rows:
            content = r["prompt"][0]["content"]
            target = r["completion"][0]["content"]
            problems["wrong_split"] += assigned.get(r["class_id"]) != split
            problems["no_tag"] += not content.startswith(TAG_WATSON + "\n")
            problems["prompt_contains_target"] += target in content
            h = hist.get(prompt_key(r["prompt"]))
            problems["no_history_row"] += h is None
            if h is not None:
                problems["history_class_mismatch"] += h["class_id"] != r["class_id"]
                problems["history_contains_target"] += target in h["history"]
        problems["history_rows_without_sft_row"] += len(set(hist) - {prompt_key(r["prompt"]) for r in rows})
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                problems[f"classes_in_{a}_and_{b}"] += len(classes[a] & classes[b])
    return {k: int(v) for k, v in problems.items()}


# ----------------------------------------------------------------------------- main


def pctl(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))] if xs else None


def length_stats(xs):
    return {"median": statistics.median(xs) if xs else None, "p95": pctl(xs, 0.95)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--roots", type=Path, nargs="+", default=DEFAULT_ROOTS,
                    help="data roots, first = Pipeline 1's (its split.csv and tables are used)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--brady-gpt-data", type=Path, default=BRADY_GPT / "data")
    ap.add_argument("--resplit", action="store_true",
                    help="allow the split to differ from the existing split.csv")
    ap.add_argument("--keep-intro", action="store_true",
                    help="keep targets in intro / check-in activities (dropped by default)")
    ap.add_argument("--check", action="store_true", help="only re-check the written files")
    args = ap.parse_args()
    roots = [r.expanduser().resolve() for r in args.roots]
    if args.check:
        res = check_outputs(args.out)
        print(json.dumps(res, indent=2))
        return 1 if any(res.values()) else 0

    present = [r for r in roots if r.exists()]
    for r in roots:
        if not r.exists():
            print(f"data root missing, skipped: {r}")
    os.environ.setdefault("CS156_DIR", str(present[0]))
    if Path(os.environ["CS156_DIR"]).resolve() != present[0]:
        raise SystemExit("CS156_DIR must be the first data root (prepare_data.py reads it)")
    bg = brady_gpt()
    pdp = bg.pd
    import pandas as pd

    # Classes: every class taught by the teacher of TEACHER_OF, found by teacher id.
    found = discover(present)
    teachers = {c["teacher"] for c in found.values() if c.get("course") == TEACHER_OF and c.get("teacher")}
    if len(teachers) != 1:
        raise SystemExit(f"expected one teacher for {TEACHER_OF}, found {len(teachers)}")
    teacher = teachers.pop()
    mine = sorted((c for c in found.values() if c.get("teacher") == teacher), key=lambda c: c["class_id"])
    p1 = pd.read_csv(present[0] / "03_split/split.csv")
    p1_split = dict(zip(p1.class_id, p1.split))
    p1_date = dict(zip(p1.class_id, p1.date))
    course_by_section = {}
    for c in mine:
        if c["class_id"] in pdp.SPLIT.index:
            row = pdp.SPLIT.loc[c["class_id"]]
            course_by_section.setdefault(c.get("section"), f"{row.course_code} {row.course_title}")
    for c in mine:
        c["date"] = c.get("transcript_date") or p1_date.get(c["class_id"]) or c.get("date") or ""
        c["pool"] = c["transcript"] is not None and c.get("transcript_root") == 0

    bgc = brady_gpt_classes(args.brady_gpt_data)
    seen = bgc["train"]
    assigned = assign_splits(mine, seen, p1_split)
    split_rows = [{"class_id": c["class_id"], "course": c["course"], "date": c["date"],
                   "split": assigned[c["class_id"]][0], "seen_by_brady_gpt": c["class_id"] in seen,
                   "reason": assigned[c["class_id"]][1]
                   + ("" if c["transcript"] else "; not transcribed yet, no rows")} for c in mine]
    old_path = args.out / "split.csv"
    if old_path.exists() and not args.resplit:
        old = pd.read_csv(old_path)
        moved = sum(1 for cid, s in zip(old.class_id, old.split)
                    if cid in assigned and assigned[cid][0] != s)
        if moved:
            raise SystemExit(f"{moved} classes would change split; rerun with --resplit if intended")

    stats = {"classes": {}, "relabel": {}, "per_class": {}, "drops": Counter(), "turn_check_mismatches": 0}
    rows = {s: [] for s in SPLITS}
    internals = {s: [] for s in SPLITS}
    for c in mine:
        cid = c["class_id"]
        if c["transcript"] is None:
            continue
        split = assigned[cid][0]
        meta = json.load(open(c["meta_path"]))
        lines = [json.loads(x) for x in open(c["transcript"]) if x.strip()]
        # Kept in file order, as prepare_data.py reads them; the leakage check catches any disorder.
        stats["drops"]["utterances_out_of_order"] += sum(b["start"] < a["start"] for a, b in zip(lines, lines[1:]))
        info = info_for(bg, c, course_by_section)
        asr = load_json(str(c["meta_path"]).replace("_ids.json", "_asr.json")) or {}
        voice = voice_for(bg, c["raw"], meta, info["klass"], teacher) if c["raw"] else []
        lines, rc = relabel(lines, asr.get("words") or [], voice)
        stats["relabel"][str(cid)] = dict(rc)

        def mask_fn(text, masker=info["masker"]):
            return pdp.mask(masker, text)

        timeline = meta.get("timeline") or []
        turns = merge_turns(lines, mask_fn, timeline)
        ref = pdp.speaker_turns(lines, info["masker"], timeline)
        stats["turn_check_mismatches"] += len(ref) != len(turns) or any(
            (a["who"], a["text"], a["segment"], a["start"], a["end"])
            != (b["who"], b["text"], b["segment"], b["start"], b["end"]) for a, b in zip(ref, turns))
        stats["turn_check_mismatches"] += sum(
            render_history([{"who": t["who"], "text": t["text"], "segment": t["segment"]} for t in turns[:j]])
            != pdp.class_so_far(turns, j) for j in (0, len(turns) // 2, len(turns)))

        def head_fn(segment, info=info):
            return pdp.header(TAG_WATSON, KIND, info, segment)

        def ctx_fn(at, info=info):
            return pdp.context(info, my_pcw=False, at=at)

        counts = Counter()
        built, counts = class_rows(turns, head_fn, ctx_fn, intro=pdp.INTRO, drop_intro=not args.keep_intro,
                                   counts=counts)
        counts["professor_turns"] = sum(t["who"] == PROFESSOR for t in turns)
        counts["professor_words"] = sum(len(t["text"].split()) for t in turns if t["who"] == PROFESSOR)
        counts["disclosure_pattern_targets"] = sum(bool(pdp.DISCLOSURE.search(b["completion"])) for b in built)
        stats["drops"].update({k: v for k, v in counts.items() if k.startswith("dropped_") or k in (
            "turns_split", "pieces_from_split_turns", "intro_segment_turns", "disclosure_pattern_targets")})
        los = [t for t, _ in info["los"]]
        for b in built:
            row = {"prompt": [{"role": "user", "content": b["prompt"]}],
                   "completion": [{"role": "assistant", "content": b["completion"]}],
                   "source": SOURCE, "speaker": SPEAKER, "class_id": int(cid), "los": los,
                   "grade": None, "grade_z": None, "piece": b["piece"], "start_s": round(b["start_s"], 2)}
            rows[split].append(row)
            internals[split].append(dict(b, class_id=cid))
        stats["per_class"][str(cid)] = {"split": split, "course": c["course"], "rows": len(built),
                                        "target_words": sum(len(b["completion"].split()) for b in built),
                                        "professor_turns": counts["professor_turns"],
                                        "professor_words": counts["professor_words"]}

    # Leakage guard: hard stop before anything is written.
    leak = Counter()
    for s in SPLITS:
        leak.update(leakage(internals[s]))
    if leak["context_not_earlier"] or leak["prompt_contains_target"] or leak["history_contains_target"]:
        raise SystemExit(f"leakage check failed: {dict(leak)}")
    if stats["turn_check_mismatches"]:
        raise SystemExit(f"turns differ from prepare_data.speaker_turns in {stats['turn_check_mismatches']} checks")

    # Write.
    histories = {}
    for s in SPLITS:
        histories[s] = [{"id": prompt_key(r["prompt"]), "class_id": r["class_id"], "history": b["history"]}
                        for r, b in zip(rows[s], internals[s])]
        if len({h["id"] for h in histories[s]}) != len(histories[s]):
            raise SystemExit(f"duplicate prompt ids in {s}")
        common.write_jsonl(args.out / f"sft/{s}.jsonl", rows[s])
        common.write_jsonl(args.out / f"context/{s}.jsonl", histories[s])
    pd.DataFrame(split_rows).to_csv(args.out / "split.csv", index=False)

    # Stats: counts only.
    by_split = {}
    for s in SPLITS:
        t_len = [len(r["completion"][0]["content"].split()) for r in rows[s]]
        p_len = [len(r["prompt"][0]["content"].split()) for r in rows[s]]
        cls = {r["class_id"] for r in rows[s]}
        by_split[s] = {
            "classes": len([x for x in split_rows if x["split"] == s]),
            "classes_with_rows": len(cls),
            "classes_by_course": dict(Counter(x["course"] for x in split_rows if x["split"] == s)),
            "classes_seen_by_brady_gpt": sum(x["seen_by_brady_gpt"] for x in split_rows if x["split"] == s),
            "rows": len(rows[s]), "rows_by_course": dict(Counter(stats["per_class"][str(r["class_id"])]["course"]
                                                               for r in rows[s])),
            "target_words": sum(t_len), "prompt_words": sum(p_len),
            "target_len": length_stats(t_len), "prompt_len": length_stats(p_len),
            "rows_from_split_turns": sum(r["piece"][1] > 1 for r in rows[s]),
            "rows_with_mask_in_target": sum(NAME in r["completion"][0]["content"] for r in rows[s]),
            "rows_with_mask_in_prompt": sum(NAME in r["prompt"][0]["content"] for r in rows[s]),
            "history_words": sum(len(h["history"].split()) for h in histories[s]),
        }
    allr = [r for s in SPLITS for r in rows[s]]
    t_all = [len(r["completion"][0]["content"].split()) for r in allr]
    p_all = [len(r["prompt"][0]["content"].split()) for r in allr]
    stats.update({
        "by_split": by_split,
        "all": {"rows": len(allr), "target_words": sum(t_all), "target_len": length_stats(t_all),
                "prompt_len": length_stats(p_all),
                "rows_with_mask_in_target": sum(NAME in r["completion"][0]["content"] for r in allr),
                "rows_with_mask_in_prompt": sum(NAME in r["prompt"][0]["content"] for r in allr)},
        "classes": {"taught_by_the_professor": len(mine), "transcribed": sum(c["transcript"] is not None for c in mine),
                    "seen_by_brady_gpt_train": len(seen & {c["class_id"] for c in mine}),
                    "in_brady_gpt_val": len(bgc["val"] & {c["class_id"] for c in mine}),
                    "in_brady_gpt_test": len(bgc["test"] & {c["class_id"] for c in mine}),
                    "by_course": dict(Counter(c["course"] for c in mine))},
        "drops": dict(stats["drops"]),
        "leakage": dict(leak),
        "privacy": privacy_scan(bg, allr, [h for s in SPLITS for h in histories[s]]),
        "files_bytes": {str(p.relative_to(args.out)): p.stat().st_size
                        for p in sorted(args.out.rglob("*")) if p.is_file() and p.name != "stats.json"},
        "settings": {"min_turn_words": MIN_TURN_WORDS, "max_target_words": MAX_TARGET_WORDS,
                     "window_words": WINDOW_WORDS, "relabel_cover": RELABEL_COVER, "doubt_cover": DOUBT_COVER,
                     "max_doubt_share": MAX_DOUBT_SHARE, "drop_intro": not args.keep_intro},
    })
    stats["checks"] = check_outputs(args.out)
    json.dump(stats, open(args.out / "stats.json", "w"), indent=2, default=int)
    summary = {k: stats[k] for k in ("classes", "all", "drops", "leakage", "privacy", "checks")}
    summary["by_split"] = {s: {k: v for k, v in d.items()} for s, d in by_split.items()}
    print(json.dumps(summary, indent=2, default=int))
    bad = stats["privacy"]["definite"] or any(stats["checks"].values())
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
