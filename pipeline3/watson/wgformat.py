"""The two training prompt formats, rendered and parsed. Standard library only.

Brady-GPT (brady-gpt/prepare_data.py: header, context, with_context, find_ask, answer_examples),
one spoken answer:

    Answer as: Brady
    Class discussion in <course> - <title>
    Activity: <segment>                      (when the moment had one)
    Focused LOs/HCs:                         (when the class had them)
    - <tag>: <description>

    Readings and pre-class instructions: <first 200 words>
    My pre-class work: ...                   (optional)
    On screen (poll): ...                    (optional)

    Class so far:                            (only in the `full` variant: eval_context.insert_history)
    [<segment>]
    Professor: ...

    Professor: <the ask: the last 150 words of the professor turn it answers>
    <Who>: <the replies since, newest 200 words>

    What do you say?

Watson-GPT (watson/build_data.py: class_rows), one of his turns: the same header with his tag,
the readings block, then the last ~350 words said before his turn as `Who: text` lines (the
oldest may start mid-turn), then `What do you say?` (just that, when nothing was said yet).

Speaker labels are Professor, Brady, Student N and Speaker. parse_prompt() takes a prompt apart
and checks it against these rules; render(parse(x)) == x for every well-formed prompt. The
functions below that build prompts are copies of the builders' own (named on each), so a
generated prompt is laid out exactly like a training prompt.
"""

from __future__ import annotations

import re

ASK = "What do you say?"
KIND = "Class discussion"
LOOKBACK_TURNS, ASK_WORDS, BETWEEN_WORDS = 6, 150, 200     # prepare_data.py
PREP_WORDS, MY_PCW_WORDS = 200, 300                        # prepare_data.py
WINDOW_WORDS = 350                                         # build_data.py
SPEAKER = re.compile(r"^(Professor|Brady|Student \d+|Speaker): ")
CTX_PREFIXES = ("Readings and pre-class instructions: ", "My pre-class work: ", "On screen (poll): ")
SENTENCE_END = re.compile(r"(?<=[.?!])\s+")                # build_data.SENTENCE_END


class FormatError(ValueError):
    pass


def clip(text, words):
    """prepare_data.clip."""
    w = text.split()
    return " ".join(w[:words]) + (" …" if len(w) > words else "")


def header(tag, course, title, activity=None, los=()):
    """prepare_data.header (kind "Class discussion")."""
    lines = [tag, f"{KIND} in {course} - {title}"]
    if activity:
        lines.append(f"Activity: {activity}")
    if los:
        lines.append("Focused LOs/HCs:")
        lines += [f"- {t}: {d}" if d else f"- {t}" for t, d in los]
    return "\n".join(lines)


def context(readings="", pcw="", poll="", extra=""):
    """prepare_data.context: the readings (first 200 words), optionally pre-class work and a poll.
    `extra` (the debate's engagement instruction, placement "readings") goes after the clipped
    readings, so the 200-word clip can never cut it off."""
    parts = []
    if readings and len(readings.split()) > 10:
        parts.append(f"Readings and pre-class instructions: {clip(readings, PREP_WORDS)}" + (f" {extra}" if extra else ""))
    if pcw:
        parts.append("My pre-class work: " + clip(pcw, MY_PCW_WORDS))
    if poll:
        parts.append(f"On screen (poll): {poll}")
    return "\n".join(parts)


def with_context(head, ctx, body):
    """prepare_data.with_context."""
    return "\n\n".join(x for x in (head, ctx, body) if x)


def find_ask(turns, i):
    """prepare_data.find_ask: the professor turn that turn i answers (the latest one with a
    question in the lookback, else the latest), or None."""
    window = range(i - 1, max(-1, i - 1 - LOOKBACK_TURNS), -1)
    profs = [j for j in window if turns[j]["who"] == "Professor"]
    if not profs:
        return None
    return next((j for j in profs if "?" in turns[j]["text"]), profs[0])


def render_history(turns, segment=None):
    """prepare_data.class_so_far: an `[activity]` marker wherever the activity changes, then
    `Who: text` lines. A turn's activity is its "activity" key, else `segment`."""
    out, cur = [], object()
    for t in turns:
        seg = t.get("activity", segment)
        if seg != cur:
            cur = seg
            if seg:
                out.append(f"[{seg}]")
        out.append(f"{t['who']}: {t['text']}")
    return "\n".join(out)


def insert_history(content, block):
    """eval_context.insert_history (not `top`): `Class so far:` before the body."""
    if not block:
        return content
    k = content.find("\n\nProfessor: ")
    return content if k < 0 else f"{content[:k]}\n\nClass so far:\n{block}{content[k:]}"


def brady_body(turns, i):
    """prepare_data.answer_examples' body for an answer at position i: the ask and replies since."""
    j = find_ask(turns, i)
    if j is None:
        raise FormatError("Brady's prompt needs a professor turn to answer")
    ask = " ".join(turns[j]["text"].split()[-ASK_WORDS:])
    between, budget = [], BETWEEN_WORDS
    for c in reversed(turns[j + 1:i]):
        budget -= len(c["text"].split())
        if budget < 0:
            break
        between.insert(0, f"{c['who']}: {c['text']}")
    return "\n".join([f"Professor: {ask}", *between, "", ASK]), j


def watson_body(turns, i):
    """build_data.class_rows' body for a turn at position i: the last ~350 words said, oldest first."""
    lines, budget, m = [], WINDOW_WORDS, i
    while m > 0 and budget > 0:
        w = turns[m - 1]["text"].split()
        take = min(len(w), budget)
        lines.insert(0, f"{turns[m - 1]['who']}: {' '.join(w[len(w) - take:])}")
        budget -= take
        m -= 1
    return "\n".join(lines + ["", ASK]) if lines else ASK


ENGAGE_PLACEMENTS = ("none", "ask", "activity", "readings")


def engage(content_parts, placement, text):
    """The debate's engagement instruction, off the training distribution wherever it goes:
    "activity": appended to the header's Activity line; "readings": after the readings;
    "ask": its own block just before the final ask line. Returns (activity, extra readings, ask block)."""
    activity, = content_parts
    if not text or placement in (None, "none"):
        return activity, "", ""
    if placement == "activity":
        return (f"{activity} {text}" if activity else text), "", ""
    if placement == "readings":
        return activity, text, ""
    if placement == "ask":
        return activity, "", text
    raise ValueError(f"unknown placement {placement!r}")


def with_ask_block(content, block):
    """`block` as its own paragraph before the final `What do you say?`."""
    if not block:
        return content
    assert content.endswith(ASK)
    head = content[:-len(ASK)].rstrip("\n")
    return f"{head}\n\n{block}\n\n{ASK}" if head else f"{block}\n\n{ASK}"


def brady_prompt(session, turns, i, full=True, tag="Answer as: Brady", placement=None, instruction=""):
    """Brady-GPT's prompt for an answer at position i; `full` adds the class before the ask, as
    Pipeline 2's final configuration did. `placement`/`instruction`: the debate's engagement line."""
    body, j = brady_body(turns, i)
    activity, extra, block = engage((session.get("activity"),), placement, instruction)
    head = header(tag, session["course"], session["title"], activity, session.get("los", ()))
    content = with_context(head, context(session.get("study_guide", ""), session.get("brady_pcw", ""), extra=extra), body)
    if full:
        content = insert_history(content, render_history(turns[:j], session.get("activity")))
    return with_ask_block(content, block)


def watson_prompt(session, turns, i, tag="Answer as: Professor Watson", placement=None, instruction=""):
    activity, extra, block = engage((session.get("activity"),), placement, instruction)
    head = header(tag, session["course"], session["title"], activity, session.get("los", ()))
    return with_ask_block(with_context(head, context(session.get("study_guide", ""), extra=extra), watson_body(turns, i)),
                          block)


def parse_prompt(content, instruction=None):
    """A training-format prompt taken apart: {"tag", "course_title", "activity", "los", "context",
    "history", "dialogue", "instruction"}. Raises FormatError on anything a training prompt never
    has, except, when `instruction` is given, exactly that text as its own block before the ask
    (the debate's "ask" placement)."""
    parts = content.split("\n\n")
    if parts[-1] != ASK:
        raise FormatError("does not end with the ask line")
    found = None
    if instruction and len(parts) >= 2 and parts[-2] == instruction:
        found = parts.pop(-2)
    head = parts[0].split("\n")
    if len(head) < 2 or not head[1].startswith(f"{KIND} in "):
        raise FormatError("no 'Class discussion in ...' line after the tag")
    out = {"tag": head[0], "course_title": head[1][len(KIND) + 4:], "activity": None, "los": [],
           "context": [], "history": None, "dialogue": [], "instruction": found}
    rest = head[2:]
    if rest and rest[0].startswith("Activity: "):
        out["activity"] = rest.pop(0)[len("Activity: "):]
    if rest:
        if rest[0] != "Focused LOs/HCs:" or not all(x.startswith("- ") for x in rest[1:]):
            raise FormatError("unexpected header lines")
        out["los"] = [x[2:] for x in rest[1:]]
    middle = parts[1:-1]
    order = []
    for block in middle:
        lines = block.split("\n")
        if all(x.startswith(CTX_PREFIXES) for x in lines):
            kind = "context"
            out["context"] = lines
        elif block.startswith("Class so far:\n"):
            kind = "history"
            out["history"] = block[len("Class so far:\n"):]
        elif all(SPEAKER.match(x) for x in lines):
            kind = "dialogue"
            out["dialogue"] = [tuple(x.split(": ", 1)) for x in lines]
        else:
            raise FormatError("a block that is neither context, class so far, nor dialogue")
        order.append(kind)
    if order != sorted(order, key=["context", "history", "dialogue"].index) or len(set(order)) != len(order):
        raise FormatError("blocks out of order or repeated")
    return out


def check_persona(parsed, persona, tags):
    """The persona-specific rules: the tag; Brady's dialogue opens with the professor's ask;
    the class-so-far block only for Brady (Pipeline 2's `full`); pre-class work only for Brady."""
    if parsed["tag"] != tags[persona]:
        raise FormatError("wrong tag")
    if persona == "brady":
        if not parsed["dialogue"] or parsed["dialogue"][0][0] != "Professor":
            raise FormatError("Brady's dialogue must open with the professor's ask")
    else:
        if parsed["history"] is not None or any(x.startswith("My pre-class work: ") for x in parsed["context"]):
            raise FormatError("Watson's prompts have no class-so-far block and no pre-class work")
    return parsed


def sentences(text):
    return [s for s in SENTENCE_END.split(text.strip()) if s]
