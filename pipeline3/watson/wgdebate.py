"""Brady-GPT and Watson-GPT debate each other in an invented class. Runs on the GPU pod.

    cd ~/p3w && env/.venv/bin/python -m watson.wgdebate --root ~/p3w --config watson/debate/wizards.toml
        [--pairings auto | brady_b:watson,brady_b:watson_b,base:base] [--debates 12] [--interrupts FILE]
    ... -m watson.wgdebate copycheck --debates DIR --rows FILE [FILE ...]      # also on the Mac
    ... -m watson.wgdebate catchphrase --data ~/p3w/data/watson --out ~/p3w/out  # counts only
    ../.venv/bin/python -m watson.wgdebate namecheck --debate FILE [--configs ...]   # Mac only: rosters

The session (title, learning outcomes, study guide, opening) comes from the config file. Turns
alternate, the professor first. Each model gets a prompt in exactly the layout of its own training
prompts (wgformat.py; every prompt is parsed and checked before it is used), with the debate so far
as the class so far:
  Watson-GPT  his tag, the header, the study guide, the last ~350 words said, "What do you say?"
  Brady-GPT   his tag, the header, the study guide, the class before the ask (Pipeline 2's `full`,
              or `window` in the config), "Professor: <the ask>" and the replies since, "What do you say?"
The other debater's previous turn sits where that model expects the preceding speech.

Each turn: `candidates` samples per round (temperature 1.0, top-p 0.95, no top-k: Pipeline 2's final
configuration), each cut at its last full sentence under max_words. The first that passes every
check is kept: at least min_words, a complete sentence, no mask label such as [NAME], no word
repeated three times in a row, no line opened for another speaker, the forced phrase still there.
After `rounds` failed rounds the best candidate is kept with a flag, with any sentence holding a
mask removed: masks never survive. The catchphrase is forced by prefilling the start of his turn
(the model continues it), or as a call-on: the last sentence of his turn starts with it and the
model finishes it. Each debate is scored on declared criteria (score_debate) and all are written,
ranked: out/debate/<pairing>/debates.jsonl (one line per turn), ranking.json, a .txt per debate.
Nothing picks for the owner and nothing is published.

The models: one base model with every LoRA adapter loaded beside it, switched per turn. A model
whose DPO adapter sits on its merged SFT adapter is the same as both adapters active at once
(LoRA deltas add up), which the tests check against the merged model.

Hand-raise hook: every professor turn is also written as its sentences. `--interrupts FILE`
([{"seed": s, "turn": t, "after_sentence": k}, ...]) reruns those debates with his turn t cut after
sentence k, a short call-on written by the model after `interrupt.call_on_prefix`, and the student
answering; with the same seed every turn before t is the same as in the first pass.

Playlists (--configs A.toml B.toml C.toml --name NAME): one debate = the segments in order, each
with its own header, activity, readings, pre-class work and opening. --carry (default): one
continuous class: each model's class so far holds the earlier segments, with an `[activity]`
marker where the activity changes, as in the training data (Watson-GPT's 350-word window sees
only the recent part); --no-carry: each segment starts fresh. Sampling and the number of debates
come from the first config; turns, limits, opening, catchphrase rules and theme words from each
segment's own. The catchphrase is forced at the start of his first turn of segment 1 and once,
as a call-on, in a later segment (--catchphrase-policy playlist; per-segment = each config's own
rules). Output: out/debate/NAME/<pairing>/cand_seed<S>.jsonl (every turn, with `segment`,
`segment_title`, `segment_turn`, `segment_seed`), prompts_seed<S>.jsonl, ranking.json (overall =
the mean of the segment scores, and per segment), NN_seed<S>.txt. --stitch A,B,C makes one debate
whose segment i is driven by seed i: segment 1 is seed A's own; with carry on, segment 2 is a new
continuation from it (seed B's random draws, a different history), so read it again; with carry
off it reproduces each seed's segment exactly. Interrupts take {seed, segment, turn, after_sentence}
with turn counted within the segment.

Turn modes (15 Dec). turn_mode "capped" (the first debates, still reproducible): `turns` turns
per segment, each cut at its last full sentence under max_words, so most turns were the opening
of a longer one and the next speaker carried the thought on. turn_mode "natural": a turn is what
the model writes until it ends by itself (the end token, or where it would open another speaker's
line), within natural_max_new_tokens; a candidate that runs out first is rejected, never cut. Guards,
not targets: min_turn_words, max_turn_words (default 150: Brady-GPT's ask keeps the professor's last
150 words, so his whole point stays in view), no mask, no loop, a final full stop, and no start in
the middle of a sentence (mid_start). Segments run to `segment_words` of speech with at least
`min_exchanges` exchanges and close on Brady's answer. `engage` places the instruction to answer
the other speaker ("ask", "activity" or "readings"; wording in [engage]); `pick` = "first" or
"engage" (the passing candidate with the best engage_score). Every candidate is logged with its
problem and score. --pilot A,B,... runs the arms in PILOT_ARMS side by side and writes pilot_table.

Name guard (15 Dec): no personal name but Brady's and the professor's may be spoken. Every
candidate is checked without any roster (name_hits: a capitalised word where a name is called on,
or one the masked training text never writes lower case, unless the course material or the configs
use it); one that names a person has the worst problem and is never kept: if every candidate does,
the sentences with a name are dropped. `namecheck` (Mac only) checks a chosen file against every
roster and prints counts and line numbers.

Copy check: each turn is checked for any 12-word run copied from Watson-GPT's train rows (his
turns and their prompts). Flagged, never deleted. The same check against Brady-GPT's train rows
runs on the Mac after the pull (copycheck). Generated text stays under out/ and private/; this
prints counts and scores only.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import statistics as st
import sys
import time
from pathlib import Path

from . import wgformat, wglib

LOOP = re.compile(r"\b(\w+)( \1\b){2,}")       # brady-gpt eval_context.LOOP
MASK = re.compile(r"\[[A-Z_]+\]")               # the masker's labels, e.g. [NAME]
WORD = re.compile(r"[a-z0-9']+")                # eval_memorization.WORD
COPY_WINDOW = 12                                # eval_memorization.WINDOW
STOPWORDS = set("the a an and or but of to in on at for with is are was were be been it its this that "
                "these those you your we our i my me he she they them his her so do does did not no yes "
                "what which who how why when where there here just like yeah okay well very really can "
                "could would should will about from as if then than into up out all some any one".split())


# ----------------------------------------------------------------------------- config


def load_config(path):
    import tomllib

    cfg = tomllib.loads(Path(path).read_text())
    s = cfg["session"]
    s["los"] = [tuple(x) for x in s.get("los", [])][:6]   # prepare_data.MAX_LOS: training headers list at most 6
    return cfg


def auto_course(rows):
    """The course in Watson-GPT's own training headers ("Class discussion in <course> - <title>"),
    the most common one. Read on the pod, never printed."""
    from collections import Counter

    c = Counter()
    for r in rows:
        line = r["prompt"][0]["content"].split("\n")[1]
        if line.startswith(f"{wgformat.KIND} in ") and " - " in line:
            c[line[len(wgformat.KIND) + 4:].split(" - ")[0]] += 1
    return c.most_common(1)[0][0] if c else "Unknown course"


# ----------------------------------------------------------------------------- models


class Engine:
    """One base model with every model's LoRA adapters beside it; `use(key)` switches between them."""

    def __init__(self, base_model, tok, stacks):
        from peft import PeftModel

        self.tok, self.names, pm = tok, {}, None
        self.guard = None          # the name guard (NameGuard), set by run(); never off in a real run
        for key, paths in stacks.items():
            names = []
            for i, p in enumerate(paths):
                name = f"{key}__{i}"
                if pm is None:
                    pm = PeftModel.from_pretrained(base_model, str(p), adapter_name=name)
                else:
                    pm.load_adapter(str(p), adapter_name=name)
                names.append(name)
            self.names[key] = names
        self.model = (pm if pm is not None else base_model).eval()

    @contextlib.contextmanager
    def use(self, key):
        names = self.names.get(key)
        if names:
            self.model.base_model.set_adapter(names, inference_mode=True)
            yield
        elif hasattr(self.model, "disable_adapter"):
            with self.model.disable_adapter():
                yield
        else:
            yield

    def sample(self, key, ids, n, max_new_tokens, temperature, top_p, seed, stops=None):
        """n continuations of the token ids: [(new token ids up to the end token, ended)]. `stops`:
        strings at which a sequence may stop early (it saves time only: the text up to them is the
        same, since every row of the batch draws at every step; the caller cuts there anyway)."""
        import torch

        kw = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=0, max_new_tokens=max_new_tokens,
                  num_return_sequences=n, pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id)
        with torch.no_grad(), self.use(key):
            inp = torch.tensor([ids], device=self.model.device)
            out = None
            if stops:
                try:
                    torch.manual_seed(seed)
                    out = self.model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), stop_strings=list(stops),
                                              tokenizer=self.tok, **kw)
                except (TypeError, ValueError, KeyError, AttributeError):
                    out = None              # a tokenizer the stop-string matcher cannot read: run to the end
            if out is None:
                torch.manual_seed(seed)
                out = self.model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), **kw)
        res = []
        for row in out[:, len(ids):].tolist():
            eos = self.tok.eos_token_id
            res.append((row[:row.index(eos)], True) if eos in row else (row, False))
        return res

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)


def seed_of(debate_seed, turn, rnd, part=0):
    return debate_seed * 100003 + turn * 1009 + rnd * 17 + part


# ----------------------------------------------------------------------------- one turn


def shape(raw, min_words, max_words, must_start="", guard=None):
    """A sampled turn cut at its last full sentence under max_words. (text, problem or None).
    `guard`: the name guard; a turn that names a person gets NAME_PROBLEM, the worst problem."""
    text, _ = wglib.cut_at_stops(raw)               # never another speaker's line
    text = " ".join(text.split())
    keep, n = [], 0
    for s in wgformat.sentences(text):
        w = len(s.split())
        if n + w > max_words:
            break
        keep.append(s)
        n += w
    if keep and not keep[-1].rstrip().endswith((".", "?", "!")):
        n -= len(keep.pop().split())                # an unfinished last sentence
    out = " ".join(keep)
    if not keep:
        return out, "no complete sentence under the word limit"
    if guard is not None and guard(out):
        return out, NAME_PROBLEM
    if must_start and not out.startswith(must_start.strip()):
        return out, "the forced words were cut"
    if must_start and n <= len(must_start.split()):
        return out, "nothing written after the forced words"
    if MASK.search(out):
        return out, "mask"
    if LOOP.search(out.lower()):
        return out, "loop"
    if n < min_words:
        return out, "too short"
    return out, None


def unmask(text):
    """Last resort for a turn accepted with a flag: drop every sentence that holds a mask."""
    return " ".join(s for s in wgformat.sentences(text) if not MASK.search(s))


SEVERITY = {None: 0, "too short": 1, "nothing written after the forced words": 2, "loop": 3, "mask": 4,
            "the forced words were cut": 5, "no complete sentence under the word limit": 6, "names a person": 7}


def join(prefill, cont):
    """The prefilled words and the model's continuation. Byte-level tokens carry their own leading
    space; a word-level tokenizer's decode does not, so a space is put back after punctuation."""
    if prefill and cont and cont[0].isalnum() and prefill[-1] in ",.?!":
        return f"{prefill} {cont}"
    return prefill + cont


def make_turn(engine, key, ids, prefill, min_words, max_words, cfg, debate_seed, turn, part=0):
    """turn_mode "capped" (the first debates): sample until a candidate passes, cut at its last full
    sentence under max_words. (text, attempts, flags, info); info says whether the kept candidate had
    ended by itself with nothing cut, for comparison with the natural mode."""
    d = cfg["debate"]
    pre_ids = engine.tok(prefill, add_special_tokens=False).input_ids if prefill else []
    best = None
    attempts = 0
    guard = getattr(engine, "guard", None)
    rejected = {}
    for rnd in range(d["rounds"]):
        outs = engine.sample(key, ids + pre_ids, d["candidates"], d["max_new_tokens"], d["temperature"],
                             d["top_p"], seed_of(debate_seed, turn, rnd, part))
        for new, ended in outs:
            attempts += 1
            raw = join(prefill, engine.decode(new)) if prefill else engine.decode(new)
            text, problem = shape(raw, min_words, max_words, prefill, guard)
            if problem is None:
                whole = " ".join(wglib.cut_at_stops(raw)[0].split())
                natural = (ended or wglib.cut_at_stops(raw)[1]) and len(whole.split()) == len(text.split())
                return text, attempts, [], {"ended_naturally": bool(natural), "chosen_by": "first passing candidate (capped)",
                                            "rejected": rejected}
            rejected[problem] = rejected.get(problem, 0) + 1
            if best is None or SEVERITY[problem] < SEVERITY[best[1]]:
                best = (text, problem)
    text = unname(unmask(best[0]), guard)
    return text, attempts, [f"accepted after {d['rounds']} rounds: {best[1]}"], {"ended_naturally": False,
                                                                               "chosen_by": "fallback", "rejected": rejected}


def unname(text, guard):
    """Last resort, as unmask: drop every sentence that names a person (a named turn is never kept)."""
    return guard.unname(text) if guard is not None else text


# ----------------------------------------------------------------------------- the name guard (no roster)
#
# No personal name other than Brady's and the professor's may be spoken. The masked training text
# still holds some names the masker missed (spellings on no roster), and the models write them back,
# mostly when the professor calls on someone. This check needs no roster: it learns from the masked
# training text which words are ordinary (written lower case, or used so by many classes) and which
# words the course material itself capitalises, and rejects any candidate with a capitalised word
# that is neither, inside a sentence or where a name is called on. It is a declared check with its
# own problem label ("names a person") and the top severity: a named turn is never accepted, even as
# a fallback (unname drops the sentence).

NAME_ALLOW = frozenset({"Brady", "Professor", "Watson", "I"})
# Words that stand where a name is called on in ordinary speech ("Right?", "Okay, you...", "Yes.").
CALLON_STOP = frozenset("""right okay ok yes yeah yep yup no nope sure really what why how who when where so
well anyone anybody everyone everybody someone somebody guys folks class people team cool nice great good
awesome exactly correct true alright perfect thanks thank absolutely totally interesting wow hmm hm mhm mm um
uh huh oh ah hey hi hello please sorry fine agreed indeed fair wait look listen see now then and but or also
maybe perhaps actually honestly basically anyway anyways again there here this that these those it you we they
he she me my our your all both either neither any some one two three first second next last finally otherwise
sir man dude today tomorrow yesterday seriously definitely certainly probably possibly obviously clearly done
question questions anything nothing something everything lovely brilliant excellent amazing hold sounds go
yo bye cheers welcome""".split())
CALLON_MIN_LOWER = 20   # an ordinary call-on word: written lower case 20+ times and called on in 3+ classes
MIN_CLASSES = 3
CALL_AFTER = re.compile(r"^\s*,\s*(?:you|what|can|could|do|did|how|would|will|go|any|is|are|thoughts|please|tell"
                        r"|why|wanna|want|start|first|let's|maybe|i|we|ready|over)\b", re.I)
CALL_BEFORE = re.compile(r"(?:go ahead|thanks|thank you|yes|yeah|okay|ok|hey|hi|hello|over to you|how about"
                         r"|what about|sorry|um|uh)[ ,]*$", re.I)
CAP_WORD = re.compile(r"[A-Za-z][A-Za-z']*")
NAME_PROBLEM = "names a person"


def _cap(word):
    """The word without a possessive 's if it is capitalised like a name (Xxxx), else None."""
    base = word[:-2] if word.endswith("'s") else word
    return base if re.fullmatch(r"[A-Z][a-z]+", base) else None


def _call_on(sent, m, k, n_words):
    """A word where a name is called on: the whole sentence ("Yeah. X."); before ", you / what /
    wanna ..."; after "go ahead / thanks / how about ..." and before punctuation; or ending a
    question of at most three words ("And X?")."""
    after, before = sent[m.end():], sent[:m.start()]
    if n_words == 1:
        return True
    if CALL_AFTER.match(after):
        return True
    if CALL_BEFORE.search(before) and re.match(r"^\s*[.,?!]", after or "."):
        return True
    return n_words <= 3 and after.strip().startswith("?")


def _prompt_parts(content):
    """(speech lines, course-material lines) of a training prompt: `Who: text` lines are speech;
    the header block and the readings line are course material; anything else is neither (the
    owner's pre-class work and polls are left out, as they may hold names)."""
    head, _, body = content.partition("\n\n")
    speech, material = [], head.split("\n")[1:]          # the first line is the persona tag
    for line in body.split("\n"):
        if wgformat.SPEAKER.match(line):
            speech.append(line.split(": ", 1)[1])
        elif line.startswith(wgformat.CTX_PREFIXES[0]):
            material.append(line)
    return speech, material


def name_vocab(rows, given=None):
    """The guard's vocabulary, from masked training rows only (no roster):
      lower     how often each word is written lower case in speech
      callon    in how many classes a capitalised word stands where a name is called on
      material  capitalised words of the course material (headers, readings) of MIN_CLASSES+ classes
                (a name the masker missed in one class's readings stays out)
      given     an optional list of given names (lower case), if one was supplied."""
    from collections import Counter, defaultdict

    lower, callon, material = Counter(), defaultdict(set), defaultdict(set)
    for r in rows:
        speech, mat = _prompt_parts(r["prompt"][0]["content"])
        for line in mat:
            for m in CAP_WORD.finditer(line):
                if _cap(m.group(0)):
                    material[_cap(m.group(0))].add(r["class_id"])
        for line in speech + r["completion"][0]["content"].split("\n"):
            for sent in wgformat.sentences(MASK.sub(" ", line)):
                toks = list(CAP_WORD.finditer(sent))
                for k, m in enumerate(toks):
                    w = m.group(0)
                    if w.islower():
                        lower[w] += 1
                    elif _cap(w) and _call_on(sent, m, k, len(toks)):
                        callon[_cap(w)].add(r["class_id"])
    return {"lower": dict(lower), "callon": {w: len(c) for w, c in callon.items()},
            "material": {w for w, c in material.items() if len(c) >= MIN_CLASSES}, "given": set(given or ())}


def load_given_names(path):
    """A plain list of given names, one per line (for example /usr/share/dict/propernames on a Mac)."""
    return {x.strip().lower() for x in Path(path).read_text().split("\n") if x.strip() and not x.startswith("#")}


def name_hits(text, vocab, allow=()):
    """Declared test for a personal name in a turn, without any roster: [(rule, word)], where
      call-on          a capitalised word where a name is called on (_call_on) that is not an
                       ordinary call-on word (CALLON_STOP; or called on in MIN_CLASSES+ classes of the
                       masked text and written lower case CALLON_MIN_LOWER+ times there);
      unknown capital  a capitalised word anywhere (sentence openers too) that the masked text
                       never writes lower case;
      given name       a word of the optional given-names list, capitalised, inside a sentence or
                       called on.
    Never a hit: Brady, Professor, Watson, the capitalised words of the course material and of the
    session configs (`allow`)."""
    allow = NAME_ALLOW | set(allow) | vocab["material"]
    lower, callon, given = vocab["lower"], vocab["callon"], vocab.get("given") or ()
    hits = []
    for sent in wgformat.sentences(MASK.sub(" ", text)):
        toks = list(CAP_WORD.finditer(sent))
        for k, m in enumerate(toks):
            base = _cap(m.group(0))
            if not base or base in allow:
                continue
            low = base.lower()
            on = _call_on(sent, m, k, len(toks))
            inside = k > 0 or m.group(0).endswith("'s")
            if low in given and (inside or on):
                hits.append(("given name", base))
            elif on:
                if low not in CALLON_STOP and not (callon.get(base, 0) >= MIN_CLASSES
                                                   and lower.get(low, 0) >= CALLON_MIN_LOWER):
                    hits.append(("call-on", base))
            elif lower.get(low, 0) == 0 and (inside or low not in CALLON_STOP):
                hits.append(("unknown capital", base))
    return hits


class NameGuard:
    """The check as one object: guard(text) -> hits; guard.unname(text) drops every sentence with one."""

    def __init__(self, vocab, allow=()):
        self.vocab, self.allow = vocab, frozenset(allow)

    def __call__(self, text):
        return name_hits(text, self.vocab, self.allow)

    def unname(self, text):
        return " ".join(s for s in wgformat.sentences(text) if not self(s))


def config_allow(segments):
    """The capitalised words of the session configs (title, activity, outcomes, study guide, pre-class
    work, course, opening, catchphrase, call-on prefix, engage wording) and each config's own
    [names] allow list."""
    words = set()
    for cfg, session in segments:
        texts = [str(session.get(k) or "") for k in ("title", "activity", "study_guide", "brady_pcw", "course")]
        texts += [f"{t} {dsc}" for t, dsc in session.get("los", [])]
        texts += [str(cfg.get("debate", {}).get("opening") or ""), str(cfg.get("catchphrase", {}).get("phrase") or ""),
                  str(cfg.get("interrupt", {}).get("call_on_prefix") or "")]
        texts += [str(v) for v in cfg.get("engage", {}).values() if isinstance(v, str)]
        for t in texts:
            words |= {_cap(m.group(0)) for m in CAP_WORD.finditer(t) if _cap(m.group(0))}
        words |= set(cfg.get("names", {}).get("allow", []))
    return words


def build_guard(root, segments, given_names=None):
    """The guard for a run on the pod: its vocabulary from the masked rows already there (Watson-GPT's
    train rows, and the classmates' rows when present), the configs' words, an optional names list."""
    rows = wglib.read_jsonl(Path(root) / "data/watson/sft/train.jsonl")
    cm = Path(root) / "data/classmates/train.jsonl"
    if cm.exists():
        rows += wglib.read_jsonl(cm)
    given = load_given_names(given_names) if given_names else None
    return NameGuard(name_vocab(rows, given), config_allow(segments))


# ----------------------------------------------------------------------------- natural turns

CONTINUES = {"and", "or", "which", "that", "who", "whose", "whom", "than", "to", "of", "by", "from", "with", "because"}


def mid_start(text):
    """Declared test for a turn that begins inside someone else's sentence: its first letter is
    lower case, or it opens with "..." / "…", or its first word is one that continues a clause
    (CONTINUES: and, or, which, that, who, whose, whom, than, to, of, by, from, with, because).
    "So", "But", "Like" and "If" open plenty of real turns of both men and are allowed."""
    t = text.lstrip(" \"'(-–—")
    if not t:
        return False
    if t.startswith(("...", "…")):
        return True
    if t[0].isalpha() and t[0].islower():
        return True
    w = re.match(r"[A-Za-z']+", t)
    return bool(w) and w.group(0).lower() in CONTINUES


def instruction_leak(text, instruction, n=4):
    """Declared leak test: the turn repeats any 4 consecutive words of the instruction it was given."""
    if not instruction:
        return False
    iw = WORD.findall(instruction.lower())
    grams = {" ".join(iw[i:i + n]) for i in range(len(iw) - n + 1)}
    tw = WORD.findall(text.lower())
    return any(" ".join(tw[i:i + n]) in grams for i in range(len(tw) - n + 1))


ENGAGE_WEIGHTS = {"uptake": 1.0, "question": 0.5, "answered": 0.25, "mid_start": 1.0, "self_repeat": 0.5}


def engage_score(text, prev, own, weights=None):
    """Declared engagement score of a turn against the other speaker's last turn `prev` (and the
    speaker's own previous turn `own`), with content words cw() (over 3 letters, not stop words):
      uptake       share of cw(prev) that the turn takes up
      question     if prev holds a question (its last sentence ending in "?"): share of that
                   question's content words in the turn's first two sentences
      answered     1 if a question was asked and the turn's first two sentences take up any of it
      mid_start    1 if the turn begins mid-sentence (mid_start)
      self_repeat  share of the turn's content words already in its own previous turn
    score = w_uptake*uptake + w_question*question + w_answered*answered - w_mid*mid_start
            - w_self*self_repeat (weights: ENGAGE_WEIGHTS, or the config's [engage.weights])."""
    w = {**ENGAGE_WEIGHTS, **(weights or {})}
    cw, pw = content_words(text), content_words(prev or "")
    uptake = len(cw & pw) / len(pw) if pw else 0.0
    qs = [x for x in wgformat.sentences(prev or "") if x.rstrip().endswith("?")]
    first = content_words(" ".join(wgformat.sentences(text)[:2]))
    qw = content_words(qs[-1]) if qs else set()
    question = len(first & qw) / len(qw) if qw else 0.0
    answered = float(bool(qs) and question > 0)
    mid = float(mid_start(text))
    ow = content_words(own or "")
    self_repeat = len(cw & ow) / len(cw) if cw and ow else 0.0
    comp = {"uptake": uptake, "question": question, "answered": answered, "mid_start": mid, "self_repeat": self_repeat}
    score = (w["uptake"] * uptake + w["question"] * question + w["answered"] * answered
             - w["mid_start"] * mid - w["self_repeat"] * self_repeat)
    return {"score": score, **comp}


def shape_natural(raw, ended, min_words, max_words, must_start="", guard=True, full_stop=True, names=None):
    """turn_mode "natural": the turn is what the model wrote until it ended by itself (the end
    token, or the point where it would open another speaker's line). Nothing inside is cut; a
    candidate that ran out of tokens first is rejected. (text, problem or None, ended naturally).
    `guard` is the start guard; `names` the name guard (NAME_PROBLEM, the worst problem, first)."""
    cut, stopped = wglib.cut_at_stops(raw)
    natural = bool(ended or stopped)
    text = " ".join(cut.split())
    n = len(text.split())
    if names is not None and names(text):
        return text, NAME_PROBLEM, natural
    if not natural:
        return text, "ran past the budget", False
    if must_start and not text.startswith(must_start.strip()):
        return text, "the forced words were cut", True
    if must_start and n <= len(must_start.split()):
        return text, "nothing written after the forced words", True
    if MASK.search(text):
        return text, "mask", True
    if LOOP.search(text.lower()):
        return text, "loop", True
    if guard and not must_start and mid_start(text):
        return text, "starts mid-sentence", True
    if n < min_words:
        return text, "too short", True
    if n > max_words:
        return text, "too long", True
    if full_stop and not text.rstrip().endswith((".", "?", "!")):
        return text, "no full stop at the end", True
    return text, None, True


NATURAL_SEVERITY = {None: 0, "too short": 1, "too long": 2, "no full stop at the end": 2, "starts mid-sentence": 3,
                    "nothing written after the forced words": 3, "loop": 4, "mask": 5, "ran past the budget": 6,
                    "the forced words were cut": 7, "names a person": 8}


def make_turn_natural(engine, key, ids, prefill, cfg, debate_seed, turn, prev, own, instruction, part=0):
    """Sample `candidates` natural turns per round; keep the first that passes (pick "first") or the
    passing one with the highest engagement score (pick "engage"; ties go to the earlier). After
    `rounds` rounds with none passing, the least bad is kept with a flag (one that never ended is
    then cut at its last full sentence under the ceiling, and says so). Every candidate is logged."""
    d = cfg["debate"]
    weights = cfg.get("engage", {}).get("weights")
    pre_ids = engine.tok(prefill, add_special_tokens=False).input_ids if prefill else []
    log, best, attempts = [], None, 0
    names = getattr(engine, "guard", None)
    for rnd in range(d["rounds"]):
        outs = engine.sample(key, ids + pre_ids, d["candidates"], d["natural_max_new_tokens"], d["temperature"],
                             d["top_p"], seed_of(debate_seed, turn, rnd, part), stops=wglib.STOPS)
        passing = []
        for new, ended in outs:
            attempts += 1
            raw = join(prefill, engine.decode(new)) if prefill else engine.decode(new)
            text, problem, natural = shape_natural(raw, ended, d["min_turn_words"], d["max_turn_words"], prefill,
                                                   d["start_guard"], d["require_full_stop"], names)
            sc = engage_score(text, prev, own, weights)
            log.append({"round": rnd, "words": len(text.split()), "ended": natural, "problem": problem,
                        "engage": round(sc["score"], 4), "mid_start": bool(sc["mid_start"]),
                        "leak": instruction_leak(text, instruction)})
            if problem is None:
                passing.append((text, sc, len(log) - 1))
            elif best is None or NATURAL_SEVERITY[problem] < NATURAL_SEVERITY[best[1]]:
                best = (text, problem, natural)
        if passing:
            if d["pick"] == "engage":
                text, sc, k = max(passing, key=lambda x: x[1]["score"])
                rule = "engage: highest engagement score among this round's passing candidates"
            else:
                text, sc, k = passing[0]
                rule = "first: the first passing candidate"
            log[k]["chosen"] = True
            return text, attempts, [], {"ended_naturally": True, "chosen_by": rule, "engage": sc, "candidates": log,
                                        "rejected": rejected_counts(log)}
    text, problem, natural = best
    if not natural:   # never truncated silently: cut at a sentence, and the flag says so
        text = shape(text, 1, d["max_turn_words"], prefill)[0]
    text = unname(unmask(text), names)
    sc = engage_score(text, prev, own, weights)
    return text, attempts, [f"accepted after {d['rounds']} rounds: {problem}"], {
        "ended_naturally": bool(natural), "chosen_by": "fallback: the least bad candidate", "engage": sc, "candidates": log,
        "rejected": rejected_counts(log)}


def rejected_counts(log):
    out = {}
    for c in log:
        if c["problem"]:
            out[c["problem"]] = out.get(c["problem"], 0) + 1
    return out


def first_sentence(raw, max_words, guard=None):
    s = wgformat.sentences(" ".join(wglib.cut_at_stops(raw)[0].split()))
    if not s or not s[0].rstrip().endswith((".", "?", "!")) or len(s[0].split()) > max_words:
        return None
    if MASK.search(s[0]) or LOOP.search(s[0].lower()) or (guard is not None and guard(s[0])):
        return None
    return s[0]


def call_on(engine, key, ids, before, prefix, cfg, debate_seed, turn, part):
    """`before` + a closing sentence that starts with `prefix`, finished by the model."""
    d, c = cfg["debate"], cfg["catchphrase"]
    lead = f"{before} {prefix}".strip()
    pre_ids = engine.tok(lead, add_special_tokens=False).input_ids
    attempts = 0
    for rnd in range(d["rounds"]):
        outs = engine.sample(key, ids + pre_ids, d["candidates"], 2 * c["call_on_words"], d["temperature"], d["top_p"],
                             seed_of(debate_seed, turn, rnd, part))
        for new, _ in outs:
            attempts += 1
            s = first_sentence(join(prefix, engine.decode(new)), c["call_on_words"], getattr(engine, "guard", None))
            if s and s.startswith(prefix.strip()):
                return f"{before} {s}".strip(), attempts, []
    return before, attempts, ["call-on failed: no sentence finished within the limit"]


# ----------------------------------------------------------------------------- one debate


def challenge_re(cfg):
    return re.compile(cfg["catchphrase"]["challenge"], re.I)


def run_debate(engine, prompt_ids, cfg, session, pairing, seed, interrupts=None):
    """One debate from one config: the single-config mode. interrupts: {(seed, turn): k}."""
    turns, prompts = run_segments(engine, prompt_ids, [(cfg, session)], [seed], pairing, carry=True,
                                  interrupts={(s, 1, t): k for (s, t), k in (interrupts or {}).items()},
                                  policy="per-segment", single=True)
    return turns, prompts


def turn_key(segment_index, turn):
    """The turn number in seed_of: the single-config mode's own for segment 1."""
    return turn if segment_index == 0 else 1000 * segment_index + turn


DEBATE_DEFAULTS = {"turn_mode": "capped", "natural_max_new_tokens": 300, "min_turn_words": 8, "max_turn_words": 150,
                   "segment_words": 560, "min_exchanges": 3, "max_turns": 20, "start_guard": True, "pick": "first",
                   "engage": "none", "require_full_stop": True}
ENGAGE_DEFAULTS = {"text": "Respond directly to what {other} just said, then make your own point.",
                   "activity_text": "Debate: answer the other speaker's last point directly, then add your own.",
                   "readings_text": "In class, answer the other speaker's last point directly before making your own."}


def debate_settings(cfg):
    """A config's [debate] with the defaults filled in (an old config runs exactly as before)."""
    d = {**DEBATE_DEFAULTS, **cfg["debate"]}
    cfg["debate"] = d
    cfg["engage"] = {**ENGAGE_DEFAULTS, **cfg.get("engage", {})}
    return d


def instruction_for(cfg, speaker, has_prev):
    """(placement, the instruction text) for this speaker, or (None, "") when there is nothing to
    answer yet (his very first turn) or the config says none."""
    place, e = cfg["debate"]["engage"], cfg["engage"]
    if place == "none" or not has_prev:
        return None, ""
    other = "Brady" if speaker == "watson" else "the professor"
    text = {"ask": e["text"], "activity": e["activity_text"], "readings": e["readings_text"]}[place]
    return place, text.format(other=other)


def run_segments(engine, prompt_ids, segments, seeds, pairing, carry=True, interrupts=None, policy="playlist",
                 single=False):
    """One debate over the segments in order: [(cfg, session)], with seeds[i] driving segment i.
    carry: the earlier segments stay in the class so far (one continuous class, an `[activity]`
    marker where the activity changes, as in the training data); else each segment starts fresh.

    Length: turn_mode "capped" runs `turns` turns per segment, each cut under `max_words`. turn_mode
    "natural" runs each segment until `segment_words` have been spoken, with at least
    `min_exchanges` exchanges (professor, then Brady) and at most `max_turns` turns, and always
    closes on Brady's answer: the professor opens every segment, so the turns alternate across the
    whole class and his opening of the next topic can react to that answer.

    policy "playlist": the catchphrase is forced on his first turn of segment 1 (that config's
    `opening` mode) and once more in a later segment (that config's `later` mode, `call_on` if it
    says none), on his first turn there that follows a student question or challenge; failing that,
    in the last segment, on his first turn after half its speech budget (capped mode: his last turn).
    policy "per-segment": each config's own opening and later rules.
    interrupts: {(seed of the segment, segment number from 1, turn in the segment): k}."""
    interrupts = interrupts or {}
    done_turns, prompts = [], []
    later_left = 1                                   # playlist: the one later forced turn
    for si, (cfg, session) in enumerate(segments):
        d, c = debate_settings(cfg), cfg["catchphrase"]
        natural_mode = d["turn_mode"] == "natural"
        seed = seeds[si]
        phrase = c["phrase"].strip()
        chal = challenge_re(cfg)
        seg_turns, later_done = [], False
        first_watson = d.get("first_speaker", "watson") == "watson"
        n_capped = d["turns"] if not natural_mode else None
        watson_at = [t for t in range(n_capped) if (t % 2 == 0) == first_watson] if n_capped else []
        t = 0
        while True:
            if natural_mode:
                words_so_far = sum(x["words"] for x in seg_turns)
                exchanges = sum(1 for x in seg_turns if x["speaker"] == "brady")
                if seg_turns and seg_turns[-1]["speaker"] == "brady" and (
                        (words_so_far >= d["segment_words"] and exchanges >= d["min_exchanges"])
                        or len(seg_turns) >= d["max_turns"]):
                    break
            elif t >= n_capped:
                break
            hist = (done_turns if carry else []) + seg_turns
            i = len(hist)
            speaker = "watson" if (t % 2 == 0) == first_watson else "brady"
            who = "Professor" if speaker == "watson" else "Brady"
            key = pairing[speaker]
            prev = hist[-1]["text"] if hist and hist[-1]["speaker"] != speaker else None
            own = next((x["text"] for x in reversed(hist) if x["speaker"] == speaker), None)
            place, instruction = instruction_for(cfg, speaker, prev is not None) if natural_mode else (None, "")
            if speaker == "watson":
                content = wgformat.watson_prompt(session, hist, i, tag=wglib.TAG_WATSON, placement=place,
                                                 instruction=instruction)
            else:
                content = wgformat.brady_prompt(session, hist, i, full=d.get("brady_prompt", "full") == "full",
                                                tag=wglib.TAG_BRADY, placement=place, instruction=instruction)
            wgformat.check_persona(wgformat.parse_prompt(content, instruction if place == "ask" else None),
                                   speaker, wglib.TAGS)
            ids = prompt_ids(engine.tok, [{"role": "user", "content": content}])
            mode, prefill = None, ""
            if speaker == "watson":
                first = not any(x["speaker"] == "watson" for x in seg_turns)
                p_last = hist[-1]["text"] if hist and hist[-1]["speaker"] == "brady" else ""
                asked = bool(p_last) and (p_last.rstrip().endswith("?") or bool(chal.search(p_last)))
                if policy == "per-segment":
                    if first and c["opening"] != "none":
                        mode = c["opening"]
                    elif not first and not later_done and c["later"] != "none" and seg_turns:
                        p0 = seg_turns[-1]["text"]
                        if p0.rstrip().endswith("?") or chal.search(p0):
                            mode, later_done = c["later"], True
                else:
                    if natural_mode:
                        last_chance = si == len(segments) - 1 and sum(x["words"] for x in seg_turns) >= d["segment_words"] / 2
                    else:
                        last_chance = si == len(segments) - 1 and t == watson_at[-1]
                    if si == 0 and first and c["opening"] != "none":
                        mode = c["opening"]
                    elif si > 0 and later_left and not first and (asked or last_chance):
                        mode, later_left = (c["later"] if c["later"] != "none" else "call_on"), 0
                if first and d.get("opening"):
                    prefill = (f"{phrase} {d['opening']}" if mode == "start" else d["opening"]).strip()
                elif mode == "start":
                    prefill = phrase
            tk = turn_key(si, t)
            if natural_mode:
                text, attempts, flags, info = make_turn_natural(engine, key, ids, prefill, cfg, seed, tk, prev, own,
                                                                instruction)
            else:
                budget = d["max_words"] - (c["call_on_words"] if mode == "call_on" else 0)
                text, attempts, flags, info = make_turn(engine, key, ids, prefill,
                                                        d["min_words"] if mode != "call_on" else 1, budget, cfg, seed, tk)
            k = interrupts.get((seed, si + 1, t)) if speaker == "watson" else None
            if k:  # the second pass: cut after sentence k, he yields (with the catchphrase if it was due here)
                text = " ".join(wgformat.sentences(text)[:k])
                prefix = phrase if mode == "call_on" else cfg["interrupt"]["call_on_prefix"]
                text, a2, f2 = call_on(engine, key, ids, text, prefix, cfg, seed, tk, 1)
                attempts, flags = attempts + a2, flags + f2
            elif mode == "call_on":
                text, a2, f2 = call_on(engine, key, ids, text, phrase, cfg, seed, tk, 1)
                attempts, flags = attempts + a2, flags + f2
            rec = {"turn": (len(done_turns) + t) if not single else t, "speaker": speaker, "who": who, "model": key,
                   "text": text, "forced_prefix": phrase if mode in ("start", "call_on") else (prefill or None),
                   "forced_position": mode, "attempts": attempts, "flags": flags, "interrupted_after_sentence": k,
                   "words": len(text.split()), "sentences": wgformat.sentences(text),
                   "prompt_sha1": hashlib.sha1(content.encode()).hexdigest()[:12],
                   "name_rejections": (info.get("rejected") or {}).get(NAME_PROBLEM, 0)}
            if not single:
                rec.update({"segment": si + 1, "segment_title": session["title"], "segment_turn": t, "segment_seed": seed})
            if natural_mode or not single:
                sc = info.get("engage") or engage_score(text, prev, own, cfg["engage"].get("weights"))
                rec.update({"turn_mode": d["turn_mode"], "ended_naturally": info["ended_naturally"],
                            "chosen_by": info["chosen_by"], "engage_score": round(sc["score"], 4),
                            "mid_start": bool(mid_start(text)) if not prefill else False,
                            "instruction": instruction or None, "instruction_placement": place,
                            "instruction_leak": instruction_leak(text, instruction)})
                if "candidates" in info:
                    rec["candidates"] = info["candidates"]
            seg_turns.append({**rec, "activity": session.get("activity")})
            prompts.append({"seed": seed, "turn": rec["turn"], "speaker": speaker, "prompt": content,
                            **({} if single else {"segment": si + 1})})
            t += 1
        done_turns += seg_turns
    for x in done_turns:  # "activity" only steers the class-so-far markers
        x.pop("activity", None)
    return done_turns, prompts


# ----------------------------------------------------------------------------- scoring


def content_words(text):
    return {w for w in WORD.findall(text.lower()) if len(w) > 3 and w not in STOPWORDS}


def score_debate(turns, cfg, no_forced=0.0):
    """Declared criteria, each in [0, 1] except failures (a count):
      balance      1 - coefficient of variation of the turns' word counts
      on_topic     the smaller of the two speakers' shares of turns using a theme word
      responsive   share of turns after the first sharing a content word with the turn before
      catchphrase  1 if every forced turn holds the phrase, else 0 (`no_forced` when none was forced:
                   0 for a single config, 1 for a segment of a playlist, which needs it in only two)
      failures     turns accepted with a flag
    score = sum of weight x criterion (config [scoring])."""
    sc = cfg["scoring"]
    theme = re.compile(r"\b(" + "|".join(re.escape(w) for w in sc["theme_words"]) + r")\b", re.I)
    words = [t["words"] for t in turns]
    balance = max(0.0, 1 - st.pstdev(words) / st.mean(words)) if words and st.mean(words) else 0.0
    shares = []
    for sp in ("watson", "brady"):
        mine = [t for t in turns if t["speaker"] == sp]
        shares.append(sum(bool(theme.search(t["text"])) for t in mine) / len(mine) if mine else 0.0)
    responsive = (sum(bool(content_words(turns[i]["text"]) & content_words(turns[i - 1]["text"]))
                      for i in range(1, len(turns))) / max(1, len(turns) - 1))
    phrase = cfg["catchphrase"]["phrase"].strip().rstrip(",").lower()
    forced = [t for t in turns if t["forced_position"] in ("start", "call_on")]
    catch = float(all(phrase in t["text"].lower() for t in forced)) if forced else no_forced
    failures = sum(bool(t["flags"]) for t in turns)
    comp = {"balance": balance, "on_topic": min(shares), "responsive": responsive, "catchphrase": catch,
            "failures": failures}
    w = sc["weights"]
    unforced = sum(t["text"].lower().count(phrase) for t in turns if t["speaker"] == "watson" and t not in forced)
    m = debate_measures(turns)
    comp_all = {**comp, "natural_end": m["natural_end_share"] or 0.0, "continuation_start": m["continuation_start_share"],
                "engagement": m["engagement"] or 0.0}
    return {"score": sum(w.get(k, 0.0) * v for k, v in comp_all.items()), **comp, "unforced_catchphrase": unforced,
            "words": sum(words), "turns": len(turns), "measures": m}


def debate_measures(turns):
    """Measures of one debate's turns, from the texts, so old and new candidates compare alike:
      natural_end_share         turns that ended by themselves (None where not recorded)
      continuation_start_share  turns (after the first, not prefilled at the start) that begin
                                mid-sentence (mid_start)
      engagement                mean engagement score against the other speaker's previous turn
                                (default weights), over turns that have one
      words_median, length_spread_iqr, words_min, words_max"""
    words = [t["words"] for t in turns]
    nat = [t["ended_naturally"] for t in turns if t.get("ended_naturally") is not None]
    mids, eng = [], []
    for i, t in enumerate(turns):
        prev = turns[i - 1]["text"] if i and turns[i - 1]["speaker"] != t["speaker"] else None
        own = next((x["text"] for x in reversed(turns[:i]) if x["speaker"] == t["speaker"]), None)
        if i and t.get("forced_position") != "start" and not (t.get("forced_prefix") and t["text"].startswith(t["forced_prefix"])):
            mids.append(mid_start(t["text"]))
        if prev:
            eng.append(engage_score(t["text"], prev, own)["score"])
    q = st.quantiles(words, n=4) if len(words) >= 2 else [words[0]] * 3 if words else [0, 0, 0]
    return {"natural_end_share": (sum(nat) / len(nat)) if nat else None,
            "continuation_start_share": (sum(mids) / len(mids)) if mids else 0.0,
            "engagement": st.mean(eng) if eng else None, "words_median": st.median(words) if words else None,
            "length_spread_iqr": q[2] - q[0], "words_min": min(words) if words else None,
            "words_max": max(words) if words else None}


def rank(results):
    """[(seed, turns, score)] -> sorted best first; ties by seed, so a seed always ranks the same."""
    return sorted(results, key=lambda r: (-round(r[2]["score"], 9), r[0]))


# ----------------------------------------------------------------------------- copy check, catchphrase


def windows(text, n=COPY_WINDOW):
    w = WORD.findall(text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def copy_index(rows):
    """12-word runs of train rows: {"answer": set, "prompt": set}."""
    idx = {"answer": set(), "prompt": set()}
    for r in rows:
        idx["answer"] |= windows(r["completion"][0]["content"])
        idx["prompt"] |= windows(r["prompt"][0]["content"])
    return idx


def copy_flags(text, idx, label):
    w = windows(text)
    return [f"{label} {field}: {len(w & runs)} twelve-word runs" for field, runs in idx.items() if w & runs]


PHRASE = re.compile(r"\bhey,? man\b", re.I)


def catchphrase_counts(texts):
    words = sum(len(WORD.findall(t.lower())) for t in texts)
    hits = [len(PHRASE.findall(t)) for t in texts]
    return {"texts": len(texts), "words": words, "uses": sum(hits), "texts_with_it": sum(h > 0 for h in hits),
            "starts_with_it": sum(bool(PHRASE.match(t.strip())) for t in texts),
            "per_1000_words": 1000 * sum(hits) / max(1, words)}


def catchphrase_report(watson_data, out_root, runs):
    """His real rate (train, test) and Watson-GPT's in its own-prompt test answers, where they
    exist. watson_data: the folder holding sft/; out_root: the folder holding <run>/generations."""
    rep = {"definition": "'hey man' or 'hey, man', any case, word boundaries"}
    for split in ("train", "test"):
        rows = wglib.read_jsonl(Path(watson_data) / "sft" / f"{split}.jsonl")
        rep[f"real_{split}"] = catchphrase_counts([r["completion"][0]["content"] for r in rows])
    for model in ("watson", "watson_b"):
        for run in runs:
            p = Path(out_root) / run / "generations" / f"{model}.jsonl"
            if p.exists():
                own = [r["answer"] for r in wglib.read_jsonl(p) if r["set"] == "watson"]
                rep[f"{model}_generated_{run}"] = catchphrase_counts(own)
    return rep


# ----------------------------------------------------------------------------- run


def write_txt(path, rank_no, seed, turns, score, cfg, pairing):
    names = {"watson": "Professor", "brady": "Brady"}
    lines = [f"AI-generated debate (invented class). Rank {rank_no}, seed {seed}, models {pairing}, "
             f"score {score['score']:.3f}", f"Session: {cfg['session']['title']}", ""]
    for t in turns:
        mark = f"   [forced: {t['forced_position']}]" if t["forced_position"] else ""
        flag = f"   [flags: {'; '.join(t['flags'])}]" if t["flags"] else ""
        lines.append(f"{names[t['speaker']]}: {t['text']}{mark}{flag}")
    Path(path).write_text("\n\n".join(lines) + "\n")


def parse_pairings(spec, root, run_a, run_b):
    if spec != "auto":
        return [tuple(p.split(":")) for p in spec.split(",") if p]
    out = [("brady_b", "watson")]
    if (Path(root) / "runs" / run_b / "dpo" / "adapter_config.json").exists():
        out.append(("brady_b", "watson_b"))
    return out + [("base", "base")]


def run(a) -> dict:
    root = Path(a.root)
    train_rows = wglib.read_jsonl(root / "data/watson/sft/train.jsonl")
    playlist = load_playlist(a.configs, a, train_rows) if a.configs else None
    cfg = load_config(a.config)
    apply_overrides(cfg, a)
    session = dict(cfg["session"])
    if session.get("course", "auto") == "auto":
        session["course"] = auto_course(train_rows)
    a.base = wglib.resolve_base(a.base)
    common = wglib.import_brady_gpt(Path(a.code) if a.code else root / "code" / "brady-gpt", a.base)
    from generate import prompt_ids

    pairings = parse_pairings(a.pairings, root, a.run, a.run_b)
    keys = sorted({k for p in pairings for k in p if k != "base"})
    stacks = {}
    for k in keys:
        paths = wglib.model_stack(k, root, a.run, a.run_b)
        missing = [p for p in paths if not (p / "adapter_config.json").exists()]
        if missing:
            raise SystemExit(f"{k}: no adapter at {missing[0]}")
        stacks[k] = paths
    t0 = time.time()
    engine = Engine(common.load_model(attn="sdpa"), common.load_tokenizer(), stacks)
    load_s = time.time() - t0
    engine.guard = build_guard(root, playlist or [(cfg, session)], a.given_names)
    print(f"name guard: {len(engine.guard.vocab['lower'])} lower-case words, {len(engine.guard.vocab['material'])} "
          f"course-material words, {len(engine.guard.allow)} config words, given-names list "
          f"{len(engine.guard.vocab['given']) if engine.guard.vocab['given'] else 'none'}", flush=True)
    interrupts = {}
    if a.interrupts:
        for x in json.loads(Path(a.interrupts).read_text()):
            if playlist:  # turn = his turn's number within its segment (segment_turn)
                interrupts[(int(x["seed"]), int(x.get("segment", 1)), int(x["turn"]))] = int(x["after_sentence"])
            else:
                interrupts[(int(x["seed"]), int(x["turn"]))] = int(x["after_sentence"])
    deadline = time.time() + 60 * a.minutes if a.minutes else None
    if playlist and a.pilot:
        res = run_pilot(a, root, engine, prompt_ids, playlist, train_rows, pairings, deadline)
        res["load_seconds"] = round(load_s, 1)
        return res
    if playlist:
        res = run_playlist(a, root, engine, prompt_ids, playlist, train_rows, pairings, interrupts, deadline)
        res["load_seconds"] = round(load_s, 1)
        res["catchphrase"] = catchphrase_report(root / "data/watson", root / "out", [a.run])
        wglib.save_json(root / "out" / "debate" / a.name / "summary.json",
                        {**json.loads((root / "out" / "debate" / a.name / "summary.json").read_text()),
                         "load_seconds": res["load_seconds"], "catchphrase": res["catchphrase"]}, indent=1)
        print(json.dumps({k: v for k, v in res.items() if k != "catchphrase"}, indent=1))
        return res
    idx = copy_index(train_rows)
    deadline = time.time() + 60 * a.minutes if a.minutes else None
    d = cfg["debate"]
    seeds = list(range(d["seed"], d["seed"] + d["debates"]))
    summary = {"pairings": {}, "load_seconds": round(load_s, 1), "config": str(a.config),
               "catchphrase": catchphrase_report(root / "data/watson", root / "out", [a.run])}
    status = "finished"
    for brady_key, watson_key in pairings:
        name = f"{brady_key}-vs-{watson_key}" + ("-interrupts" if interrupts else "")
        out = root / "out" / "debate" / name
        out.mkdir(parents=True, exist_ok=True)
        partial = out / "debates.partial.jsonl"
        ranking = out / "ranking.json"
        if not partial.exists() and ranking.exists() and not interrupts and \
                {x["seed"] for x in json.loads(ranking.read_text())["debates"]} >= set(seeds):
            print(f"== {name}: finished earlier, skipped", flush=True)
            continue
        if not partial.exists():  # a fresh start for this pairing (not a continuation)
            (out / "prompts.jsonl").unlink(missing_ok=True)
        done = {}
        for r in wglib.read_jsonl(partial) if partial.exists() else []:
            done.setdefault(r["seed"], []).append(r)
        t1 = time.time()
        with open(partial, "a") as f, open(out / "prompts.jsonl", "a") as fp:
            for s in seeds:
                if s in done:
                    continue
                if deadline and time.time() > deadline:
                    status = "time limit reached; run again to continue"
                    break
                turns, prompts = run_debate(engine, prompt_ids, cfg, session, {"brady": brady_key, "watson": watson_key},
                                            s, {k: v for k, v in interrupts.items() if k[0] == s})
                for t in turns:
                    t["copy_flags"] = copy_flags(t["text"], idx, "Watson-GPT train")
                    f.write(json.dumps({"seed": s, **t}, ensure_ascii=False) + "\n")
                for p in prompts:
                    fp.write(json.dumps(p, ensure_ascii=False) + "\n")
                f.flush()
                fp.flush()
                done[s] = [{"seed": s, **t} for t in turns]
        if status != "finished":
            break
        results = rank([(s, done[s], score_debate(done[s], cfg)) for s in seeds])
        rows, table = [], []
        for i, (s, turns, score) in enumerate(results, 1):
            table.append({"rank": i, "seed": s, **score})
            rows += [{"rank": i, **t} for t in turns]
            write_txt(out / f"{i:02d}_seed{s}.txt", i, s, turns, score, cfg, f"{brady_key} vs {watson_key}")
        wglib.write_jsonl(out / "debates.jsonl", rows)
        wglib.save_json(out / "ranking.json", {"criteria": score_debate.__doc__, "debates": table}, indent=1)
        partial.unlink(missing_ok=True)
        summary["pairings"][name] = {
            "debates": len(results), "seconds": round(time.time() - t1, 1),
            "turns_flagged": sum(bool(t["flags"]) for _, ts, _ in results for t in ts),
            "turns_copy_flagged": sum(bool(t["copy_flags"]) for _, ts, _ in results for t in ts),
            "best_score": results[0][2]["score"] if results else None,
            "attempts_per_turn": st.mean(t["attempts"] for _, ts, _ in results for t in ts) if results else None}
    summary["status"] = status
    wglib.save_json(root / "out" / "debate" / "summary.json", summary, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "catchphrase"}, indent=1))
    return summary


GLOBAL_KEYS = ("max_new_tokens", "candidates", "rounds", "temperature", "top_p", "brady_prompt", "debates", "seed",
               "turn_mode", "natural_max_new_tokens", "min_turn_words", "max_turn_words", "start_guard", "pick", "engage",
               "require_full_stop")


def load_playlist(paths, a, train_rows):
    """[(cfg, session)] for the segments in order. Sampling and the number of debates come from the
    first config (GLOBAL_KEYS) and the command line; turns, limits, opening, catchphrase and scoring
    from each segment's own config."""
    segs = []
    for path in paths:
        cfg = load_config(path)
        segs.append(cfg)
    first = segs[0]["debate"]
    out = []
    for cfg in segs:
        cfg["debate"].update({k: first[k] for k in GLOBAL_KEYS if k in first})
        if "engage" in segs[0]:          # the instruction wording and weights: the first config's
            cfg["engage"] = dict(segs[0]["engage"])
        apply_overrides(cfg, a)
        session = dict(cfg["session"])
        if session.get("course", "auto") == "auto":
            session["course"] = auto_course(train_rows)
        out.append((cfg, session))
    return out


def apply_overrides(cfg, a):
    if getattr(a, "debates", 0):
        cfg["debate"]["debates"] = a.debates
    for k in ("turns", "max_new_tokens", "min_words", "max_words", "rounds", "candidates", "turn_mode", "pick",
              "engage", "segment_words", "min_exchanges", "max_turns", "max_turn_words", "min_turn_words",
              "natural_max_new_tokens"):
        v = getattr(a, k, None)
        if v not in (None, 0, ""):
            cfg["debate"][k] = v


def write_playlist_txt(path, title, turns, scores, pairing):
    names = {"watson": "Professor", "brady": "Brady"}
    lines = [f"AI-generated debate (invented class, {len(scores['segments'])} segments). {title}. Models {pairing}. "
             f"Overall score {scores['overall']:.3f}", ""]
    seg = None
    for t in turns:
        if t["segment"] != seg:
            seg = t["segment"]
            sc = scores["segments"][seg - 1]
            lines += ["", f"== Segment {seg}: {t['segment_title']} (seed {t['segment_seed']}, score {sc['score']:.3f})", ""]
        mark = f"   [forced: {t['forced_position']}]" if t["forced_position"] else ""
        flag = f"   [flags: {'; '.join(t['flags'])}]" if t["flags"] else ""
        cut = f"   [cut after sentence {t['interrupted_after_sentence']}]" if t["interrupted_after_sentence"] else ""
        lines.append(f"{names[t['speaker']]}: {t['text']}{mark}{flag}{cut}")
    Path(path).write_text("\n".join(lines) + "\n")


def playlist_scores(turns, segments):
    per = [score_debate([t for t in turns if t["segment"] == i + 1], cfg, no_forced=1.0)
           for i, (cfg, _) in enumerate(segments)]
    return {"overall": st.mean(x["score"] for x in per), "segments": per}


def run_playlist(a, root, engine, prompt_ids, segments, train_rows, pairings, interrupts, deadline):
    """Every candidate debate over the segments; or, with --stitch, one debate whose segments use
    the given seeds in order (with carry on, segment 2 continues from segment 1 of the first seed,
    and so on: a true continuous exchange)."""
    idx = copy_index(train_rows)
    d = segments[0][0]["debate"]
    seeds = list(range(d["seed"], d["seed"] + d["debates"]))
    stitch = [int(x) for x in a.stitch.split(",")] if a.stitch else None
    if stitch and len(stitch) != len(segments):
        raise SystemExit(f"--stitch needs one seed per segment ({len(segments)})")
    base = root / "out" / "debate" / a.name
    summary, status = {}, "finished"
    for brady_key, watson_key in pairings:
        name = f"{brady_key}-vs-{watson_key}" + ("-interrupts" if interrupts else "")
        out = base / name
        out.mkdir(parents=True, exist_ok=True)
        pairing = {"brady": brady_key, "watson": watson_key}
        t1 = time.time()
        if stitch:
            label = "-".join(map(str, stitch))
            turns, prompts = run_segments(engine, prompt_ids, segments, stitch, pairing, carry=a.carry,
                                          interrupts=interrupts, policy=a.catchphrase_policy)
            for t in turns:
                t["copy_flags"] = copy_flags(t["text"], idx, "Watson-GPT train")
            sc = playlist_scores(turns, segments)
            wglib.write_jsonl(out / f"stitched_{label}.jsonl", turns)
            wglib.write_jsonl(out / f"stitched_{label}.prompts.jsonl", prompts)
            wglib.save_json(out / f"stitched_{label}.score.json", sc, indent=1)
            write_playlist_txt(out / f"stitched_{label}.txt", f"Stitched from seeds {label}", turns, sc,
                               f"{brady_key} vs {watson_key}")
            summary[name] = {"stitched": stitch, "overall": sc["overall"], "seconds": round(time.time() - t1, 1),
                             "turns_flagged": sum(bool(t["flags"]) for t in turns)}
            continue
        done = {}
        for s in seeds:
            f = out / f"cand_seed{s}.jsonl"
            if f.exists():
                done[s] = wglib.read_jsonl(f)
        for s in seeds:
            if s in done:
                continue
            if deadline and time.time() > deadline:
                status = "time limit reached; run again to continue"
                break
            turns, prompts = run_segments(engine, prompt_ids, segments, [s] * len(segments), pairing, carry=a.carry,
                                          interrupts={k: v for k, v in interrupts.items() if k[0] == s},
                                          policy=a.catchphrase_policy)
            for t in turns:
                t["copy_flags"] = copy_flags(t["text"], idx, "Watson-GPT train")
            wglib.write_jsonl(out / f"prompts_seed{s}.jsonl", prompts)
            wglib.write_jsonl(out / f"cand_seed{s}.jsonl", [{"seed": s, **t} for t in turns])  # last: marks it done
            done[s] = [{"seed": s, **t} for t in turns]
        if status != "finished":
            break
        scores = {s: playlist_scores(done[s], segments) for s in seeds}
        overall = sorted(seeds, key=lambda s: (-round(scores[s]["overall"], 9), s))
        per_segment = {str(i + 1): [{"rank": r + 1, "seed": s, **scores[s]["segments"][i]} for r, s in enumerate(
            sorted(seeds, key=lambda s, i=i: (-round(scores[s]["segments"][i]["score"], 9), s)))]
            for i in range(len(segments))}
        for f in out.glob("[0-9][0-9]_seed*.txt"):
            f.unlink()
        for r, s in enumerate(overall, 1):
            write_playlist_txt(out / f"{r:02d}_seed{s}.txt", f"Rank {r}, seed {s}", done[s], scores[s],
                               f"{brady_key} vs {watson_key}")
        wglib.save_json(out / "ranking.json", {
            "criteria": score_debate.__doc__, "overall_rule": "the mean of the segments' scores",
            "carry": a.carry, "catchphrase_policy": a.catchphrase_policy,
            "segments": [sess["title"] for _, sess in segments],
            "overall": [{"rank": r, "seed": s, "overall": scores[s]["overall"]} for r, s in enumerate(overall, 1)],
            "per_segment": per_segment}, indent=1)
        summary[name] = {"debates": len(seeds), "seconds": round(time.time() - t1, 1),
                         "turns_flagged": sum(bool(t["flags"]) for s in seeds for t in done[s]),
                         "turns_copy_flagged": sum(bool(t["copy_flags"]) for s in seeds for t in done[s]),
                         "best_overall": scores[overall[0]]["overall"],
                         "best_seed_per_segment": {k: v[0]["seed"] for k, v in per_segment.items()}}
    wglib.save_json(base / "summary.json", {"pairings": summary, "status": status, "carry": a.carry,
                                            "configs": [str(x) for x in a.configs]}, indent=1)
    return {"status": status, "pairings": summary}


def copycheck(a) -> int:
    """The copy check against other train rows (on the Mac: Brady-GPT's), counts only; writes
    copy_flags_<name>.json beside each pairing's debates.jsonl."""
    idx = copy_index([r for f in a.rows for r in wglib.read_jsonl(f)])
    total = 0
    folders = sorted({f.parent for pat in ("debates.jsonl", "cand_seed*.jsonl", "stitched_*.jsonl")
                      for f in Path(a.debates).rglob(pat) if not f.name.endswith(".prompts.jsonl")})
    for folder in folders:
        files = [f for pat in ("debates.jsonl", "cand_seed*.jsonl", "stitched_*.jsonl") for f in sorted(folder.glob(pat))
                 if not f.name.endswith(".prompts.jsonl")]
        n, flags = 0, []
        for f in files:
            for r in wglib.read_jsonl(f):
                n += 1
                fl = copy_flags(r["text"], idx, a.label)
                if fl:
                    flags.append({"file": f.name, "seed": r.get("seed"), "turn": r["turn"], "flags": fl})
        wglib.save_json(folder / f"copy_flags_{a.label.replace(' ', '_')}.json", flags, indent=1)
        total += len(flags)
        print(f"{folder.relative_to(a.debates) if folder != Path(a.debates) else '.'}: {n} turns, "
              f"{len(flags)} with a 12-word run from {a.label}")
    return 1 if total else 0


def debate_lines(path):
    """[(line number, speaker or model, text)] of a debate file: jsonl (one turn per line) or the .txt."""
    out = []
    for n, line in enumerate(Path(path).read_text().split("\n"), start=1):
        if not line.strip():
            continue
        if str(path).endswith(".jsonl"):
            r = json.loads(line)
            out.append((n, r.get("model") or r.get("speaker"), r["text"]))
        else:
            m = re.match(r"^(Professor|Brady): (.*)$", line)
            if m:
                out.append((n, m.group(1), re.sub(r"\s+\[(forced|flags|cut after)[^\]]*\]", "", m.group(2))))
    return out


def professor_terms(watson_data, config):
    """The professor's own name terms (lower case), in memory only: the teacher id of most of Watson's
    classes (their class pages), named as a grader in the outcome assessments."""
    import csv
    from collections import Counter

    ids = Counter()
    for r in csv.DictReader(open(Path(watson_data) / "split.csv")):
        listing = config.RAW_DIR / str(r["class_id"]) / "listing.json"
        if listing.exists():
            tid = (json.loads(listing.read_text()).get("class") or {}).get("teacher-user-id")
            if tid is not None:
                ids[tid] += 1
    if not ids:
        return set()
    tid, terms = ids.most_common(1)[0][0], set()
    for path in config.RAW_DIR.glob("*/outcome_assessments.json"):
        for x in json.loads(path.read_text()) or []:
            g = x.get("grader-user") or {}
            if g.get("id") == tid:
                for k in ("first-name", "last-name"):
                    terms |= {t.lower() for t in str(g.get(k) or "").split()}
    return terms


NAMECHECK_FAIL = ("roster name", "roster short form", "roster misspelling", "unrostered call-on", "near a roster name")


def namecheck(a) -> int:
    """Mac only (the rosters never go to the pod): one debate file checked with Brady-GPT's roster
    tools (names.py: every class roster and grader), plus the roster-free guard. Prints counts and
    line numbers only, never a name or a word of text. Kinds per line:
      fail   roster name (a roster name, or a common-word one with a name signal after it), roster
             short form, roster misspelling (names.py's own fuzzy rule), unrostered call-on
             (names.py's rule for rare words called on), near a roster name (a capitalised word,
             not a common English word, within 2 edits of a roster name, that the roster-free guard
             also flags: the spelling the masker missed)
      check  ambiguous (a common-word roster name opening a sentence with no name signal: almost
             always the ordinary word), guard (the roster-free guard; read the line)
      info   the owner's and the professor's own names (allowed)
    Exit 1 if any line has a fail kind."""
    sys.path.insert(0, str(Path(a.brady_gpt).expanduser()))
    import names as N
    from oncue import config, privacy
    from scribe_core.text import levenshtein

    nd = privacy._needles(N.people(), [], salt=None, extra_terms=[], exclude=list(config.BRADY_VARIANTS), allow=[])
    N.needles = lambda: nd        # names only: hashed ids are not names (and would load the big tables)
    prof, owner = professor_terms(a.watson_data, config), {v.lower() for v in config.BRADY_VARIANTS}
    common = privacy._common_words()
    roster = {t.lower() for t in privacy.roster_terms(N.people()) if " " not in t and t.isalpha()}
    by_len = {}
    for t in roster:
        by_len.setdefault(len(t), []).append(t)
    rows_paths = a.rows if a.rows is not None and len(a.rows) else [
        p for p in (Path(a.watson_data) / "sft/train.jsonl",
                    Path(a.brady_gpt).expanduser() / "data/sft_classmates/train.jsonl") if p.exists()]
    rows = [r for p in rows_paths for r in wglib.read_jsonl(p)]
    segs = [(c, c["session"]) for c in (load_config(x) for x in (a.configs or []))]
    guard = NameGuard(name_vocab(rows), config_allow(segs))
    del rows

    def near(word):
        low = word.lower()
        return min((levenshtein(low, t) for k in range(len(low) - 2, len(low) + 3) for t in by_len.get(k, ())),
                   default=9)

    lines = {}
    turns = debate_lines(a.debate)
    for n, who, text in turns:
        kinds = set()
        for kind, term, start in nd.find(text):
            if kind != "name":
                continue
            toks = set(term.lower().split())
            if toks <= prof or toks <= owner:
                kinds.add("own name (owner or professor)")
            elif N.is_common_word_name(term) and N.is_ambiguous(text, start, start + len(term)):
                kinds.add("ambiguous")
            else:
                kinds.add("roster name")
        if N.nickname_re() and N.nickname_re().search(text):
            kinds.add("roster short form")
        if any(N.is_misspelled_name(m.group(1)) for m in N.VOCATIVE.finditer(text)):
            kinds.add("roster misspelling")
        if N.unrostered_names(text):
            kinds.add("unrostered call-on")
        hits = guard(text)
        if hits:
            kinds.add("guard")
        if any(w.lower() not in common and w.lower() not in roster and near(w) <= 2 for _, w in hits):
            kinds.add("near a roster name")
        lines[n] = (who, kinds)
    out = {"file": Path(a.debate).name, "turns": len(turns), "professor_name_terms_found": len(prof), "kinds": {}}
    for k in (*NAMECHECK_FAIL, "ambiguous", "guard", "own name (owner or professor)"):
        hit = sorted(n for n, (_, ks) in lines.items() if k in ks)
        out["kinds"][k] = {"lines": hit, "by_speaker": {w: sum(1 for n in hit if lines[n][0] == w)
                                                        for w in sorted({lines[n][0] for n in hit})}}
    fail = sorted({n for n, (_, ks) in lines.items() if ks & set(NAMECHECK_FAIL)})
    out["fail_lines"], out["status"] = fail, "FAIL" if fail else "PASS"
    print(json.dumps(out, indent=1))
    return 1 if fail else 0


def folder_measures(folder, segments_cfg=None, seconds=None):
    """The pilot table's row for one folder of candidates (cand_seed*.jsonl, prompts_seed*.jsonl):
    numbers only. segments_cfg: [cfg] for the theme words of each segment (on-topic share)."""
    folder = Path(folder)
    cands = {f.name: wglib.read_jsonl(f) for f in sorted(folder.glob("cand_seed*.jsonl"))}
    turns = [t for ts in cands.values() for t in ts]
    if not turns:
        return None
    per_debate = [debate_measures(ts) for ts in cands.values()]
    segs = sorted({(f, t.get("segment", 1)) for f, ts in cands.items() for t in ts})
    words = [t["words"] for t in turns]
    logs = [c for t in turns for c in t.get("candidates", [])]
    themed = []
    for t in turns:
        if segments_cfg:
            cfg = segments_cfg[t.get("segment", 1) - 1]
            theme = re.compile(r"\b(" + "|".join(re.escape(w) for w in cfg["scoring"]["theme_words"]) + r")\b", re.I)
            themed.append(bool(theme.search(t["text"])))
    instructed = [t for t in turns if t.get("instruction")]
    window_turns, ask_cut = [], 0
    for f in sorted(folder.glob("prompts_seed*.jsonl")):
        for pr in wglib.read_jsonl(f):
            if pr["speaker"] == "watson":
                parts = pr["prompt"].split("\n\n")
                block = next((b for b in parts if all(wgformat.SPEAKER.match(x) for x in b.split("\n"))), "")
                window_turns.append(len(block.split("\n")) if block else 0)
    ask_cut = sum(1 for t in turns if t["speaker"] == "watson" and t["words"] > wgformat.ASK_WORDS)
    nat = [m["natural_end_share"] for m in per_debate if m["natural_end_share"] is not None]
    by_sp = {sp: [t["words"] for t in turns if t["speaker"] == sp] for sp in ("watson", "brady")}
    return {"debates": len(cands), "turns": len(turns), "turns_per_segment": len(turns) / max(1, len(segs)),
            "words_median": st.median(words), "words_min": min(words), "words_max": max(words),
            "words_median_watson": st.median(by_sp["watson"]) if by_sp["watson"] else None,
            "words_median_brady": st.median(by_sp["brady"]) if by_sp["brady"] else None,
            "natural_end_share": st.mean(nat) if nat else None,
            "candidates_natural_end_share": sum(c["ended"] for c in logs) / len(logs) if logs else None,
            "continuation_start_share": st.mean(m["continuation_start_share"] for m in per_debate),
            "candidates_mid_start_share": sum(c["mid_start"] for c in logs) / len(logs) if logs else None,
            "engagement": st.mean(m["engagement"] for m in per_debate if m["engagement"] is not None),
            "on_topic_share": st.mean(themed) if themed else None,
            "instruction_leak_share": (sum(t["instruction_leak"] for t in instructed) / len(instructed)) if instructed else None,
            "attempts_per_turn": st.mean(t["attempts"] for t in turns),
            "flagged_turns": sum(bool(t["flags"]) for t in turns),
            "watson_window_turns_mean": st.mean(window_turns) if window_turns else None,
            "professor_turns_over_ask_words": ask_cut, "seconds": seconds}


PILOT_ARMS = {
    "A": {"turn_mode": "capped"},
    "B": {"turn_mode": "natural", "engage": "none", "pick": "first"},
    "C": {"turn_mode": "natural", "engage": "ask", "pick": "first"},
    "D": {"turn_mode": "natural", "engage": "activity", "pick": "first"},
    "E": {"turn_mode": "natural", "engage": "none", "pick": "engage"},
    "F": {"turn_mode": "natural", "engage": "ask", "pick": "engage"},
    "G": {"turn_mode": "natural", "engage": "readings", "pick": "first"},
}
PILOT_COLUMNS = ("turns_per_segment", "words_median", "words_min", "words_max", "natural_end_share",
                 "continuation_start_share", "engagement", "on_topic_share", "instruction_leak_share",
                 "attempts_per_turn", "flagged_turns", "watson_window_turns_mean", "seconds")


def run_pilot(a, root, engine, prompt_ids, playlist, train_rows, pairings, deadline):
    """Each arm (PILOT_ARMS) over the same segments and seeds: out/debate/<name>/<arm>/<pairing>/,
    then pilot_table.json and pilot_table.md (numbers only) in out/debate/<name>/. Every segment
    runs `min_exchanges` exchanges (`--pilot-segment-words 0`), or to the given speech budget; the
    capped arm runs the same number of turns, so the arms compare like for like."""
    import copy

    table, status = {}, "finished"
    for arm in [x.strip() for x in a.pilot.split(",") if x.strip()]:
        segs = copy.deepcopy(playlist)
        for cfg, _ in segs:
            debate_settings(cfg)
            cfg["debate"].update(PILOT_ARMS[arm])
            cfg["debate"]["segment_words"] = a.pilot_segment_words
            cfg["debate"]["turns"] = 2 * cfg["debate"]["min_exchanges"] if a.pilot_segment_words == 0 else cfg["debate"]["turns"]
            cfg["debate"]["debates"], cfg["debate"]["seed"] = a.pilot_seeds, 0
        b = copy.copy(a)
        b.name, b.stitch = f"{a.name}/{arm}", None
        t0 = time.time()
        res = run_playlist(b, root, engine, prompt_ids, segs, train_rows, pairings, {}, deadline)
        seconds = round(time.time() - t0, 1)
        for pair in res["pairings"]:
            table[f"{arm} {pair}"] = {"arm": arm, "settings": PILOT_ARMS[arm],
                                      **(folder_measures(root / "out" / "debate" / b.name / pair, [c for c, _ in segs],
                                                         seconds) or {})}
        if res["status"] != "finished":
            status = res["status"]
            break
    out = root / "out" / "debate" / a.name
    wglib.save_json(out / "pilot_table.json", {"arms": PILOT_ARMS, "measures_doc": debate_measures.__doc__,
                                               "engagement_doc": engage_score.__doc__, "table": table}, indent=1)
    lines = ["| arm | " + " | ".join(PILOT_COLUMNS) + " |", "|" + "---|" * (len(PILOT_COLUMNS) + 1)]
    for k, r in table.items():
        lines.append(f"| {k} | " + " | ".join("" if r.get(c) is None else (f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]))
                                             for c in PILOT_COLUMNS) + " |")
    (out / "pilot_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return {"status": status, "table": table}


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    cc = sub.add_parser("copycheck", help="12-word runs copied from train rows (counts only)")
    cc.add_argument("--debates", required=True, help="the out/debate folder")
    cc.add_argument("--rows", nargs="+", required=True, help="train jsonl files")
    cc.add_argument("--label", default="Brady-GPT train")
    ms = sub.add_parser("measure", help="the pilot table's measures for a folder of candidates (numbers only)")
    ms.add_argument("--debates", required=True, help="a folder holding cand_seed*.jsonl")
    ms.add_argument("--configs", nargs="*", help="the segments' configs, for the on-topic share")
    nc = sub.add_parser("namecheck", help="Mac only: the roster check of one debate file (counts and line numbers "
                                          "only); exit 1 if any line holds a rostered name")
    nc.add_argument("--debate", required=True, help="a cand_seed*.jsonl, debates.jsonl or .txt")
    nc.add_argument("--brady-gpt", default="~/ai_lab/experiments/brady-gpt", help="holds names.py (the rosters' tools)")
    nc.add_argument("--watson-data", default=str(Path(__file__).resolve().parents[1] / "private/data/watson"),
                    help="Watson's data folder: split.csv (to find the professor) and sft/train.jsonl")
    nc.add_argument("--rows", nargs="*", help="masked rows for the roster-free guard's vocabulary (default: Watson's "
                                              "train rows and Brady-GPT's classmates' train rows, as on the pod)")
    nc.add_argument("--configs", nargs="*", help="the session configs (their words are allowed)")
    cp = sub.add_parser("catchphrase", help="his real rate and Watson-GPT's (counts only)")
    cp.add_argument("--data", required=True, help="Watson's data folder (holds sft/): ~/p3w/data/watson, or private/data/watson")
    cp.add_argument("--out", required=True, help="the folder holding <run>/generations: ~/p3w/out, or private/runs/watson/out")
    cp.add_argument("--run", default="watson")
    ap.add_argument("--root")
    ap.add_argument("--config", default=str(Path(__file__).with_name("debate") / "wizards.toml"))
    ap.add_argument("--run", default="watson", help="Watson-GPT variant A's run")
    ap.add_argument("--run-b", default=wglib.RUN_B, help="Watson-GPT variant B's run")
    ap.add_argument("--pairings", default="auto", help="brady_key:watson_key,...; auto = brady_b:watson, "
                                                       "brady_b:watson_b once trained, base:base")
    ap.add_argument("--base")
    ap.add_argument("--code")
    ap.add_argument("--debates", type=int, default=0)
    ap.add_argument("--turns", type=int, default=0)
    ap.add_argument("--min-words", type=int, default=0)
    ap.add_argument("--max-words", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=0)
    ap.add_argument("--candidates", type=int, default=0)
    ap.add_argument("--interrupts", help="JSON list of {seed, turn, after_sentence} (with --configs also "
                                         "segment, and turn counts within the segment): the second pass")
    ap.add_argument("--configs", nargs="+", help="a playlist: one debate = these configs' segments, in order")
    ap.add_argument("--name", default="segments", help="the playlist's folder under out/debate/")
    ap.add_argument("--carry", action=argparse.BooleanOptionalAction, default=True,
                    help="one continuous class (the earlier segments stay in the class so far); --no-carry: fresh starts")
    ap.add_argument("--catchphrase-policy", choices=["playlist", "per-segment"], default="playlist",
                    help="playlist: forced at the start of his first turn of segment 1 and once in a later segment "
                         "(call_on); per-segment: each config's own rules")
    ap.add_argument("--stitch", help="seedA,seedB,...: one debate whose segment i is driven by seed i")
    ap.add_argument("--turn-mode", choices=["capped", "natural"], help="override the configs' turn_mode")
    ap.add_argument("--pick", choices=["first", "engage"], help="override the configs' pick")
    ap.add_argument("--engage", choices=["none", "ask", "activity", "readings"], help="override the instruction placement")
    ap.add_argument("--segment-words", type=int, default=0, help="natural mode: words of speech per segment")
    ap.add_argument("--min-exchanges", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=0)
    ap.add_argument("--max-turn-words", type=int, default=0)
    ap.add_argument("--min-turn-words", type=int, default=0)
    ap.add_argument("--natural-max-new-tokens", type=int, default=0)
    ap.add_argument("--pilot", help="arms to compare, e.g. A,B,C,D,E,F (PILOT_ARMS), with --configs")
    ap.add_argument("--pilot-seeds", type=int, default=3)
    ap.add_argument("--pilot-segment-words", type=int, default=0,
                    help="0: every segment runs min_exchanges exchanges (capped arm: as many turns)")
    ap.add_argument("--given-names", help="optional list of given names (one per line) for the name guard")
    ap.add_argument("--minutes", type=float, default=0)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd == "copycheck":
        return copycheck(a)
    if a.cmd == "measure":
        cfgs = [load_config(c) for c in (a.configs or [])]
        m = folder_measures(a.debates, cfgs or None)
        print(json.dumps(m, indent=1))
        return 0
    if a.cmd == "namecheck":
        return namecheck(a)
    if a.cmd == "catchphrase":
        print(json.dumps(catchphrase_report(a.data, a.out, [a.run]), indent=1))
        return 0
    if not a.root:
        raise SystemExit("--root is needed")
    return 0 if run(a)["status"] == "finished" else 3


if __name__ == "__main__":
    sys.exit(main())
