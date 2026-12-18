"""Transcribe the CS156 classes that pipeline 1 never transcribed, into a separate folder.

Same code and settings as pipeline 1's `oncue transcribe` (Scribe v3, Deepgram nova-3, diarized,
lowres, privacy "ids", json + jsonl, English, speaker fusion), but every path points at
`pipeline3/private/data/p1_extra/` (git-ignored). Nothing under pipeline1/data is written.
No code in pipeline1/oncue or ~/Minervas_scribe is changed: this file only calls it.

    ../.venv/bin/python pipeline3/tools/p1_extra_transcribe.py fetch [--class CID ...]
    ../.venv/bin/python pipeline3/tools/p1_extra_transcribe.py preflight [--class CID ...] [--urls]
    ../.venv/bin/python pipeline3/tools/p1_extra_transcribe.py dryrun --class CID
    ../.venv/bin/python pipeline3/tools/p1_extra_transcribe.py transcribe [--class CID ...]
    ../.venv/bin/python pipeline3/tools/p1_extra_transcribe.py manifest

(run from the repo root, cs156-ml/). Steps:

* fetch: pipeline 1's `harvest.run_sync` (Scribe's `scribe sync`) with a client that only lets
  through section SECTION_ID and the chosen classes, then `harvest.class_edit_page` (GET).
  The pre-class-work fetch is skipped: it needs a Forum POST.
* preflight: no money. Files present, recording minutes, main-room voice events (the professor
  is only labelled when some student mic events exist), Brady's own events, the teacher id,
  and with --urls whether Forum offers a lowres recording (the signed URL is never shown).
* dryrun: no money. Runs `transcribe_many` on one class with a provider that replays an
  existing saved ASR file (no download, no Deepgram) into a throwaway folder, checks the file
  names and headers, then deletes the folder.
* transcribe: Deepgram, one class at a time, temp media deleted after each class. Classes
  whose transcript exists are skipped (never paid twice). At most one retry after a transient
  error. Stops at the first failed class or if the cost estimate passes COST_STOP_USD.
* manifest: validates each transcript against pipeline 1's CS156 transcripts and writes
  MANIFEST.json (counts only).

Output only counts and durations: no transcript text, names, user ids, cookies, keys or
signed URLs are printed.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[2]                       # cs156-ml
P1 = REPO / "pipeline1"
sys.path.insert(0, str(P1))

from oncue import config, events, harvest, transcribe  # noqa: E402
from scribe_core.forum_events import (  # noqa: E402
    kebab,
    main_room_info,
    normalize_events,
    parse_voice_events,
    recording_timeline,
    room_key,
    teacher_id,
    timeline_duration,
)
from scribe_core.schema import class_block  # noqa: E402

OUT = REPO / "pipeline3" / "private" / "data" / "p1_extra"
SCRIBE = OUT / "scribe"
RAW = SCRIBE / "raw"
TRANSCRIPTS = OUT / "transcripts"
SPLIT_NAME = "extra"
WORK = OUT / "_work"                    # Scribe's per-job temp dir (video, audio); emptied
LOGS = OUT / "logs"
MANIFEST = OUT / "MANIFEST.json"
REF_TRANSCRIPTS = P1 / "data" / "transcripts"   # read only: the pipeline 1 transcripts

SECTION_ID = 13536
SESSIONS = {104722: 3, 105072: 8, 105082: 13, 105145: 22, 105149: 23, 105151: 24, 105153: 25}
COURSE = "CS156"

# Deepgram pre-recorded nova-3, pay as you go, per audio minute. Base rate; pipeline 3's plan
# measured about $0.40 a class, which is this rate. HIGH adds diarization and keyterm add-ons
# in case they are billed separately (an upper bound for the stop rule).
RATE_USD_PER_MIN = 0.0043
RATE_HIGH_USD_PER_MIN = 0.0043 + 0.0020 + 0.0013
COST_STOP_USD = 6.0
MIN_FREE_GB = 2.0
MAX_ATTEMPTS = 2                        # one retry at most after a transient error

_URL_RE = re.compile(r"https?://[^\s'\"<>)]+")


def safe(text, limit: int = 240) -> str:
    """Error text with every URL cut to its host, then truncated."""
    def host(m):
        parts = urlsplit(m.group(0))
        return f"{parts.scheme}://{parts.hostname or '?'}/<cut>"
    s = transcribe.redact_error(str(text))
    s = _URL_RE.sub(host, s)
    return s if len(s) <= limit else s[:limit] + "..."


class _SafeFormatter(logging.Formatter):
    def format(self, record):
        return safe(super().format(record), 300)


class _QuietDownloads(logging.Filter):
    """Scribe reports download progress per megabyte: keep only the first line per class."""

    def __init__(self):
        super().__init__()
        self.seen: set[str] = set()

    def filter(self, record):
        msg = record.getMessage()
        if "[downloading]" in msg:
            key = msg.split("[downloading]")[0]
            if key in self.seen:
                return False
            self.seen.add(key)
        return True


def setup_logging() -> None:
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(_SafeFormatter("%(asctime)s %(name)s %(levelname)s %(message)s", "%H:%M:%S"))
    h.addFilter(_QuietDownloads())
    root = logging.getLogger()
    root.handlers[:] = [h]
    root.setLevel(logging.INFO)
    for noisy in ("urllib3", "requests", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def free_gb() -> float:
    return shutil.disk_usage(Path.home()).free / 1e9


def class_ids(ns) -> list[int]:
    ids = [int(c) for c in (ns.class_ids or SESSIONS)]
    bad = [c for c in ids if c not in SESSIONS]
    if bad:
        raise SystemExit(f"not one of the seven classes: {bad}")
    return ids


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


# --------------------------------------------------------------------------- fetch


class OnlyThese:
    """A ForumClient view that lists one section and only the chosen classes in it. Every
    request still goes through the real ForumClient (cookie only to forum.minerva.edu, no
    redirects, /api/v1/class-users refused)."""

    def __init__(self, client, section_id: int, ids):
        self._client = client
        self._sid = str(section_id)
        self._ids = {int(c) for c in ids}
        self.found: set[int] = set()

    def sections(self, past: bool = False):
        return [s for s in self._client.sections(past=past)
                if isinstance(s, dict) and str(s.get("id")) == self._sid]

    def classes(self, section_id, *args, **kwargs):
        items = self._client.classes(section_id, *args, **kwargs)
        keep = [it for it in items or [] if isinstance(it, dict)
                and it.get("id") is not None and int(it["id"]) in self._ids]
        self.found |= {int(it["id"]) for it in keep}
        return keep

    def __getattr__(self, name):
        return getattr(self._client, name)


def cmd_fetch(ns) -> int:
    ids = class_ids(ns)
    config.load_env()
    client = harvest.make_forum_client(rate_per_sec=harvest.HARVEST_RATE_PER_S)
    view = OnlyThese(client, SECTION_ID, ids)
    rc = harvest.run_sync(SCRIBE, client=view, schedules=False)
    missing = sorted(set(ids) - view.found)
    print(f"fetch: scribe sync rc={rc}; {len(view.found)}/{len(ids)} classes listed in section "
          f"{SECTION_ID}" + (f"; NOT listed: {missing}" if missing else ""))
    got = [c for c in ids if (RAW / str(c) / "_complete.json").exists()]
    summary = harvest.harvest_classes(got, client=client, pcw=False, raw_dir=RAW)
    print("fetch: class_edit_page: " + ", ".join(f"{k} {v}" for k, v in summary.items()))
    print(f"fetch: Forum GETs made: {client.requests_made}")
    return 0 if rc == 0 and not missing and not summary["failed"] else 1


# --------------------------------------------------------------------------- preflight


def class_facts(cid: int, me_id: str | None) -> dict:
    d = RAW / str(cid)
    klass = kebab(read_json(d / "class.json") or {})
    listing = read_json(d / "listing.json") or {}
    evs = normalize_events(read_json(d / "events.json") or [])
    segs = recording_timeline(klass)
    room, method = main_room_info(evs)
    voice = parse_voice_events(evs, segs, room_id=room)
    users = {v.get("user_id") for v in voice if v.get("user_id") is not None}
    mine = [v for v in voice if me_id is not None and str(v.get("user_id")) == str(me_id)]
    dur = timeline_duration(segs)
    # Scribe picks the room with the most voice events as the main room. When that room has
    # few users and covers a short stretch while another room covers the class, the pick is
    # probably a breakout room (same pattern as 4 pipeline-1 CS156 classes).
    per_room = []
    for key in {room_key(e) for e in evs if e.get("event-type") == "voice"}:
        rv = parse_voice_events(evs, segs, room_id=key)
        ts = [v["start"] for v in rv if v.get("start") is not None]
        per_room.append({"main": str(key) == str(room), "n": len(rv),
                         "users": len({v.get("user_id") for v in rv}),
                         "span_min": round((max(ts) - min(ts)) / 60, 1) if ts else 0.0})
    main_r = next((r for r in per_room if r["main"]), None)
    half_min = 0.5 * dur / 60 if dur else None
    suspect = bool(main_r and half_min and main_r["span_min"] < half_min and any(
        r["users"] > main_r["users"] and r["span_min"] > half_min
        for r in per_room if not r["main"]))
    title = str(klass.get("title") or "")
    m = re.search(r"session\s*(\d+)", title, re.IGNORECASE)
    bundle = {"class": klass, "listing": listing}
    return {
        "class_id": cid,
        "files": sorted(p.name for p in d.glob("*.json")) if d.exists() else [],
        "complete_status": (read_json(d / "_complete.json") or {}).get("status"),
        "course_code": transcribe.course_code_of({"class": klass, "listing": listing}),
        "date": str(class_block(klass, cid).get("date") or "")[:10] or None,
        "session_from_title": int(m.group(1)) if m else None,
        "n_recording_sessions": len(segs),
        "recording_min": None if dur is None else round(dur / 60, 1),
        "main_room_method": method,
        "n_events": len(evs),
        "n_main_voice_events": len(voice),
        "n_main_voice_users": len(users),
        "n_brady_voice_events": len(mine),
        "teacher_id_known": teacher_id(bundle) is not None,
        "voice_rooms": sorted(per_room, key=lambda r: -r["n"]),
        "main_room_suspect": bool(suspect),
    }


def cmd_preflight(ns) -> int:
    ids = class_ids(ns)
    config.load_env()
    me_id = events.load_me_id(SCRIBE)
    print(f"preflight: me.json present: {me_id is not None}; salt set: "
          f"{bool(_salt_or_none())}; free disk {free_gb():.1f} GB")
    client = harvest.make_forum_client() if ns.urls else None
    total_min, ok = 0.0, True
    for cid in ids:
        f = class_facts(cid, me_id)
        provider = None
        try:
            provider = transcribe.provider_for(f["course_code"])
        except ValueError as exc:
            provider = f"refused ({safe(exc, 80)})"
        f["provider"] = provider
        if client is not None:
            try:
                urls = client.recording_urls(cid)
                f["lowres_url_offered"] = bool(urls.get("lowres"))
            except Exception as exc:  # noqa: BLE001
                f["lowres_url_offered"] = f"error: {safe(exc, 120)}"
        problems = []
        if "class.json" not in f["files"] or "listing.json" not in f["files"]:
            problems.append("missing class/listing")
        if f["course_code"] != COURSE:
            problems.append("course")
        if provider != "deepgram":
            problems.append("provider")
        if not f["n_main_voice_events"]:
            problems.append("no main-room voice events: the professor would not be labelled")
        if not f["teacher_id_known"]:
            problems.append("no teacher id (the professor would be the stand-in id)")
        if f["session_from_title"] not in (None, SESSIONS[cid]):
            problems.append(f"title says session {f['session_from_title']}")
        if f.get("lowres_url_offered") is False:
            problems.append("no lowres recording")
        f["problems"] = problems
        ok &= not problems
        total_min += f["recording_min"] or 0.0
        print(json.dumps(f))
    print(f"preflight: {len(ids)} classes, {total_min:.1f} recording minutes; cost estimate "
          f"${total_min * RATE_USD_PER_MIN:.2f} (base) to ${total_min * RATE_HIGH_USD_PER_MIN:.2f} "
          f"(with add-ons); {'OK' if ok else 'PROBLEMS'}")
    return 0 if ok else 1


def _salt_or_none():
    try:
        return config.id_salt()
    except RuntimeError:
        return None


# --------------------------------------------------------------------------- transcribe


def _clear_work() -> list[str]:
    left = [str(p.relative_to(WORK)) for p in WORK.rglob("*") if p.is_file()] \
        if WORK.exists() else []
    shutil.rmtree(WORK, ignore_errors=True)
    return left


def _run(cid: int, out_dir: Path, *, provider_factory=None, run_log=None,
         client_factory=None) -> dict:
    kwargs = dict(out_dir=out_dir, raw_dir=RAW, scribe_dir=SCRIBE, workdir_root=WORK,
                  split_of={cid: SPLIT_NAME}, workers=1, provider=None,
                  require_strict_res=True, run_log=run_log if run_log is not None else
                  LOGS / "transcribe_runs.csv")
    if provider_factory is not None:
        kwargs["provider_factory"] = provider_factory
    if client_factory is not None:
        kwargs["client_factory"] = client_factory
    rows = transcribe.transcribe_many([cid], **kwargs)
    return rows[0]


def cmd_dryrun(ns) -> int:
    """No Deepgram, no download: replay a saved pipeline-1 ASR file through the same call."""
    from hosts.cli import SavedASR

    ids = class_ids(ns)
    cid = ids[0]
    config.load_env()
    ref = sorted(REF_TRANSCRIPTS.rglob(f"{COURSE}_*_asr.json"))[-1]
    tmp = OUT / "_dryrun"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        row = _run(cid, tmp, provider_factory=lambda name: SavedASR(ref), run_log=False)
        print("dryrun row:", json.dumps({k: (safe(v) if k == "error" and v else v)
                                         for k, v in row.items()}))
        files = sorted(str(p.relative_to(tmp)) for p in tmp.rglob("*") if p.is_file())
        print("dryrun files:", files)
        ok = row["status"] == "ok" and len(files) == 3
        for p in tmp.rglob("*_ids.json"):
            t = read_json(p)
            print("dryrun header:", json.dumps({"schema": t.get("schema"),
                                                "privacy": t.get("privacy"),
                                                "generator": t.get("generator"),
                                                "class_id": t["class"]["id"]}))
        left = _clear_work()
        print(f"dryrun: work dir files left: {len(left)}")
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"dryrun: removed {tmp.name}/ (exists now: {tmp.exists()})")


def cmd_transcribe(ns) -> int:
    ids = class_ids(ns)
    config.load_env()
    if not _salt_or_none():
        print("transcribe: no ID salt; stop")
        return 1
    transcribe.TRANSCRIBE_ATTEMPTS = MAX_ATTEMPTS          # at most one retry per class
    setup_logging()
    me_id = events.load_me_id(SCRIBE)
    print(f"transcribe: free disk before {free_gb():.1f} GB")
    spent_min = _billed_minutes()
    for cid in ids:
        facts = class_facts(cid, me_id)
        already = transcribe.find_transcript(cid, "asr", TRANSCRIPTS) and \
            transcribe.find_transcript(cid, "ids", TRANSCRIPTS)
        if already:
            print(f"class {cid}: transcript exists, skipped (not paid again)")
            continue
        projected = (spent_min + (facts["recording_min"] or 100.0)) * RATE_HIGH_USD_PER_MIN
        if projected > COST_STOP_USD:
            print(f"class {cid}: STOP, projected cost ${projected:.2f} > ${COST_STOP_USD}")
            return 1
        if free_gb() < MIN_FREE_GB:
            print(f"class {cid}: STOP, only {free_gb():.1f} GB free")
            return 1
        t0 = time.time()
        row = _run(cid, TRANSCRIPTS)
        left = _clear_work()
        err = safe(row["error"]) if row.get("error") else None
        print(f"class {cid}: status={row['status']} words={row['n_words']} "
              f"calibration={row['calibration_status']} {time.time() - t0:.0f}s; "
              f"temp files left after the run: {len(left)}; free disk {free_gb():.1f} GB"
              + (f"; error: {err}" if err else ""))
        if row["status"] != "ok":
            print(f"class {cid}: FAILED; stopping the batch (rerun the same command to resume)")
            return 1
        spent_min = _billed_minutes()
    print(f"transcribe: done; audio minutes so far {spent_min:.1f}; free disk after "
          f"{free_gb():.1f} GB")
    return 0


def _billed_minutes() -> float:
    total = 0.0
    for p in TRANSCRIPTS.rglob("*_asr.json") if TRANSCRIPTS.exists() else []:
        total += float((read_json(p) or {}).get("duration") or 0.0) / 60
    return total


# --------------------------------------------------------------------------- manifest


def transcript_stats(path: Path) -> dict:
    t = read_json(path)
    sp = t.get("speakers") or {}
    words = int((t.get("alignment") or {}).get("n_words") or 0)
    prof = sum(int(v.get("words") or 0) for v in sp.values() if v.get("role") == "professor")
    me = sum(int(v.get("words") or 0) for v in sp.values() if v.get("is_me"))
    attributed = sum(int(v.get("words") or 0) for v in sp.values())
    return {"t": t, "words": words, "prof": prof, "me": me, "attributed": attributed,
            "n_speakers": len(sp), "n_prof_speakers": sum(v.get("role") == "professor"
                                                          for v in sp.values()),
            "n_utt": len(t.get("utterances") or [])}


def cmd_manifest(ns) -> int:
    ref_paths = sorted(p for p in REF_TRANSCRIPTS.rglob(f"{COURSE}_*_ids.json"))
    refs = [transcript_stats(p) for p in ref_paths]
    ref0 = refs[-1]["t"]
    ref_keys = list(ref0.keys())
    ref_asr = {k: ref0["asr"].get(k) for k in ("provider", "model", "language", "mode",
                                                "diarized", "source_res")}
    rng = lambda xs: [min(xs), max(xs)] if xs else None  # noqa: E731
    reference = {
        "n_classes": len(refs),
        "words": rng([r["words"] for r in refs]),
        "professor_words": rng([r["prof"] for r in refs]),
        "professor_share": rng([round(r["prof"] / r["words"], 3) for r in refs if r["words"]]),
        "utterances": rng([r["n_utt"] for r in refs]),
        "speakers": rng([r["n_speakers"] for r in refs]),
        "schema": ref0.get("schema"), "generator": ref0.get("generator"),
        "privacy": ref0.get("privacy"), "asr": ref_asr,
    }
    classes, total_min = [], 0.0
    for cid, session in SESSIONS.items():
        ids_p = transcribe.find_transcript(cid, "ids", TRANSCRIPTS)
        asr_p = transcribe.find_transcript(cid, "asr", TRANSCRIPTS)
        f = class_facts(cid, events.load_me_id(SCRIBE)) if (RAW / str(cid)).exists() else {}
        row = {"class_id": cid, "session": session, "date": f.get("date"),
               "recording_minutes": f.get("recording_min")}
        if ids_p is None or asr_p is None:
            row["warnings"] = ["no transcript"]
            classes.append(row)
            continue
        s = transcript_stats(ids_p)
        t = s["t"]
        jsonl = ids_p.with_suffix(".jsonl")
        n_jsonl = sum(1 for _ in open(jsonl, encoding="utf-8")) if jsonl.exists() else None
        asr = read_json(asr_p) or {}
        audio_min = round(float(asr.get("duration") or 0) / 60, 2)
        total_min += audio_min
        al = t.get("alignment") or {}
        cal = al.get("calibration") or {}
        warn = []
        if list(t.keys()) != ref_keys:
            warn.append(f"top-level keys differ: {sorted(set(t) ^ set(ref_keys))}")
        for k in ("schema", "generator", "privacy"):
            if t.get(k) != ref0.get(k):
                warn.append(f"{k} differs")
        asr_hdr = {k: (t.get("asr") or {}).get(k) for k in ref_asr}
        if asr_hdr != ref_asr:
            warn.append(f"asr header differs: {asr_hdr}")
        if n_jsonl != s["n_utt"]:
            warn.append(f"jsonl lines {n_jsonl} != utterances {s['n_utt']}")
        if not al.get("cluster_map"):
            warn.append("empty cluster_map")
        if s["n_prof_speakers"] != 1:
            warn.append(f"{s['n_prof_speakers']} professor speakers")
        share = round(s["prof"] / s["words"], 3) if s["words"] else None
        if not 11000 <= s["words"] <= 17000:
            warn.append(f"words {s['words']} outside the CS156 range 11,000-17,000")
        if not 8700 <= s["prof"] <= 14600:
            warn.append(f"professor words {s['prof']} outside the CS156 range 8,700-14,600")
        if share is not None and reference["professor_share"] and not (
                reference["professor_share"][0] - 0.05 <= share
                <= reference["professor_share"][1] + 0.05):
            warn.append(f"professor share {share} outside the CS156 range "
                        f"{reference['professor_share']}")
        if not cal.get("applied"):
            warn.append(f"calibration not applied ({cal.get('status')})")
        if f.get("main_room_suspect"):
            warn.append("main room probably mis-detected: Scribe's busiest voice room is a "
                        "short, few-user (breakout-like) room while another room spans the "
                        "class; speaker labels (professor share) are doubtful. The ASR is "
                        "saved, so alignment can be redone for free with the right room.")
        row.update({
            "audio_minutes": audio_min,
            "words": s["words"],
            "professor_words": s["prof"],
            "professor_share": share,
            "brady_words": s["me"],
            "unattributed_words": s["words"] - s["attributed"],
            "n_speakers": s["n_speakers"],
            "n_utterances": s["n_utt"],
            "calibration": {"status": cal.get("status"), "applied": cal.get("applied"),
                            "method": cal.get("method"),
                            "max_residual_s": cal.get("max_residual_s")},
            "timing_check": al.get("timing"),
            "how_mix": al.get("how_mix"),
            "n_clusters_mapped": len(al.get("cluster_map") or {}),
            "brady_voice_events": f.get("n_brady_voice_events"),
            "main_room_voice_events": f.get("n_main_voice_events"),
            "main_room_method": al.get("main_room_method"),
            "voice_rooms": f.get("voice_rooms"),
            "main_room_suspect": f.get("main_room_suspect"),
            "files": [p.name for p in (asr_p, ids_p, jsonl)],
            "scribe_warnings": t.get("warnings") or [],
            "warnings": warn,
        })
        classes.append(row)
    done = [c for c in classes if "words" in c]
    manifest = {
        "what": "CS156 classes not transcribed by pipeline 1, transcribed with the same code and "
                "settings (Scribe v3 via oncue.transcribe.transcribe_many)",
        "made_by": "pipeline3/tools/p1_extra_transcribe.py",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "section_id": SECTION_ID,
        "layout": {"raw": "scribe/raw/<class_id>/", "transcripts": f"transcripts/{SPLIT_NAME}/"},
        "not_fetched": "pcw_template/pcw_doc/pcw_meta (pre-class work needs a Forum POST)",
        "settings": {"provider": "deepgram", "model": "nova-3", "language": "en",
                     "diarized": True, "source_res": "lowres", "strict_res": True,
                     "url_mode": config.TRANSCRIBE_URL_MODE,
                     "privacy": config.TRANSCRIBE_PRIVACY,
                     "formats": list(config.TRANSCRIBE_FORMATS)},
        "classes": classes,
        "totals": {
            "classes_transcribed": len(done),
            "words": sum(c["words"] for c in done),
            "professor_words": sum(c["professor_words"] for c in done),
            "deepgram_audio_minutes": round(total_min, 2),
            "estimated_cost_usd": round(total_min * RATE_USD_PER_MIN, 2),
            "estimated_cost_usd_with_addons": round(total_min * RATE_HIGH_USD_PER_MIN, 2),
            "rate_note": f"${RATE_USD_PER_MIN}/min nova-3 pre-recorded pay-as-you-go (pipeline 3 "
                         f"plan measured about $0.40 a class); the upper figure adds diarization "
                         f"and keyterm add-ons at ${RATE_HIGH_USD_PER_MIN - RATE_USD_PER_MIN:.4f}/min "
                         "in case they are billed separately",
        },
        "reference_pipeline1_cs156": reference,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    for c in classes:
        print(json.dumps({k: c.get(k) for k in ("class_id", "session", "date",
                                                "recording_minutes", "audio_minutes", "words",
                                                "professor_words", "professor_share",
                                                "brady_words", "n_speakers", "n_utterances",
                                                "warnings")}))
    print("totals:", json.dumps(manifest["totals"]))
    print("reference:", json.dumps({k: reference[k] for k in ("n_classes", "words",
                                                               "professor_words",
                                                               "professor_share", "speakers")}))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="p1_extra_transcribe")
    p.add_argument("command", choices=["fetch", "preflight", "dryrun", "transcribe", "manifest"])
    p.add_argument("--class", dest="class_ids", action="append", type=int, metavar="CID")
    p.add_argument("--urls", action="store_true", help="preflight: ask Forum for the lowres URL")
    ns = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    return {"fetch": cmd_fetch, "preflight": cmd_preflight, "dryrun": cmd_dryrun,
            "transcribe": cmd_transcribe, "manifest": cmd_manifest}[ns.command](ns)


if __name__ == "__main__":
    sys.exit(main())
