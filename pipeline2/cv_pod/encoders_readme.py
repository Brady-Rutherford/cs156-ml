"""Write the README that travels with the adapted encoders (run on the Mac after assemble.py).

    .venv/bin/python pipeline2/cv_pod/encoders_readme.py > README.md      # then copied beside the weights

Reads the pulled adaptation.json files and pipeline2/results/{cv_handraise,encoder_adaptation}.json.
Aggregates only: no transcript text.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENC = REPO / "pipeline1" / "data" / "results" / "cv5" / "pod" / "encoders"
RES = REPO / "pipeline2" / "results"
ALL = "all classes (out-of-fold)"


def main() -> int:
    runs = {p.parent.name: json.loads(p.read_text()) for p in sorted(ENC.glob("*/adaptation.json"))}
    cv = json.loads((RES / "cv_handraise.json").read_text()) if (RES / "cv_handraise.json").exists() else {}
    ada = json.loads((RES / "encoder_adaptation.json").read_text()) if (RES / "encoder_adaptation.json").exists() else {}
    any_run = next(iter(runs.values()))
    st = any_run["settings"]
    out = []
    w = out.append
    w("# Sentence encoders adapted to Brady's class transcripts (CS156 Pipeline 2)")
    w("")
    w("**Private. These weights were trained on masked transcripts of real classes, classmates' speech "
      "included. They must never go to a public place: no public Hugging Face repo, no GitHub, no shared drive.**")
    w("")
    w("## What they are")
    w("")
    w(f"- Base model: `{any_run['base']}` (1,024 numbers per text), every weight fine-tuned.")
    w("- Training signal: none of the hand-raise labels or raise times. Only which frame follows which.")
    w(f"- Pairs: consecutive frames (frame i, frame i+1) of the same class, from the masked, normalised frames "
      f"table (lowercase, no punctuation, names removed). Both frames need at least {st['min_words_per_frame']} "
      "words and different text.")
    w(f"- Loss: {st['loss']}. One pass, {st['optimizer']}, learning rate {st['lr']}, batch {st['batch']} pairs, "
      f"warm-up over the first {int(100 * st['warmup_share'])}% of steps then linear decay, weight decay "
      f"{st['weight_decay']}, {st['precision']}, at most {st['max_length_tokens']} tokens per frame in training, seed {st['seed']}.")
    w("- At use time the encoders read up to the base model's 512 tokens, so longer texts (pre-class answers) are not cut.")
    w("- Format: sentence-transformers (`SentenceTransformer('<folder>')`); CLS pooling and normalisation as in the base model.")
    w("")
    w("## The folders")
    w("")
    w("| Folder | Trained on | Pairs | Steps | Held-out classes it never saw |")
    w("|---|---|---|---|---|")
    for name, r in runs.items():
        seen = f"{r['classes_trained_on']} classes" + (" (all of them)" if r["fold"] == "all" else f" (all but outer fold {r['fold']})")
        held = "none: it saw every class" if r["heldout_was_trained_on"] else f"outer fold {r['heldout_fold']}: {r['heldout_classes']} classes"
        w(f"| `{name}` | {seen} | {r['pairs_trained_on']:,} | {r['steps']:,} | {held} |")
    w("")
    w("Each folder's `adaptation.json` lists the class ids it was trained on, the loss curve and the retrieval numbers. "
      "The outer folds are those of `pipeline1/data/results/cv5/bge-small/outer_folds.csv` (5 folds by whole class, stratified by course).")
    w("")
    w("- `all_classes` is the one a later pipeline would reuse. A result computed with it on these same 446 classes is "
      "transductive: the encoder has read the text of the classes it is scored on (never their labels).")
    w("- `fold_K` encoders are for honest scoring of outer fold K.")
    w("")
    w("## Did the adaptation do anything? (no hand raises involved)")
    w("")
    w("Task: given a frame, find the true next frame among 1,000 candidates (the next frames of 999 other pairs), "
      "averaged over 5 sets of 1,000 pairs. Each encoder is tested on the classes of one outer fold; the loss is the "
      "training loss on a fixed sample of that fold's pairs.")
    w("")
    w("| Encoder | Tested on | Had it seen those classes? | Top-1 before | Top-1 after | Top-10 before | Top-10 after | Loss before | Loss after |")
    w("|---|---|---|---|---|---|---|---|---|")
    for name, r in runs.items():
        b, a = r["retrieval_before"], r["retrieval_after"]
        w(f"| `{name}` | outer fold {r['heldout_fold']} ({r['heldout_classes']} classes) | "
          f"{'yes' if r['heldout_was_trained_on'] else 'no'} | {100 * b['top1']:.1f}% | "
          f"{100 * a['top1']:.1f}% | {100 * b['top10']:.1f}% | {100 * a['top10']:.1f}% | "
          f"{r['loss_curve'][0]['heldout_loss']:.3f} | {r['loss_curve'][-1]['heldout_loss']:.3f} |")
    w("")
    w("## Hand-raise result (the reason they were built)")
    w("")
    if "bge-large-adapted" in cv:
        proto = ada.get("protocol", "?")
        w(f"Pipeline 1's final model (MLP + TCN), 5-fold cross-validated on 446 classes, AP_w with a 95% interval "
          f"(1,000 session resamples). Protocol of the adapted row: **{proto}**.")
        w("")
        w("| Embedding | AP_w | Raises warned | % of warnings right |")
        w("|---|---|---|---|")
        for tag in ("bge-small", "bge-large", "bge-large-adapted", "bge-large-adapted-transductive"):
            if tag in cv:
                r = cv[tag][ALL]["models"]["mlp_tcn_lr"]
                w(f"| {tag} | {r['AP_w']:.3f} ({r['AP_w_ci'][0]:.3f}-{r['AP_w_ci'][1]:.3f}) | {r['raises_warned']} of {r['raises']} | "
                  f"{100 * r['pct_warnings_right']:.1f}% |")
        w("")
        for k, v in cv.items():
            if "minus" in k:
                d, lo, hi = v["AP_w"]
                w(f"- {k}: {d:+.4f} (95% {lo:+.4f} to {hi:+.4f})")
        s = ada.get("strict_vs_transductive_fold0")
        if s:
            d, lo, hi = s["transductive_minus_strict"]["AP_w"]
            w(f"- Outer fold 0 only ({s['sessions']} classes): strict fold-0 encoder {s['strict']['AP_w']:.4f}, transductive encoder "
              f"{s['transductive']['AP_w']:.4f}; transductive minus strict {d:+.4f} (95% {lo:+.4f} to {hi:+.4f}).")
    else:
        w("Not run yet.")
    w("")
    w("## Where this came from")
    w("")
    w("Code: `pipeline2/cv_pod/adapt_encoder.py` (training), `pod_run.sh` and `pod_build.py` (features), "
      "`pipeline2/cv_handraise.py` (cross-validation), in the cs156-ml repository. Built 3 Dec 2026 on a rented GPU; "
      "the training text never left the Mac and that GPU.")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
