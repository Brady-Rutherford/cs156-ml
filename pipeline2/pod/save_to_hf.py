"""On the MAC: save this run's notebook and key results to my PRIVATE Hugging Face model repo.

    cd ~/ai_lab/experiments/brady-gpt
    HF_HUB_OFFLINE=0 uv run python ~/cs156-ml/pipeline2/pod/save_to_hf.py [--dry-run]

Uploads to `<repo>/eval/2026-12-03/` (default repo: bradyrutherford/minerva-olmo3-7b-B, the final
model): the executed notebook, RESULTS.md (the key points), the aggregate result files, the plan
written before the test was scored (PREREG.md), the paper draft and the figure pack. It refuses
unless the repo exists and is private: the notebook shows real test examples, and nothing derived
from class data goes to a public Hugging Face repo. No weights are touched.
"""

import argparse
import sys
from pathlib import Path

P2 = Path(__file__).resolve().parents[1]
FILES = [("brady_gpt_pipeline.ipynb", "brady_gpt_pipeline.ipynb"),
         ("RESULTS.md", "README.md"),  # shown as the folder's page
         ("pod/PREREG.md", "PREREG.md"),
         ("results/test_scores.json", "results/test_scores.json"),
         ("results/like_check.json", "results/like_check.json"),
         ("results/cv_handraise.json", "results/cv_handraise.json"),
         ("results/encoder_adaptation.json", "results/encoder_adaptation.json"),
         ("results/eye_test.json", "results/eye_test.json"),
         ("paper/paper.pdf", "paper_draft.pdf"),
         ("figures/all_figures.pdf", "all_figures.pdf")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default="bradyrutherford/minerva-olmo3-7b-B")
    ap.add_argument("--folder", default="eval/2026-12-03")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    info = api.model_info(args.repo)
    if not info.private:
        sys.exit(f"{args.repo} is not private: nothing uploaded")
    ops, missing = [], []
    for local, remote in FILES:
        path = P2 / local
        if path.exists():
            ops.append(CommitOperationAdd(path_in_repo=f"{args.folder}/{remote}", path_or_fileobj=str(path)))
            print(f"  {local} ({path.stat().st_size / 1e6:.2f} MB) -> {args.folder}/{remote}")
        else:
            missing.append(local)
    if missing:
        print("not there, skipped:", ", ".join(missing))
    if args.dry_run:
        print(f"dry run: {len(ops)} files would go to {args.repo} (private: {info.private})")
        return
    commit = api.create_commit(repo_id=args.repo, repo_type="model", operations=ops,
                               commit_message="Pipeline 2 run of 3 Dec 2026: test results, notebook, paper draft")
    print(f"uploaded {len(ops)} files to {args.repo} (private): {commit.commit_url}")


if __name__ == "__main__":
    main()
