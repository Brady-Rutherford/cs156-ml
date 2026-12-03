"""On the POD: put the class-adapted sentence encoders into a PRIVATE Hugging Face repo.

Run from the Mac, with the Hugging Face login piped in and never written on the pod:

    ssh -p PORT USER@HOST 'HF_HUB_OFFLINE=0 ~/brady-gpt/.venv/bin/python ~/p2/upload_encoders.py all_classes fold_0' \
        < ~/.cache/huggingface/token

Each named folder under ~/oncue-cv/encoders goes to <repo>/<name>; encoders/README.md, if there,
becomes the repo's page. The encoders were fine-tuned on masked class transcripts (classmates'
and professors' speech), so the repo is created private and the upload stops if it is not.
"""

import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
from huggingface_hub import HfApi  # noqa: E402

REPO = os.environ.get("ENCODER_REPO", "bradyrutherford/minerva-bge-large-class-adapted")
ROOT = Path.home() / "oncue-cv" / "encoders"


def main(names):
    token = sys.stdin.read().strip()
    if not token:
        sys.exit("pipe the Hugging Face login in on stdin")
    api = HfApi(token=token)
    api.create_repo(REPO, private=True, repo_type="model", exist_ok=True)
    if not api.model_info(REPO).private:
        sys.exit(f"{REPO} is not private: nothing uploaded")
    for name in names:
        folder = ROOT / name
        if not (folder / "model.safetensors").exists():
            sys.exit(f"no encoder at {folder}")
        # the folder's own README.md is the base model's card, copied by the library: leave it out
        api.upload_folder(repo_id=REPO, folder_path=str(folder), path_in_repo=name, ignore_patterns=["README.md"],
                          commit_message=f"{name}: bge-large-en-v1.5 adapted to class text (3 Dec 2026)")
        print(f"uploaded {name} ({sum(f.stat().st_size for f in folder.rglob('*') if f.is_file()) / 1e9:.2f} GB)")
    card = ROOT / "README.md"
    if card.exists():
        api.upload_file(repo_id=REPO, path_or_fileobj=str(card), path_in_repo="README.md",
                        commit_message="What these encoders are and how they were trained")
        print("uploaded README.md")
    info = api.model_info(REPO)
    print(f"{REPO}: private={info.private}, {len(info.siblings)} files")


if __name__ == "__main__":
    main(sys.argv[1:] or ["all_classes"])
