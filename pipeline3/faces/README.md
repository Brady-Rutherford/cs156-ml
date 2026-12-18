# Face snapshots

Colour snapshots of two video tiles, mine and the professor's, from class recordings. They feed
the autoencoders in `ae/` (CS156 Sessions 16-18).

## What it does
- `extract_crops.py` streams a recording (never stores it), takes one frame every 2 seconds, and
  saves the two tiles at native size. Tile positions come from Pipeline 1's stored scan.
  - **My tile:** the one Pipeline 1 matched to my name label.
  - **The professor's tile:** the leftmost strip tile, confirmed per class and per 5-minute
    window by the speaking ring at moments when no logged microphone is on.
  - Breakouts are skipped. Main-stage faces are off by default (`--no-stage`): their attribution
    is not validated yet.
- `census.py` prints counts and size distributions. Numbers only.
- `ae/` holds the autoencoders; see its README.

## Run of 14 Dec 2026
29 classes, 108,293 snapshots (47,690 mine, 60,603 the professor's), 35 minutes with 3 workers.
Tiles are 84x68 px at the median; the detected face is 21-25 px wide.

## Known flaw, and the guard
The tile strip can reorder between Pipeline 1's scan and the frame that is cropped, so a small
share of crops (about 1-1.5% of mine) showed another student's tile. `ae/dataset.py` therefore
checks the name label of every crop against that person's label in the same class and writes
the doubtful ones to a list. On 14 Dec all 9,473 listed crops were deleted from disk and from
the index (98,820 remain). **Run that check and delete the listed crops after any new
extraction, before looking at or using the images.**

## Privacy
Everything is written under `pipeline3/private/faces/` (git-ignored). No images, names or ids
belong in this folder's code, tests or documents.

## Commands (from the repo root)
```
.venv/bin/python pipeline3/faces/extract_crops.py --watson-classes --list          # plan only
.venv/bin/python pipeline3/faces/extract_crops.py --watson-classes --workers 3 --no-stage
.venv/bin/python pipeline3/faces/census.py
.venv/bin/python -m pytest pipeline3/faces -q                                      # synthetic frames
```
