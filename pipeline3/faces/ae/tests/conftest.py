"""Synthetic images only: no real face, no real person, no real class."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                                  # pipeline3/
for p in (ROOT, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synth import blob_dataset  # noqa: E402


@pytest.fixture()
def blobs(tmp_path) -> Path:
    return blob_dataset(tmp_path / "blobs.npz")
