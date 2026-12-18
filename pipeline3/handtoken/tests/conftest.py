"""Synthetic classes only: Pipeline 1's invented world. No real data, no real people."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]            # pipeline3/
for p in (ROOT, ROOT.parent / "pipeline1"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from oncue import labels, pcw, synthetic  # noqa: E402

from handtoken import stream  # noqa: E402


def synthetic_classes(n: int, seed: int, minutes: float = 30.0) -> list[dict]:
    out = []
    for sc in synthetic.world(n, seed, minutes=minutes):
        tb = synthetic.truth_tables(sc)
        pts = labels.points(sc.class_id, tb)
        out.append({"cid": sc.class_id, "tables": tb, "points": pts,
                    "materials": pcw.class_materials(sc.raw["class_edit_page"]),
                    "course": sc.meta.get("course_code", "X") if hasattr(sc, "meta") else "X"})
    return out


@pytest.fixture(scope="session")
def classes() -> list[dict]:
    return synthetic_classes(4, 7)


@pytest.fixture(scope="session")
def streams(classes) -> list:
    return [stream.build(c["cid"], c["tables"], c["points"], materials=c["materials"])
            for c in classes]


@pytest.fixture(scope="session")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("allenai/Olmo-3-1025-7B",
                                                          local_files_only=True)
    except Exception:
        pytest.skip("the OLMo tokenizer is not in the local cache")
