"""Run the Watson-GPT tests without pytest (Brady-GPT's environment has peft and trl but no pytest).

    /Users/brady/ai_lab/experiments/brady-gpt/.venv/bin/python watson/tests/run.py unit   # from pipeline3/
    /Users/brady/ai_lab/experiments/brady-gpt/.venv/bin/python watson/tests/run.py e2e
    ... run.py unit -k reference                                                           # a subset

Each test_* function runs in order; one that takes `tmp_path` gets a fresh temporary folder,
removed afterwards if it passed. Exit 1 if any test failed.
"""

from __future__ import annotations

import importlib
import inspect
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from helpers import Skipped  # noqa: E402

FILES = {"unit": "test_wg_unit", "e2e": "test_wg_e2e"}


def main(argv):
    which = argv[0] if argv else "unit"
    pattern = argv[argv.index("-k") + 1] if "-k" in argv else ""
    mod = importlib.import_module(FILES[which])
    tests = [(n, f) for n, f in vars(mod).items() if n.startswith("test_") and callable(f) and pattern in n]
    passed, skipped, failed = 0, 0, []
    for name, fn in tests:
        tmp = Path(tempfile.mkdtemp(prefix="wg-test-")) if "tmp_path" in inspect.signature(fn).parameters else None
        t0 = time.time()
        try:
            fn(tmp) if tmp else fn()
            passed += 1
            print(f"PASS {name} ({time.time() - t0:.1f} s)", flush=True)
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)
        except Skipped as e:
            skipped += 1
            print(f"SKIP {name}: {e}", flush=True)
        except Exception:  # noqa: BLE001
            failed.append(name)
            print(f"FAIL {name} ({time.time() - t0:.1f} s)" + (f", files kept in {tmp}" if tmp else ""), flush=True)
            traceback.print_exc()
    print(f"\n{passed} passed, {skipped} skipped, {len(failed)} failed" + (f": {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
