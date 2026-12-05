"""Execute the generated notebooks top to bottom in SMOKE mode on this laptop (no pip, paths via BENCH_*).

    .venv/Scripts/python underwater/benchmark/run_local_smoke.py                    # every notebook, GPU if any
    .venv/Scripts/python underwater/benchmark/run_local_smoke.py nb_rfdetr_nano --device cpu
Work folders, executed notebooks and smoke results go to underwater/data/smoke/<notebook>/ (git-ignored).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
UNDERWATER = HERE.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebooks", nargs="*", help="nb_ultralytics nb_rfdetr_nano nb_deim_dfine_n (default: all built)")
    ap.add_argument("--data", default=str(UNDERWATER / "data" / "standin"), help="dataset root (searched recursively); the real data is checked on Kaggle with SMOKE=True")
    ap.add_argument("--device", default="0", help='"0" or "cpu"')
    ap.add_argument("--batch", default="4", help="small batch for the 4 GB laptop GPU")
    ap.add_argument("--model", default="yolo11n", help="nb_ultralytics model")
    a = ap.parse_args()
    names = a.notebooks or sorted(p.stem for p in (HERE / "notebooks").glob("nb_*.ipynb"))
    failed = []
    for name in names:
        nb = HERE / "notebooks" / f"{name.removesuffix('.ipynb')}.ipynb"
        work = UNDERWATER / "data" / "smoke" / nb.stem
        work.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, BENCH_LOCAL="1", BENCH_SMOKE="1", BENCH_DATA_ROOT=str(Path(a.data).resolve()),
                   BENCH_WORK=str(work), BENCH_WORKERS="0", BENCH_DEVICE=a.device, BENCH_BATCH=a.batch,
                   BENCH_MODEL=a.model, BENCH_ACCOUNT_TAG="local-smoke", PYTHONIOENCODING="utf-8")
        out = work / f"{nb.stem}.executed.ipynb"
        cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", str(nb),
               "--output", str(out), "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3"]
        print(f"\n=== {nb.name} -> {out}")
        t0 = time.time()
        rc = subprocess.run(cmd, env=env).returncode
        print(f"=== {nb.name}: exit {rc} in {(time.time() - t0) / 60:.1f} min")
        if rc:
            failed.append(nb.name)
    print("\nfailed:" if failed else "\nall notebooks ran top to bottom", *failed)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
