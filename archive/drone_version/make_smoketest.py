"""Builds local copies of SmallTrash_Net_Kaggle.ipynb: same cells, plus a LOCAL OVERRIDES cell after CONFIG.
Every fix therefore lives in the Kaggle notebook; the local copies only change paths and sizes.

    .venv/Scripts/python make_smoketest.py          -> smoketest.ipynb  (60 images, yolo26n, 2 epochs)
    .venv/Scripts/python make_smoketest.py train    -> localtrain.ipynb (full data, yolo26s, 80 epochs, batch 8)
    .venv/Scripts/jupyter nbconvert --to notebook --execute --inplace smoketest.ipynb --ExecutePreprocessor.timeout=-1
"""
import sys, nbformat as nbf

MODE = sys.argv[1] if len(sys.argv) > 1 else "smoke"
SETTINGS = {
    "smoke": ('Path("out").resolve()', 'time.strftime("run_%Y%m%d_%H%M%S")', 'SUBSET, MODEL, EPOCHS, BATCH = 60, "yolo26n.pt", 2, 4'),
    "train": ('Path("out").resolve() / "train_yolo26s_e80"', 'time.strftime("train_%Y%m%d_%H%M%S")',
              'SUBSET, MODEL, EPOCHS, BATCH = None, "yolo26s.pt", 80, 8'),
}
out_dir, work_name, sizes = SETTINGS[MODE]
OVERRIDES = f'''# ---- LOCAL OVERRIDES ({MODE}; added by make_smoketest.py, not in the Kaggle notebook)
import time
DATA_ROOT = Path("data/Data").resolve()      # read-only: nothing is ever written there
WORK      = Path("work").resolve() / {work_name}   # fresh folder per run: no stale tiles, nothing deleted
OUT       = {out_dir}
{sizes}
WORKERS   = 0       # Windows: each dataloader worker loads ~2 GB of CUDA DLLs -> "paging file too small" (WinError 1455)
CLEAN_TILES = False # never delete anything locally
WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
import torch; print("CUDA available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-> device=cpu")'''

nb = nbf.read("SmallTrash_Net_Kaggle.ipynb", as_version=4)
cells = []
for c in nb.cells:
    if c.cell_type == "code" and c.source.lstrip().startswith("!pip"):
        c = nbf.v4.new_code_cell("import ultralytics; ultralytics.checks()   # packages come from ./.venv (no pip here)")
    cells.append(c)
    if c.cell_type == "code" and "DATA_ROOT  =" in c.source:
        cells.append(nbf.v4.new_code_cell(OVERRIDES))
nb.cells = cells
name = {"smoke": "smoketest.ipynb", "train": "localtrain.ipynb"}[MODE]
nbf.write(nb, name)
print("wrote", name, "with", len(nb.cells), "cells")
