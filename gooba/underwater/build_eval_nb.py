"""Builds underwater_eval.ipynb: the exact validation/test/clean/distortion protocol of the training notebook, for any weights.

    python build_eval_nb.py            -> underwater_eval.ipynb (next to this file)

The data-reading and clean-subset code is copied from nb_source.py line by line (checked by the asserts below),
so a model scored here is scored on exactly the same images as in our results.
"""
import json
import sys
from pathlib import Path

here = Path(__file__).parent
src = (here / "nb_source.py").read_text(encoding="utf-8").splitlines()


def take(first, last, starts, ends):
    """lines first..last (1-based, inclusive) of nb_source.py; the asserts catch a drifted file."""
    assert src[first - 1].strip().startswith(starts), (first, src[first - 1])
    assert src[last - 1].strip().startswith(ends), (last, src[last - 1])
    return "\n".join(src[first - 1:last])


cells = []
md = lambda s: cells.append(("markdown", s.strip("\n")))
code = lambda s: cells.append(("code", s.strip("\n")))

md("""
# SmallTrash-Net · evaluate any model on the dataset
Dataset: **detect underwater** (Roboflow). This notebook scores one or several weights files on **exactly** the images and subsets used in our training notebook:

| set | what it is |
|---|---|
| val, test | the dataset's own splits (val resized to 640 on the long side, test at original size) |
| clean val, clean test | the val/test images that have **no near-identical frame in train** (the honest score: the images come from video) |
| 9 distortion sets | the clean val images with one underwater-style distortion each (cast, low contrast, blur, noise, JPEG, dark, low resolution, one combined set not used in our training) |

**Before running** (Kaggle): Accelerator GPU (T4) · Internet on · Add-ons > Secrets > `ROBOFLOW_API_KEY`.
**Your models**: add them as a Kaggle *Dataset* (`.pt` or `.onnx` files), attach it to the notebook; every weights file under `/kaggle/input` is scored.
Or set `UW_WEIGHTS` to a comma-separated list of paths. Then Save Version > Save & Run All. Results: `/kaggle/working/eval_out`.
""")
md("## Settings")
code('''
import os, json, subprocess, sys, glob
WEIGHTS = [w.strip() for w in os.environ.get("UW_WEIGHTS", "").split(",") if w.strip()]
IMGSZ = int(os.environ.get("UW_IMGSZ", 640))          # the jury measures at 640
LEAK_MODE = "report"                                   # keep the dataset's split; "clean" subsets are scored separately
TWIN = 0.98                                            # thumbnail correlation above this = same scene moments apart
WORKSPACE, PROJECT, VERSION = "fatmas-workspace-kgmvv", "detect-underwater-lfukb", 1
LOCAL_DATA = os.environ.get("UW_DATA", "")             # folder holding data.yaml, to skip the download
WORK = os.environ.get("UW_WORK", "/kaggle/temp/uw_eval")
OUT = os.environ.get("UW_OUT", "/kaggle/working/eval_out")
IN_KAGGLE = os.path.isdir("/kaggle/working")
import torch
DEVICE = os.environ.get("UW_DEVICE", "0" if torch.cuda.is_available() else "cpu")
if not WEIGHTS and IN_KAGGLE:
    WEIGHTS = sorted(p for p in glob.glob("/kaggle/input/**/*", recursive=True) if p.lower().endswith((".pt", ".onnx")))
assert WEIGHTS, "no weights found: attach a Kaggle dataset holding .pt/.onnx files, or set UW_WEIGHTS"
print("device", DEVICE, "| models to score:", *WEIGHTS, sep="\\n  ")
if IN_KAGGLE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.226", "roboflow", "onnx", "onnxruntime"], check=True)
''')
code("import hashlib\nimport math, random, shutil, time, traceback, collections\n" + take(44, 53, "import glob", "print(f\"[{") .replace("import glob, math, random, shutil, time, traceback, collections\n", ""))
md("## 1. Download")
code(take(59, 83, "def find_yaml", "log(\"source:"))
md("## 2. Read the splits and find the clean subsets (same code as training)")
code(take(92, 182, "import hashlib", "log(json.dumps(report"))
md("## 3. Build the evaluation sets")
code(take(276, 296, "def write_label", "return dst")
     + "\n\nEVAL = WORK / \"eval\"\nif EVAL.exists():\n    shutil.rmtree(EVAL)\n"
     + take(306, 322, "FILES = {}", "log(\"resized and linked"))
code('''
def yml_for(folder, name):
    p = WORK / f"{name}.yaml"
    yaml.safe_dump({"train": str(folder / "images"), "val": str(folder / "images"), "test": str(folder / "images"), "names": NAMES}, open(p, "w"))
    return p

SETS = {"val": ("val", yml_for(EVAL / "val", "val")), "test": ("test", yml_for(EVAL / "test", "test")),
        "val_clean": ("val", yml_for(EVAL / "val_clean", "val_clean")), "test_clean": ("test", yml_for(EVAL / "test_clean", "test_clean"))}
sizes = {"val": splits["val"], "test": splits["test"],
         "val_clean": [x for x, c in zip(splits["val"], CLEAN["val"]) if c], "test_clean": [x for x, c in zip(splits["test"], CLEAN["test"]) if c]}
print("set          images  objects   (the numbers every score below is based on)")
for k, v in sizes.items():
    print(f"{k:11s} {len(v):7d} {sum(len(x['boxes']) for x in v):8d}")
''')
md("""
## 4. Distortion sets
Each one is applied to the **clean validation** images, boxes unchanged. The first eight are single, named effects (formulas of Nabahirwa et al., arXiv 2509.17561 for the casts; ranges are ours).
`combined` is the held-out set from our training notebook (gamma + colour gains + blur + JPEG q30): none of our training copies used it.
""")
code('''
def cast(a, beta, A, d=1.5):
    t = np.exp(-np.array(beta) * d)
    return a * t + np.array(A) * (1 - t)

def jpeg(im, q):
    p = WORK / "tmp.jpg"; im.save(p, quality=q)
    return Image.open(p).convert("RGB")

def arr(im): return np.asarray(im.convert("RGB"), np.float32) / 255.0
def img(a): return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))

DIST = {
    "blue_cast":    lambda im, r: img(cast(arr(im), (0.12, 0.07, 0.03), (0.05, 0.10, 0.25))),
    "green_cast":   lambda im, r: img(cast(arr(im), (0.12, 0.04, 0.08), (0.05, 0.20, 0.10))),
    "low_contrast": lambda im, r: img((arr(im) * 0.6 - 128 / 255) * 0.6 + 128 / 255),
    "blur":         lambda im, r: im.convert("RGB").filter(ImageFilter.GaussianBlur(2.5)),
    "noise":        lambda im, r: img(arr(im) + r.normal(0, 0.03, arr(im).shape)),
    "jpeg_q20":     lambda im, r: jpeg(im.convert("RGB"), 20),
    "dark":         lambda im, r: img((arr(im) ** 1.8) * 0.6),
    "low_res":      lambda im, r: im.convert("RGB").resize((im.width // 2, im.height // 2), Image.BILINEAR).resize(im.size, Image.BILINEAR),
    "combined":     lambda im, r: held_out(im, r),
}
''' + "\n" + take(450, 455, "def held_out", "return Image.open(p)") + '''

DISTORTED = {}
clean_files = [f for f, ok_ in zip(FILES["val"], CLEAN["val"]) if ok_]
for name, fn in DIST.items():
    folder = WORK / "dist" / name
    (folder / "images").mkdir(parents=True, exist_ok=True); (folder / "labels").mkdir(exist_ok=True)
    rng = np.random.default_rng(99)
    for dst, _ in clean_files:
        fn(Image.open(dst), rng).save(folder / "images" / (dst.stem + ".jpg"), quality=95)
        shutil.copy(EVAL / "val" / "labels" / (dst.stem + ".txt"), folder / "labels")
    DISTORTED[name] = ("val", yml_for(folder, "dist_" + name))
log("distortion sets built:", list(DISTORTED))

# one sample sheet so a human can look at them
OUT.mkdir(parents=True, exist_ok=True)
sample = Image.open(clean_files[0][0]).convert("RGB")
tiles = [("original", sample)] + [(n, DIST[n](sample, np.random.default_rng(1)).convert("RGB")) for n in DIST]
w, h = 320, 180
sheet = Image.new("RGB", (w * 5, (h + 18) * 2), "white"); d = ImageDraw.Draw(sheet)
for i, (n, im) in enumerate(tiles):
    x, y = (i % 5) * w, (i // 5) * (h + 18)
    sheet.paste(im.resize((w, h)), (x, y + 18)); d.text((x + 4, y + 3), n, fill="black")
sheet.save(OUT / "distortions.jpg")
''')
md("## 5. Score every model on every set")
code('''
from ultralytics import YOLO, settings
settings.update({"wandb": False, "raytune": False})
cpu = DEVICE == "cpu"
ALL_SETS = {**SETS, **{"dist_" + k: v for k, v in DISTORTED.items()}}

''' + take(468, 473, "def evaluate", "return {") + '''

RESULTS = {}
for wpath in WEIGHTS:
    name = Path(wpath).stem
    if name in RESULTS:
        name = name + Path(wpath).suffix.replace(".", "_")
    RESULTS[name] = {"file": wpath, "size_MB": round(Path(wpath).stat().st_size / 1e6, 2)}
    for key, (split, yml) in ALL_SETS.items():
        try:
            RESULTS[name][key] = evaluate(wpath, yml, split, f"{name}_{key}")
        except Exception as e:
            traceback.print_exc(); RESULTS[name][key] = {"error": str(e)}
    if not wpath.lower().endswith(".onnx"):
        try:
            RESULTS[name]["val_fp16"] = evaluate(wpath, SETS["val"][1], "val", f"{name}_fp16", half=True)["mAP50-95"]
        except Exception as e:
            RESULTS[name]["val_fp16"] = None
    json.dump(RESULTS, open(OUT / "results_eval.json", "w"), indent=1)      # saved after every model
    log("scored", name, "val", round(RESULTS[name]["val"].get("mAP50-95", float("nan")), 4))
''')
md("## 6. Report")
code('''
def g(r, k, m="mAP50-95"):
    return r.get(k, {}).get(m, float("nan"))
lines = ["# Evaluation of the weights on the detect-underwater dataset", "",
         "Images / objects: " + "; ".join(f"{k} {len(v)} / {sum(len(x['boxes']) for x in v)}" for k, v in sizes.items()), "",
         "## mAP50-95", "", "| model | MB | val | test | clean val | clean test | test recall | test mAP50 | FP16 val |", "|---|---|---|---|---|---|---|---|---|"]
for n, r in RESULTS.items():
    fp16 = r.get("val_fp16")
    lines.append(f"| {n} | {r['size_MB']} | {g(r,'val'):.4f} | {g(r,'test'):.4f} | {g(r,'val_clean'):.4f} | {g(r,'test_clean'):.4f} | "
                 f"{g(r,'test','recall'):.4f} | {g(r,'test','mAP50'):.4f} | " + (f"{fp16:.4f}" if fp16 else "n/a") + " |")
lines += ["", "## Distortions (clean val images, mAP50-95)", "", "| model | clean val | " + " | ".join(DIST) + " |", "|---|---|" + "---|" * len(DIST)]
for n, r in RESULTS.items():
    lines.append(f"| {n} | {g(r,'val_clean'):.4f} | " + " | ".join(f"{g(r, 'dist_' + k):.4f}" for k in DIST) + " |")
lines += ["", "## Per class, test mAP50-95", "", "| class | " + " | ".join(RESULTS) + " |", "|---|" + "---|" * len(RESULTS)]
for c in NAMES:
    lines.append(f"| {c} | " + " | ".join(f"{RESULTS[n].get('test', {}).get('per_class', {}).get(c, {}).get('mAP50-95', float('nan')):.3f}" for n in RESULTS) + " |")
lines += ["", "Read it carefully: val/test contain near-copies of training frames (video), so prefer the clean columns. "
          "A difference under about 0.005 between two models is inside the seed-to-seed spread we measured, so it is not a real difference."]
(OUT / "eval_summary.md").write_text("\\n".join(lines), encoding="utf-8")
print("\\n".join(lines))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(12, 4.5)); cols = ["val_clean"] + ["dist_" + k for k in DIST]; x = np.arange(len(cols)); wd = 0.8 / max(1, len(RESULTS))
for i, (n, r) in enumerate(RESULTS.items()):
    ax.bar(x + i * wd, [g(r, c) for c in cols], wd, label=n)
ax.set_xticks(x + 0.4 - wd / 2, ["clean val"] + list(DIST), rotation=30, ha="right"); ax.set_ylabel("mAP50-95"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "distortions.png", dpi=130); plt.close(fig)
log("DONE: results in", OUT)
''')


def notebook():
    out = []
    for kind, text in cells:
        lines = text.splitlines(keepends=True)
        if kind == "markdown":
            out.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            out.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines})
    return {"cells": out, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


if __name__ == "__main__":
    target = here / "underwater_eval.ipynb"
    target.write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    # every code cell must at least parse
    for kind, text in cells:
        if kind == "code":
            compile(text, "cell", "exec")
    print("wrote", target, len(cells), "cells")
