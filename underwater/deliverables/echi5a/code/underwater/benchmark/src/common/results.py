"""results/<run>_seed<k>.json writer (the schema aggregate.py reads) + result zip.

<run> = the model name for the benchmark config (dataset A, no pre-processing, no UW-Aug, full train = ablation A0),
else <model>_<ablation id> (e.g. yolo26n_A1, yolo26n_noext), so ablation runs of one model never overwrite each other.
Results jsons written before AUG / SUBSET existed have neither field: they count as aug "none", subset "all"."""
from __future__ import annotations

import importlib
import json
import platform
import sys
import time
import zipfile
from pathlib import Path

SCHEMA_VERSION = 1
# Ablation grid (dataset A). preproc "uw" = UW-Enh (common/underwater.py on every train/val/test image, before training
# and prediction); aug "uw" = UW-Aug (common/uw_aug.py, training images only, from teammate's notebook 04);
# subset "noext" = train without the external Seaclear images (train_noext.txt), "nocp" = without the cp_* copy-paste
# images. A0 / A1 keep the meaning (and run names) they had before UW-Aug existed.
ABLATIONS = {
    "A0": {"preproc": "none", "aug": "none", "subset": "all"},
    "A1": {"preproc": "uw", "aug": "none", "subset": "all"},
    "A2": {"preproc": "none", "aug": "uw", "subset": "all"},
    "A3": {"preproc": "uw", "aug": "uw", "subset": "all"},
    "noext": {"preproc": "none", "aug": "none", "subset": "noext"},
    "nocp": {"preproc": "none", "aug": "none", "subset": "nocp"},
}
ABLATION_IDS = {("A", v["preproc"], v["aug"], v["subset"]): k for k, v in ABLATIONS.items()}
ABLATION_LABELS = {"A0": "base", "A1": "UW-Enh", "A2": "UW-Aug", "A3": "UW-Aug + UW-Enh",
                   "noext": "base without Seaclear (external) images", "nocp": "base without copy-paste images"}


def ablation_id(dataset_version, preproc="none", aug="none", subset="all"):
    """'A' + none/none/all -> 'A0', +uw preproc -> 'A1', +uw aug -> 'A2', both -> 'A3', subset noext/nocp -> 'noext' /
    'nocp'; None for any other combination (e.g. dataset B, or a subset combined with UW-Enh)."""
    key = (str(dataset_version or "").strip().upper(), preproc or "none", aug or "none", subset or "all")
    return ABLATION_IDS.get(key)


def run_name(model, dataset_version, preproc="none", aug="none", subset="all"):
    """File/zip stem of a run: the model name for A0, else model_<ablation id> (yolo26n_A1, yolo26n_noext), else
    model_<version>-<preproc>[-aug<aug>][-<subset>] for a combination outside the grid."""
    abl = ablation_id(dataset_version, preproc, aug, subset)
    if abl == "A0":
        return model
    if abl:
        return f"{model}_{abl}"
    parts = [str(dataset_version), preproc or "none"]
    if (aug or "none") != "none":
        parts.append(f"aug{aug}")
    if (subset or "all") != "all":
        parts.append(subset)
    tag = "".join(ch if ch.isalnum() else "-" for ch in "-".join(parts))
    return f"{model}_{tag}"


def versions(extra=("ultralytics", "rfdetr", "pycocotools", "onnx", "onnxruntime", "numpy", "supervision")):
    v = {"python": platform.python_version()}
    try:
        import torch
        v.update(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    except ImportError:
        pass
    from importlib import metadata
    for mod in extra:
        try:
            v[mod] = metadata.version(mod)
        except metadata.PackageNotFoundError:
            try:
                v[mod] = getattr(importlib.import_module(mod), "__version__", "?")
            except Exception:  # noqa: BLE001
                pass
    return v


def accelerator():
    try:
        import torch
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            return f"{n}x {torch.cuda.get_device_name(0)}"
    except ImportError:
        pass
    return f"cpu ({platform.processor() or platform.machine()})"


def make_result(model, family, seed, **kw):
    """Build the result dict. Known keys get defaults so every json has the same shape."""
    r = {"schema": SCHEMA_VERSION, "model": model, "family": family, "seed": seed,
         "dataset_version": None, "preproc": "none", "aug": "none", "subset": "all", "ablation_id": None,
         "run_name": model, "cut": None,
         "epochs": None, "epochs_trained": None, "imgsz": 640,
         "accelerator": accelerator(), "train_time_min": None,
         "val": {"map": None, "map50": None, "recall": None},
         "test": {"map": None, "map50": None, "recall": None, "per_class": {}},
         "test_unseen": {"map": None, "map50": None, "recall": None},  # only when the dataset has test_unseen
         "params_m": None, "gflops": None, "size_mb": None,
         "latency_p50_ms": None, "latency_p95_ms": None, "fps_gpu": None, "peak_vram_mb": None,
         "onnx_path": None, "onnx": {"opset": None, "input": "1x3x640x640", "nms": None},
         "kaggle_account_tag": None, "smoke": False, "errors": [],
         "versions": versions(), "created": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv[:1]}
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(r.get(k), dict):
            r[k] = {**r[k], **v}
        else:
            r[k] = v
    r["preproc"], r["aug"], r["subset"] = r.get("preproc") or "none", r.get("aug") or "none", r.get("subset") or "all"
    r["ablation_id"] = ablation_id(r["dataset_version"], r["preproc"], r["aug"], r["subset"])
    r["run_name"] = run_name(model, r["dataset_version"], r["preproc"], r["aug"], r["subset"])
    return r


def metrics_block(m, per_class=False):
    """Pick the schema fields out of coco_eval.evaluate() output."""
    if not m:
        return {}
    out = {k: m.get(k) for k in ("map", "map50", "map75", "recall")}
    if per_class:
        out["per_class"] = m.get("per_class", {})
    return out


def write_result(result, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result.get('run_name') or result['model']}_seed{result['seed']}.json"
    path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"[results] wrote {path}")
    return path


def zip_dir(src_dir, zip_path, exclude_suffixes=(".cache",), max_file_mb=200):
    """Zip src_dir (json + onnx + best weights + plots). Files above max_file_mb are skipped."""
    src_dir, zip_path = Path(src_dir), Path(zip_path)
    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(src_dir.rglob("*")):
            if not p.is_file() or p.suffix in exclude_suffixes or p.stat().st_size > max_file_mb * 2**20:
                continue
            z.write(p, Path(src_dir.name) / p.relative_to(src_dir))
            n += 1
    print(f"[results] {zip_path} ({n} files, {zip_path.stat().st_size / 2**20:.1f} MB)")
    return zip_path


def zip_dirs(src_dirs, zip_path, exclude_suffixes=(".cache",), max_file_mb=200):
    """One zip holding several run folders (PLAN presets: both jobs of a notebook in one download)."""
    zip_path, n, seen = Path(zip_path), 0, set()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for src_dir in map(Path, src_dirs):
            if src_dir.resolve() in seen or not src_dir.is_dir():
                continue
            seen.add(src_dir.resolve())
            for p in sorted(src_dir.rglob("*")):
                if not p.is_file() or p.suffix in exclude_suffixes or p.stat().st_size > max_file_mb * 2**20:
                    continue
                z.write(p, Path(src_dir.name) / p.relative_to(src_dir))
                n += 1
    print(f"[results] {zip_path} ({n} files, {zip_path.stat().st_size / 2**20:.1f} MB)")
    return zip_path
