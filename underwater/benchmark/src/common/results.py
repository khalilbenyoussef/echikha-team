"""results/<run>_seed<k>.json writer (the schema aggregate.py reads) + result zip.

<run> = the model name for the benchmark config (dataset A, no pre-processing = ablation A0), else
<model>_<ablation id> (e.g. yolo26n_A1), so ablation runs of one model never overwrite each other."""
from __future__ import annotations

import importlib
import json
import platform
import sys
import time
import zipfile
from pathlib import Path

SCHEMA_VERSION = 1
# Pre-processing ablation: (dataset version, preproc) -> id. A = balanced, B = balanced + underwater augmentation;
# "uw" = common/underwater.py correction applied to every image before training and prediction.
ABLATION_IDS = {("A", "none"): "A0", ("A", "uw"): "A1", ("B", "none"): "A2", ("B", "uw"): "A3"}


def ablation_id(dataset_version, preproc="none"):
    """'A'+'none' -> 'A0' ... 'B'+'uw' -> 'A3'; None for any other combination."""
    return ABLATION_IDS.get((str(dataset_version or "").strip().upper(), preproc or "none"))


def run_name(model, dataset_version, preproc="none"):
    """File/zip stem of a run: the model name for the benchmark config (A0), else model_<ablation id>
    (yolo26n_A1), else model_<version>-<preproc> for a combination outside the ablation grid."""
    abl = ablation_id(dataset_version, preproc)
    if abl == "A0":
        return model
    if abl:
        return f"{model}_{abl}"
    tag = "".join(ch if ch.isalnum() else "-" for ch in f"{dataset_version}-{preproc or 'none'}")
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
         "dataset_version": None, "preproc": "none", "ablation_id": None, "run_name": model,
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
    r["preproc"] = r.get("preproc") or "none"
    r["ablation_id"] = ablation_id(r["dataset_version"], r["preproc"])
    r["run_name"] = run_name(model, r["dataset_version"], r["preproc"])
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
