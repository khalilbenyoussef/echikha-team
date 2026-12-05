#!/usr/bin/env python3
"""FP32 vs FP16 TensorRT engine accuracy on the validation set (Jetson Nano, Python 3.8 compatible).

    python3 quant_eval_jetson.py --fp32 models/yolo11n_seed0_best_fp32.engine --fp16 models/yolo11n_seed0_best.engine \
        --data data/data.yaml --max-images 200 --out out

Uses Ultralytics' validator with the engines (batch 1, conf 0.001, iou 0.7). Both engines are scored the same way,
so the difference is the cost of FP16 (the Nano's Maxwell GPU has no INT8 speed-up, so INT8 is not tested).
--max-images keeps it inside the jury slot (a list of the first N val images, labels found by Ultralytics).
Writes <out>/quant_eval_<model>.json.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import yaml


def subset_yaml(data_yaml, max_images, work):
    d = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(d.get("path") or Path(data_yaml).parent)
    if not root.is_absolute():
        root = (Path(data_yaml).parent / root).resolve()
    val = d.get("val") or d.get("valid")
    val_dir = Path(val) if Path(val).is_absolute() else (root / val)
    if not val_dir.is_dir():  # Roboflow's '../valid/images'
        val_dir = (Path(data_yaml).parent / str(val).lstrip("./")).resolve()
    imgs = sorted(p for p in val_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    if max_images:
        imgs = imgs[:max_images]
    work.mkdir(parents=True, exist_ok=True)
    lst = work / "val_subset.txt"
    lst.write_text("\n".join(str(p.resolve()) for p in imgs) + "\n")
    out = work / "val_subset.yaml"
    out.write_text(yaml.safe_dump({"path": str(work.resolve()), "train": str(lst.resolve()), "val": str(lst.resolve()),
                                   "names": d["names"]}, sort_keys=False))
    return out, len(imgs)


def evaluate(engine, data, imgsz):
    from ultralytics import YOLO
    t0 = time.time()
    m = YOLO(str(engine), task="detect").val(data=str(data), imgsz=imgsz, batch=1, device=0, conf=0.001, iou=0.7,
                                             plots=False, verbose=False, workers=0)
    return {"engine": Path(engine).name, "map": round(float(m.box.map), 5), "map50": round(float(m.box.map50), 5),
            "inference_ms_per_img": round(float(m.speed.get("inference", 0)), 3),
            "val_time_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fp32", required=True)
    ap.add_argument("--fp16", required=True)
    ap.add_argument("--data", required=True, help="data.yaml with the val split and class names")
    ap.add_argument("--max-images", type=int, default=200, help="0 = whole val set")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out = Path(a.out)
    data, n = subset_yaml(a.data, a.max_images, out / "quant_work")
    res = {"model": re.sub(r"(_fp32|_fp16)$", "", Path(a.fp16).stem), "n_images": n, "imgsz": a.imgsz,
           "protocol": "Ultralytics val, batch 1, conf 0.001, iou 0.7, same images for both engines"}
    for key in ("fp32", "fp16"):
        print(f"=== {key}: {getattr(a, key)}")
        res[key] = evaluate(getattr(a, key), data, a.imgsz)
        print(f"    mAP50-95 {res[key]['map']:.4f}  mAP50 {res[key]['map50']:.4f}  "
              f"{res[key]['inference_ms_per_img']:.1f} ms/img")
    res["delta_map"] = round(res["fp16"]["map"] - res["fp32"]["map"], 5)
    res["delta_map50"] = round(res["fp16"]["map50"] - res["fp32"]["map50"], 5)
    if res["fp16"]["inference_ms_per_img"]:
        res["speedup_fp16"] = round(res["fp32"]["inference_ms_per_img"] / res["fp16"]["inference_ms_per_img"], 2)
    res["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    p = out / f"quant_eval_{res['model']}.json"
    p.write_text(json.dumps(res, indent=2))
    print(f"FP16 - FP32: mAP50-95 {res['delta_map']:+.4f}, mAP50 {res['delta_map50']:+.4f}, "
          f"speed-up x{res.get('speedup_fp16')} -> {p}")


if __name__ == "__main__":
    main()
