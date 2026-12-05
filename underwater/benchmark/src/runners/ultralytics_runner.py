"""Ultralytics runner: YOLO11n / YOLO26n / YOLOv12n with ONE set of hyper-parameters (params.yaml).

train -> predict val + test (conf 0.001, max_det 300) -> common.coco_eval -> common.profile
      -> ONNX (opset 12, 1x3x640x640, classic head + external NMS: nms=None) -> results json
With PREPROC="uw" (ablation A1/A3), data["info"] / data["yolo_yaml"] already point at the corrected copies
(common.dataset.apply_preproc), so training, prediction and the native val all see corrected images.
"""
from __future__ import annotations

import gc
import json
import shutil
import time
import traceback
from pathlib import Path

from common import coco_eval, results as res
from common import profile as prof
from common.dataset import EVAL_SPLITS, list_images

# Shared by every YOLO run of the benchmark (also written to params.yaml next to the results)
PARAMS = {
    "imgsz": 640, "epochs": 100, "patience": 20, "batch": 32, "cos_lr": True, "optimizer": "auto",
    "close_mosaic": 10, "amp": True, "deterministic": True, "plots": True,
    # default Ultralytics augmentation (mosaic, HSV, flip lr 0.5, scale 0.5, translate 0.1) is kept on purpose
}
PRED = {"conf": 0.001, "iou": 0.7, "max_det": 300}
FAMILY = {"yolo11n": "YOLO11", "yolo26n": "YOLO26", "yolo12n": "YOLOv12"}


def _free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def train(cfg, seed, data_yaml, project):
    """Returns dict(best, last, run_dir, train_time_min, epochs_trained, batch). Retries with half the batch
    on CUDA OOM (Ultralytics also lowers the batch itself during the first epoch)."""
    from ultralytics import YOLO
    import torch
    batch = cfg["batch"]
    budget_s = cfg.get("time_budget_h", 0) * 3600
    while True:
        model = YOLO(f"{cfg['model']}.pt")
        t0 = time.time()

        def stop_on_budget(trainer, t0=t0):
            if trainer.epoch == 0:
                per = (time.time() - t0) / 60
                print(f"[train] epoch 1 took {per:.1f} min -> {trainer.epochs} epochs ~ {per * trainer.epochs / 60:.1f} h "
                      f"(budget {cfg.get('time_budget_h', 0):.1f} h; early stopping may end sooner)")
            if budget_s and time.time() - t0 > budget_s and not trainer.stop:
                print(f"[train] time budget {cfg['time_budget_h']} h reached after epoch {trainer.epoch + 1}: stopping")
                trainer.stop = True

        model.add_callback("on_fit_epoch_end", stop_on_budget)
        args = dict(PARAMS, data=str(data_yaml), epochs=cfg["epochs"], patience=cfg["patience"], batch=batch,
                    seed=seed, workers=cfg["workers"], device=cfg["device"], project=str(project),
                    name=f"{cfg.get('run_name') or cfg['model']}_seed{seed}", exist_ok=True, verbose=False)
        if cfg.get("fraction"):
            args["fraction"] = cfg["fraction"]
        try:
            model.train(**args)
            break
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:  # noqa: PERF203
            if "out of memory" not in str(e).lower() or batch <= 2:
                raise
            batch //= 2
            print(f"[train] CUDA OOM -> retrying with batch={batch}")
            del model
            _free_gpu()
    run_dir = Path(model.trainer.save_dir)
    epochs_trained = None
    csv = run_dir / "results.csv"
    if csv.is_file():
        epochs_trained = max(0, len(csv.read_text().strip().splitlines()) - 1)
    return {"best": run_dir / "weights" / "best.pt", "last": run_dir / "weights" / "last.pt", "run_dir": run_dir,
            "train_time_min": round((time.time() - t0) / 60, 2), "epochs_trained": epochs_trained, "batch": batch}


def predict_coco(weights, image_dir, device=None, imgsz=640, chunk=64, half=True, batch=16):
    """Run the model on every image of a folder -> COCO-style prediction dicts (file_name + category_name)."""
    from ultralytics import YOLO
    model = YOLO(str(weights))
    names = model.names
    images = [str(p) for p in list_images(image_dir)]
    out = []
    for i in range(0, len(images), chunk):
        for r in model.predict(images[i:i + chunk], imgsz=imgsz, device=device, half=half, verbose=False,
                               stream=True, batch=batch, **PRED):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            fn = Path(r.path).name
            for (x0, y0, x1, y1), s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                out.append({"file_name": fn, "category_name": names[int(c)],
                            "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                            "score": round(float(s), 5)})
    return out


def export_onnx(weights, out_path, imgsz=640, opset=12):
    """Classic head (nms=None -> NMS after inference): YOLO26's NMS-free head needs TensorRT >= 8.5 and the
    Jetson Nano (JetPack 4.6) has 8.2."""
    from ultralytics import YOLO
    y = YOLO(str(weights))
    f = y.export(format="onnx", opset=opset, imgsz=imgsz, batch=1, dynamic=False, simplify=True, nms=None, half=False,
                 device="cpu")
    shutil.move(f, out_path)  # Ultralytics writes <weights>.onnx next to the weights: keep one copy only
    info = {"opset": opset, "input": f"1x3x{imgsz}x{imgsz}", "nms": "external (classic head, NMS after inference)",
            "end2end": False}
    try:
        import onnx
        m = onnx.load(str(out_path))
        onnx.checker.check_model(m)
        info["outputs"] = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in m.graph.output}
        info["opset_in_file"] = max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
    except Exception as e:  # noqa: BLE001
        info["check_error"] = f"{type(e).__name__}: {e}"
    return info


def run_seed(cfg, seed, data, out_dir, preds_dir):
    """Full pipeline for one seed; every stage is guarded so a late failure keeps the earlier numbers."""
    model_name = cfg["model"]
    out_dir, preds_dir = Path(out_dir), Path(preds_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)
    r = res.make_result(model_name, FAMILY.get(model_name, "YOLO"), seed, epochs=cfg["epochs"], imgsz=PARAMS["imgsz"],
                        dataset_version=cfg["dataset_version"], preproc=cfg.get("preproc", "none"),
                        preproc_report=data.get("preproc"), kaggle_account_tag=cfg["account_tag"], smoke=cfg["smoke"],
                        hyperparameters={**PARAMS, "epochs": cfg["epochs"], "patience": cfg["patience"],
                                         "batch": cfg["batch"]}, prediction=PRED, evaluator="common/coco_eval.py (pycocotools)",
                        dataset_report={k: v for k, v in data["report"].items() if k != "splits"})
    run = r["run_name"]  # yolo26n (A0) or yolo26n_A1 ...: weights, ONNX and predictions are named after it
    cfg = dict(cfg, run_name=run)
    names = list(data["info"].names)
    half = cfg["device"] != "cpu"
    dev1 = str(cfg["device"]).split(",")[0]  # predict / val / profile on one GPU even when training used "0,1"

    def stage(name, fn):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()
            r["errors"].append({"stage": name, "error": f"{type(e).__name__}: {e}"})
            res.write_result(r, out_dir)
            return None

    t = stage("train", lambda: train(cfg, seed, data["yolo_yaml"], cfg["runs_dir"]))
    if not t or not Path(t["best"]).is_file():
        return res.write_result(r, out_dir)
    r.update(train_time_min=t["train_time_min"], epochs_trained=t["epochs_trained"], batch_used=t["batch"])
    best = out_dir / f"{run}_seed{seed}_best.pt"
    shutil.copy2(t["best"], best)
    for f in ("results.csv", "results.png", "args.yaml", "confusion_matrix_normalized.png", "BoxPR_curve.png",
              "BoxF1_curve.png", "labels.jpg", "val_batch0_pred.jpg"):
        if (t["run_dir"] / f).is_file():
            (out_dir / "plots").mkdir(exist_ok=True)
            shutil.copy2(t["run_dir"] / f, out_dir / "plots" / f"seed{seed}_{f}")
    res.write_result(r, out_dir)

    for split, key in EVAL_SPLITS:
        if split not in data["info"].splits:
            continue

        def ev(split=split):
            preds = predict_coco(best, data["info"].splits[split]["images"], device=dev1, half=half)
            coco_eval.save_predictions(preds, preds_dir / f"{run}_seed{seed}_{split}.json")
            gt = Path(data["coco_root"]) / split / "_annotations.coco.json"
            return coco_eval.evaluate(gt, preds, class_names=names)

        m = stage(f"eval_{split}", ev)
        if m:
            r[key] = res.metrics_block(m, per_class=(key != "val"))
            r[key]["n_images"] = m["n_images"]
        res.write_result(r, out_dir)

    def native():  # Ultralytics' own val on test, only as a cross-check of the common evaluator
        from ultralytics import YOLO
        split = "test" if "test" in data["info"].splits else "val"
        mv = YOLO(str(best)).val(data=str(data["yolo_yaml"]), split=split, imgsz=PARAMS["imgsz"], batch=16,
                                 device=dev1, half=half, workers=cfg["workers"], plots=False, verbose=False,
                                 project=str(cfg["runs_dir"]), name=f"{run}_seed{seed}_val", exist_ok=True)
        return {"split": split, "map": round(float(mv.box.map), 5), "map50": round(float(mv.box.map50), 5)}

    r["ultralytics_val_crosscheck"] = stage("native_val", native)
    p = stage("profile", lambda: prof.profile_ultralytics(best, imgsz=PARAMS["imgsz"], warmup=cfg["lat_warmup"],
                                                          runs=cfg["lat_runs"]))
    if p:
        r.update(p)
    onnx_path = out_dir / f"{run}_seed{seed}.onnx"
    o = stage("onnx", lambda: export_onnx(best, onnx_path, imgsz=PARAMS["imgsz"]))
    if o:
        r["onnx"], r["onnx_path"] = o, onnx_path.name
        r["onnx_size_mb"] = prof.size_mb(onnx_path)
    return res.write_result(r, out_dir)


def write_params(path, cfg):
    import yaml
    d = {"ultralytics": {**PARAMS, "epochs": cfg["epochs"], "patience": cfg["patience"], "batch": cfg["batch"]},
         "prediction": PRED, "export": {"format": "onnx", "opset": 12, "imgsz": 640, "batch": 1, "nms": None},
         "preproc": cfg.get("preproc", "none")}
    Path(path).write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return d
