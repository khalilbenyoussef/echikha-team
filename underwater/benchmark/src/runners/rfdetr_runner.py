"""RF-DETR Nano runner (rfdetr 1.13, PyTorch Lightning stack).

Resolution: RF-DETR checks `resolution % (patch_size * num_windows) == 0` (rfdetr/detr.py) and its training
resize makes square sizes divisible by 64 (`square_resize_div_64=True`). Nano has patch_size 16 and num_windows 2
(rfdetr/config.py, RFDETRNanoConfig, native 384), so the block is 32 and 640 = 20 x 32 = 10 x 64 is allowed
exactly: the benchmark trains and evaluates RF-DETR Nano at 640, like the YOLO models.
train (COCO export, effective batch 16, early stopping, best EMA/regular checkpoint) -> predict val + test
(threshold 0.001, 300 queries) -> common.coco_eval -> common.profile -> ONNX with rfdetr's exporter.
"""
from __future__ import annotations

import copy
import gc
import shutil
import time
import traceback
from datetime import timedelta
from pathlib import Path

from common import coco_eval, results as res
from common import profile as prof
from common.dataset import list_images

RESOLUTION = 640
PARAMS = {
    "resolution": RESOLUTION, "epochs": 100, "batch_size": 8, "grad_accum_steps": 2,  # effective batch 16
    "lr": 1e-4, "lr_encoder": 1.5e-4, "weight_decay": 1e-4, "use_ema": True,
    "early_stopping": True, "early_stopping_patience": 10, "checkpoint_interval": 10,
    # rfdetr default augmentation and multi-scale training are kept (its recommended recipe)
}
PRED_THRESHOLD = 0.001  # low threshold for mAP; DETR returns at most num_select = 300 boxes per image
EFFECTIVE_BATCH = 16


def _free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _install_time_budget(budget_s):
    """rfdetr builds its Lightning Trainer inside train(); wrap build_trainer to add max_time so a run stops
    cleanly (callbacks still write the best checkpoint) before Kaggle's 12 h limit."""
    import rfdetr.training as rt
    if getattr(rt.build_trainer, "_bench_wrapped", False):
        rt.build_trainer = rt.build_trainer._bench_orig
    if not budget_s:
        return
    orig = rt.build_trainer

    def build_trainer(*a, **k):
        k.setdefault("max_time", timedelta(seconds=int(budget_s)))
        return orig(*a, **k)

    build_trainer._bench_wrapped, build_trainer._bench_orig = True, orig
    rt.build_trainer = build_trainer


def find_best(run_dir):
    for n in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth", "last_ema.pth"):
        if (Path(run_dir) / n).is_file():
            return Path(run_dir) / n
    pths = sorted(Path(run_dir).rglob("*.pth"), key=lambda p: p.stat().st_mtime)
    return pths[-1] if pths else None


def train(cfg, seed, coco_root, run_dir):
    import torch
    from rfdetr import RFDETRNano
    bs = cfg.get("batch_size", PARAMS["batch_size"])
    _install_time_budget(cfg.get("time_budget_h", 0) * 3600)
    while True:
        ga = max(1, EFFECTIVE_BATCH // bs)
        model = RFDETRNano(resolution=RESOLUTION)
        t0 = time.time()
        kw = dict(dataset_dir=str(coco_root), output_dir=str(run_dir), epochs=cfg["epochs"], batch_size=bs,
                  grad_accum_steps=ga, lr=PARAMS["lr"], lr_encoder=PARAMS["lr_encoder"],
                  weight_decay=PARAMS["weight_decay"], use_ema=PARAMS["use_ema"],
                  early_stopping=PARAMS["early_stopping"], early_stopping_patience=cfg["patience"],
                  checkpoint_interval=PARAMS["checkpoint_interval"], seed=seed, num_workers=cfg["workers"],
                  device="cpu" if cfg["device"] == "cpu" else "cuda", tensorboard=False, run_test=False,
                  progress_bar=cfg.get("progress_bar"))
        try:
            model.train(**kw)
            break
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:  # noqa: PERF203
            if "out of memory" not in str(e).lower() or bs <= 1:
                raise
            bs //= 2
            print(f"[train] CUDA OOM -> batch_size={bs}, grad_accum_steps={max(1, EFFECTIVE_BATCH // bs)}")
            del model
            _free_gpu()
    return {"model": model, "best": find_best(run_dir), "run_dir": Path(run_dir),
            "train_time_min": round((time.time() - t0) / 60, 2), "batch_size": bs, "grad_accum_steps": ga}


def load_best(best):
    from rfdetr import RFDETR
    return RFDETR.from_checkpoint(str(best), trust_checkpoint=True)


def epochs_trained(run_dir):
    """Number of epochs in rfdetr's metrics.csv (one row per epoch and phase; column 'epoch' is 0-based)."""
    import csv
    f = Path(run_dir) / "metrics.csv"
    try:
        with open(f, newline="", encoding="utf-8") as fh:
            epochs = {int(float(row["epoch"])) for row in csv.DictReader(fh) if row.get("epoch")}
        return max(epochs) + 1 if epochs else None
    except Exception:  # noqa: BLE001
        return None


def predict_coco(model, image_dir, chunk=8):
    from PIL import Image
    images = list_images(image_dir)
    names = list(model.class_names)
    out = []
    for i in range(0, len(images), chunk):
        batch = images[i:i + chunk]
        pil = [Image.open(p).convert("RGB") for p in batch]
        dets = model.predict(pil, threshold=PRED_THRESHOLD)
        if not isinstance(dets, list):
            dets = [dets]
        for p, d in zip(batch, dets):
            cn = d.data.get("class_name") if d.data else None
            for j, ((x0, y0, x1, y1), s) in enumerate(zip(d.xyxy.tolist(), d.confidence.tolist())):
                name = str(cn[j]) if cn is not None else names[int(d.class_id[j])]
                out.append({"file_name": p.name, "category_name": name,
                            "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                            "score": round(float(s), 5)})
    return out


def export_onnx(model, out_path, tmp_dir):
    """rfdetr's own exporter. Opset 12 is tried first for parity with the YOLO exports; it fails on RF-DETR
    (scaled_dot_product_attention needs opset 14, deformable attention's GridSample needs 16), so the export falls
    back to opset 17, rfdetr's default. The reason is recorded in the json ("fallback_from")."""
    errors = {}
    for opset in (12, 17):
        try:
            d = Path(tmp_dir) / f"opset{opset}"
            f = model.export(output_dir=str(d), opset_version=opset, shape=(RESOLUTION, RESOLUTION), batch_size=1,
                             format="onnx", verbose=False)
            f = Path(f) if f and Path(f).suffix == ".onnx" else next(Path(d).rglob("*.onnx"))
            shutil.copy2(f, out_path)
            info = {"opset": opset, "input": f"1x3x{RESOLUTION}x{RESOLUTION}",
                    "nms": "none (DETR set prediction: top-300 queries, no NMS)", "end2end": True,
                    "note": "needs opset >= 16 (attention + GridSample); TensorRT 8.2 (Jetson Nano, JetPack 4.6) has "
                            "no native GridSample, so this model is benchmarked on the Kaggle GPU only"}
            if errors:
                info["fallback_from"] = errors
            try:
                import onnx
                m = onnx.load(str(out_path))
                onnx.checker.check_model(m)
                info["outputs"] = {o.name: [x.dim_value for x in o.type.tensor_type.shape.dim] for o in m.graph.output}
                info["opset_in_file"] = max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
            except Exception as e:  # noqa: BLE001
                info["check_error"] = f"{type(e).__name__}: {e}"
            return info
        except Exception as e:  # noqa: BLE001
            errors[str(opset)] = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"[onnx] opset {opset} failed: {errors[str(opset)]}")
    raise RuntimeError(f"ONNX export failed: {errors}")


def profile_model(model, best, cfg):
    import torch
    net = copy.deepcopy(model.model.model).float().eval()
    if hasattr(net, "export"):
        net.export()  # forward == forward_export(tensor): the graph that ONNX / TensorRT would run
    out = prof.profile_torch(net, weights=best, imgsz=RESOLUTION, warmup=cfg["lat_warmup"], runs=cfg["lat_runs"])
    del net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def run_seed(cfg, seed, data, out_dir, preds_dir):
    name = "rfdetr_nano"
    out_dir, preds_dir = Path(out_dir), Path(preds_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)
    hp = {**PARAMS, "epochs": cfg["epochs"], "early_stopping_patience": cfg["patience"],
          "batch_size": cfg.get("batch_size", PARAMS["batch_size"])}
    r = res.make_result(name, "RF-DETR", seed, epochs=cfg["epochs"], imgsz=RESOLUTION,
                        dataset_version=cfg["dataset_version"], kaggle_account_tag=cfg["account_tag"], smoke=cfg["smoke"],
                        hyperparameters=hp, prediction={"threshold": PRED_THRESHOLD, "max_det": 300},
                        evaluator="common/coco_eval.py (pycocotools)",
                        resolution_note="Nano: patch 16 x 2 windows = 32 -> 640 allowed (multiple of 32 and 64)",
                        dataset_report={k: v for k, v in data["report"].items() if k != "splits"})
    names = list(data["info"].names)

    def stage(sname, fn):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            print(f"[{sname}] FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()
            r["errors"].append({"stage": sname, "error": f"{type(e).__name__}: {e}"})
            res.write_result(r, out_dir)
            return None

    run_dir = Path(cfg["runs_dir"]) / f"{name}_seed{seed}"
    t = stage("train", lambda: train(cfg, seed, data["coco_root"], run_dir))
    if not t or not t["best"]:
        return res.write_result(r, out_dir)
    r.update(train_time_min=t["train_time_min"], batch_used=t["batch_size"], grad_accum_used=t["grad_accum_steps"],
             epochs_trained=epochs_trained(run_dir), best_checkpoint=t["best"].name)
    best = out_dir / f"{name}_seed{seed}_best.pth"
    shutil.copy2(t["best"], best)
    for f in list(run_dir.glob("*.png")) + list(run_dir.glob("*.csv")) + list(run_dir.glob("log*.txt")):
        (out_dir / "plots").mkdir(exist_ok=True)
        shutil.copy2(f, out_dir / "plots" / f"seed{seed}_{f.name}")
    del t["model"]
    _free_gpu()
    model = stage("load_best", lambda: load_best(best))
    if model is None:
        return res.write_result(r, out_dir)
    res.write_result(r, out_dir)

    for split, key in (("valid", "val"), ("test", "test")):
        if split not in data["info"].splits:
            continue

        def ev(split=split):
            preds = predict_coco(model, Path(data["coco_root"]) / split)  # images sit next to the COCO json
            coco_eval.save_predictions(preds, preds_dir / f"{name}_seed{seed}_{split}.json")
            gt = Path(data["coco_root"]) / split / "_annotations.coco.json"
            return coco_eval.evaluate(gt, preds, class_names=names)

        m = stage(f"eval_{split}", ev)
        if m:
            r[key] = res.metrics_block(m, per_class=(key == "test"))
            r[key]["n_images"] = m["n_images"]
        res.write_result(r, out_dir)

    p = stage("profile", lambda: profile_model(model, best, cfg))
    if p:
        r.update(p)
    onnx_path = out_dir / f"{name}_seed{seed}.onnx"
    o = stage("onnx", lambda: export_onnx(model, onnx_path, Path(cfg["runs_dir"]) / f"{name}_seed{seed}_export"))
    if o:
        r["onnx"], r["onnx_path"] = o, onnx_path.name
        r["onnx_size_mb"] = prof.size_mb(onnx_path)
    return res.write_result(r, out_dir)


def write_params(path, cfg):
    import yaml
    d = {"rfdetr_nano": {**PARAMS, "epochs": cfg["epochs"], "early_stopping_patience": cfg["patience"],
                         "effective_batch": EFFECTIVE_BATCH},
         "prediction": {"threshold": PRED_THRESHOLD, "max_det": 300},
         "export": {"format": "onnx", "opset": "12 tried, 17 used (SDPA needs >= 14, GridSample >= 16)", "shape": [640, 640], "batch": 1}}
    Path(path).write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return d
