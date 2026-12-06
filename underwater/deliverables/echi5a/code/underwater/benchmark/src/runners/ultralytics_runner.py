"""Ultralytics runner: YOLO11n / YOLO26n / YOLOv12n with ONE set of hyper-parameters (params.yaml).

train -> predict val + test (conf 0.001, max_det 300) -> common.coco_eval -> common.profile
      -> ONNX (opset 12, 1x3x640x640, classic head + external NMS: nms=None) -> results json
      -> <run>_seed<k>_coco_test.json (official submission format, re-scored against coco_test.json)
With PREPROC="uw" (UW-Enh, ablation A1/A3), data["info"] / data["yolo_yaml"] already point at the corrected copies
(common.dataset.apply_preproc), so training, prediction and the native val all see corrected images.
AUG="uw" (UW-Aug, A2/A3) adds common/uw_aug.py to the TRAINING pipeline only; SUBSET="noext"/"nocp" trains on an
image list (common.dataset.apply_subset). PLAN presets (one job per Kaggle account) and the 2-jobs runner (JOB="both",
one subprocess per GPU) are at the end of this file.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from common import coco_eval, results as res, submission
from common import profile as prof
from common import dataset as ds
from common.dataset import COCO_JSON, EVAL_SPLITS, list_images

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


def _uw_aug_trainer(p):
    """DetectionTrainer whose TRAINING dataset gets UW-Aug (common/uw_aug.install: inserted before RandomHSV,
    rebuilt by close_mosaic). Validation datasets are untouched."""
    from ultralytics.models.yolo.detect import DetectionTrainer
    from common import uw_aug

    class UWAugTrainer(DetectionTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            dataset = super().build_dataset(img_path, mode, batch)
            if mode == "train":
                names = uw_aug.install(dataset, self.args, p=p, out_dir=Path(self.save_dir) / "uw_aug")
                print(f"[uw-aug] in the training pipeline: {' -> '.join(names)}")
            return dataset

    return UWAugTrainer


def train(cfg, seed, data_yaml, project):
    """Returns dict(best, last, run_dir, train_time_min, epochs_trained, batch, cut). Retries with half the batch
    on CUDA OOM (Ultralytics also lowers the batch itself during the first epoch). cut = the time budget (a safety
    stop) ended the training before EPOCHS."""
    from ultralytics import YOLO
    import torch
    batch = cfg["batch"]
    budget_s = cfg.get("time_budget_h", 0) * 3600
    name = f"{cfg.get('run_name') or cfg['model']}_seed{seed}"
    extra, trainer_cls = {}, None
    if cfg.get("aug", "none") == "uw":
        from common import uw_aug
        if "," in str(cfg["device"]):
            raise ValueError('AUG="uw" needs one GPU per run (DDP re-imports the trainer class by name)')
        extra["hsv_h"] = uw_aug.PARAMS["hsv_h"]  # wider hue jitter with UW-Aug, as in teammate's notebook 04
        trainer_cls = _uw_aug_trainer(cfg.get("uw_p", uw_aug.PARAMS["p_degrade"]))
    elif cfg.get("aug", "none") != "none":
        raise ValueError(f'AUG must be "none" or "uw", got {cfg.get("aug")!r}')
    state = {"cut": False}
    while True:
        model = YOLO(f"{cfg['model']}.pt")
        t0 = time.time()
        shutil.rmtree(Path(project) / name / "uw_aug", ignore_errors=True)  # UW-Aug counters of this attempt only

        def stop_on_budget(trainer, t0=t0):
            if trainer.epoch == 0:
                per = (time.time() - t0) / 60
                fit = int(budget_s / 60 / per) if budget_s and per > 0 else None
                print(f"[train] epoch 1 took {per:.1f} min -> {trainer.epochs} epochs ~ {per * trainer.epochs / 60:.1f} h "
                      f"(budget {cfg.get('time_budget_h', 0):.1f} h"
                      + (f": all {trainer.epochs} epochs fit" if fit and fit >= trainer.epochs else
                         f": the budget will cut it near epoch {fit}" if fit else "")
                      + "; early stopping may end sooner)")
            if budget_s and time.time() - t0 > budget_s and not trainer.stop:
                print(f"[train] time budget {cfg['time_budget_h']} h reached after epoch {trainer.epoch + 1}: stopping")
                trainer.stop = True
                state["cut"] = trainer.epoch + 1 < trainer.epochs

        model.add_callback("on_fit_epoch_end", stop_on_budget)
        args = dict(PARAMS, data=str(data_yaml), epochs=cfg["epochs"], patience=cfg["patience"], batch=batch,
                    seed=seed, workers=cfg["workers"], device=cfg["device"], project=str(project),
                    name=name, exist_ok=True, verbose=False, **extra)
        if cfg.get("fraction"):
            args["fraction"] = cfg["fraction"]
        try:
            model.train(trainer=trainer_cls, **args)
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
            "train_time_min": round((time.time() - t0) / 60, 2), "epochs_trained": epochs_trained, "batch": batch,
            "cut": state["cut"]}


def _epochs_done(run_dir):
    csv = Path(run_dir) / "results.csv"
    return max(0, len(csv.read_text().strip().splitlines()) - 1) if csv.is_file() else 0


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
    aug, subset = cfg.get("aug", "none"), cfg.get("subset", "all")
    hyper = {**PARAMS, "epochs": cfg["epochs"], "patience": cfg["patience"], "batch": cfg["batch"]}
    extra = {}
    if aug == "uw":
        from common import uw_aug
        hyper["hsv_h"] = uw_aug.PARAMS["hsv_h"]
        extra["uw_aug"] = {"description": uw_aug.DESCRIPTION, "params": dict(uw_aug.PARAMS)}
    if subset != "all":
        extra["subset_report"] = data.get("subset")
    if cfg.get("plan"):
        extra.update(plan=cfg["plan"], job=cfg.get("job"))
    r = res.make_result(model_name, FAMILY.get(model_name, "YOLO"), seed, epochs=cfg["epochs"], imgsz=PARAMS["imgsz"],
                        dataset_version=cfg["dataset_version"], preproc=cfg.get("preproc", "none"), aug=aug, subset=subset,
                        preproc_report=data.get("preproc"), kaggle_account_tag=cfg["account_tag"], smoke=cfg["smoke"],
                        hyperparameters=hyper, prediction=PRED, evaluator="common/coco_eval.py (pycocotools)",
                        dataset_report={k: v for k, v in data["report"].items() if k != "splits"}, **extra)
    run = r["run_name"]  # yolo26n (A0), yolo26n_A1, yolo26n_noext ...: weights, ONNX and predictions are named after it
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

    if aug == "uw":  # CPU cost per training image + a check that it changes images, before any GPU time is spent
        from common import uw_aug
        b = stage("uw_aug_bench", lambda: uw_aug.bench(list_images(data["yolo_info"].splits["train"]["images"])[:20]))
        if not b:
            return res.write_result(r, out_dir)
        r["uw_aug"]["bench_cpu_one_thread"] = b
        print(f"[uw-aug] CPU cost per training image (640x640, one thread): degrade {b['degrade_ms_p50']} ms (p50), "
              f"whole UW-Aug chain {b['chain_ms_mean']} ms (mean; degrade runs on half the images)")
    t0_train = time.time()
    t = stage("train", lambda: train(cfg, seed, data["yolo_yaml"], cfg["runs_dir"]))
    if not t:  # crash after some epochs: keep the best checkpoint (after teammate's notebook 04's salvage)
        rd = Path(cfg["runs_dir"]) / f"{run}_seed{seed}"
        if (rd / "weights" / "best.pt").is_file() and _epochs_done(rd) >= 1:
            print(f"[train] crashed after {_epochs_done(rd)} epochs -> evaluating the saved best.pt (salvaged)")
            t = {"best": rd / "weights" / "best.pt", "run_dir": rd, "epochs_trained": _epochs_done(rd),
                 "train_time_min": round((time.time() - t0_train) / 60, 2), "batch": None, "cut": None}
            r["salvaged"] = True
    if not t or not Path(t["best"]).is_file():
        return res.write_result(r, out_dir)
    r.update(train_time_min=t["train_time_min"], epochs_trained=t["epochs_trained"], batch_used=t["batch"],
             cut=t["cut"])
    if aug == "uw":
        _uw_aug_report(r, t["run_dir"], data, out_dir, seed)
    best = out_dir / f"{run}_seed{seed}_best.pt"
    shutil.copy2(t["best"], best)
    for f in ("results.csv", "results.png", "args.yaml", "confusion_matrix_normalized.png", "BoxPR_curve.png",
              "BoxF1_curve.png", "labels.jpg", "val_batch0_pred.jpg"):
        if (t["run_dir"] / f).is_file():
            (out_dir / "plots").mkdir(exist_ok=True)
            shutil.copy2(t["run_dir"] / f, out_dir / "plots" / f"seed{seed}_{f}")
    res.write_result(r, out_dir)

    test_preds = {}
    for split, key in EVAL_SPLITS:
        if split not in data["info"].splits:
            continue

        def ev(split=split):
            preds = predict_coco(best, data["info"].splits[split]["images"], device=dev1, half=half)
            test_preds[split] = preds
            coco_eval.save_predictions(preds, preds_dir / f"{run}_seed{seed}_{split}.json")
            gt = Path(data["coco_root"]) / split / "_annotations.coco.json"
            return coco_eval.evaluate(gt, preds, class_names=names)

        m = stage(f"eval_{split}", ev)
        if m:
            r[key] = res.metrics_block(m, per_class=(key != "val"))
            r[key]["n_images"] = m["n_images"]
        res.write_result(r, out_dir)

    if "test" in test_preds:
        r["coco_submission"] = stage("coco_submission", lambda: coco_submission(
            test_preds["test"], data, names, out_dir / f"{run}_seed{seed}_coco_test.json", r["test"].get("map")))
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


def _uw_aug_report(r, run_dir, data, out_dir, seed):
    """UW-Aug proof: call counts (summed over dataloader processes), CPU cost, 6 samples -> plots/. An AUG="uw" run
    whose hook never ran is recorded as an error, never passed off as UW-Aug."""
    from common import uw_aug
    d = Path(run_dir) / "uw_aug"
    st = uw_aug.collect_stats(d)
    n_train = len(list_images(data["yolo_info"].splits["train"]["images"]))
    st["expected_calls_approx"] = (r.get("epochs_trained") or 0) * (r.get("subset_report") or {}).get("train_after", n_train)
    r["uw_aug"]["stats"] = st
    plots = Path(out_dir) / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    saved = []
    for i, p in enumerate(uw_aug.samples(d)[:6], 1):
        dst = plots / f"seed{seed}_uw_aug_sample_{i}.jpg"
        shutil.copy2(p, dst)
        saved.append(dst)
    m = uw_aug.montage(saved, plots / f"seed{seed}_uw_aug_samples.jpg") if saved else None
    r["uw_aug"]["samples"] = [p.name for p in saved] + ([m.name] if m else [])
    print(f"[uw-aug] {st['calls']} calls counted in {st['processes']} process(es) (expected ~{st['expected_calls_approx']}), "
          f"degradation on {st['counts'].get('degrade', 0)} ({st['degrade_rate']}), "
          f"{st['ms_per_call']} ms/call CPU; {len(saved)} samples -> {plots}")
    if not st["calls"] or st["bad"]:
        msg = "UW-Aug never ran" if not st["calls"] else f"UW-Aug got {st['bad']} images it could not process"
        print(f"[uw-aug] ERROR: {msg}")
        r["errors"].append({"stage": "uw_aug", "error": msg})
    elif len(saved) < 6:
        print(f"[uw-aug] WARNING: only {len(saved)} proof samples saved")


def coco_submission(preds, data, names, out_path, evaluator_map):
    """<run>_seed<k>_coco_test.json in the official format (boxes in coco_test.json's original pixels, ids by file
    and class NAME; logic from teammate's notebook 04) + its pycocotools score against coco_test.json."""
    ct = submission.find_coco_test(data.get("source_root"), data["info"].root)
    if not ct:
        print("[submission] no coco_test.json in the dataset root -> no official-format file for this run")
        return {"skipped": "no coco_test.json in the dataset root"}
    sizes = submission.image_sizes(Path(data["coco_root"]) / "test" / COCO_JSON)
    test_names = [p.name for p in list_images(data["info"].splits["test"]["images"])]
    rep = submission.make(preds, ct, sizes, names, out_path, image_names=test_names, evaluator_map=evaluator_map)
    s = rep["pycocotools"]
    flag = rep.get("flag") or rep["n_unknown_images"] or rep["unknown_classes"]
    print(f"[submission] {Path(out_path).name}: {rep['boxes']} boxes; pycocotools vs coco_test.json ({rep['scope']}): "
          f"mAP50-95 {s['map']:.4f}, mAP50 {s['map50']:.4f} | our evaluator: test mAP50-95 {evaluator_map} "
          f"(diff {rep.get('diff_pts')} pts) -> {'CHECK: differ by > 1 pt or unknown ids' if flag else 'OK'}")
    return rep


def write_params(path, cfg):
    import yaml
    hyper = {**PARAMS, "epochs": cfg["epochs"], "patience": cfg["patience"], "batch": cfg["batch"]}
    if cfg.get("aug", "none") == "uw":
        hyper["hsv_h"] = 0.03
    d = {"ultralytics": hyper,
         "prediction": PRED, "export": {"format": "onnx", "opset": 12, "imgsz": 640, "batch": 1, "nms": None},
         "preproc": cfg.get("preproc", "none"), "aug": cfg.get("aug", "none"), "subset": cfg.get("subset", "all")}
    Path(path).write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return d


# ======================================================================================================================
# PLAN presets: the ablation as short jobs, one job per Kaggle account (STATUS.md lists which account runs what)
PLANS = {  # plan -> (job 1, job 2) = (model, ablation id, seed); "FINAL" = CONFIG FINAL_CFG
    "abl-1": (("yolo26n", "A0", 0), ("yolo26n", "A2", 0)),
    "abl-2": (("yolo26n", "A1", 0), ("yolo26n", "A3", 0)),
    "abl-3": (("yolo26n", "noext", 0), ("yolo26n", "nocp", 0)),
    "bench": (("yolo11n", "A0", 0), ("yolo12n", "A0", 0)),
    "seeds-base": (("yolo26n", "A0", 1), ("yolo26n", "A0", 2)),
    "seeds-final": (("yolo26n", "FINAL", 1), ("yolo26n", "FINAL", 2)),
}
PRESET = {"dataset_version": "A", "epochs": 50, "patience": 50, "time_budget_h": 4.5}  # budget = safety stop only


def plan_jobs(plan, job="both", final_cfg=None):
    """[{job, model, ablation, seed, preproc, aug, subset}] for JOB = 1, 2 or "both"."""
    if plan not in PLANS:
        raise ValueError(f"PLAN must be 'custom' or one of {list(PLANS)}, got {plan!r}")
    if job not in (1, 2, "both"):
        raise ValueError(f'JOB must be 1, 2 or "both", got {job!r}')
    out = []
    for k in ([1, 2] if job == "both" else [job]):
        model, abl, seed = PLANS[plan][k - 1]
        if abl == "FINAL":
            if final_cfg not in ("A0", "A1", "A2", "A3"):
                raise ValueError(f'PLAN="seeds-final" needs FINAL_CFG in A0..A3 (aggregate.py prints it), got {final_cfg!r}')
            abl = final_cfg
        out.append(dict(job=k, model=model, ablation=abl, seed=seed, **res.ABLATIONS[abl]))
    return out


def job_data(data, preproc="none", subset="all", work_dir=None, examples_dir=None):
    """prepare() output -> the data of one run: UW-Enh copies (PREPROC="uw"), then the train subset (SUBSET)."""
    if preproc and preproc != "none":
        data = ds.apply_preproc(data, preproc, work_dir, examples_dir=examples_dir)
    if subset and subset != "all":
        data = ds.apply_subset(data, subset, work_dir)
    return data


def run_plan(plan, job, final_cfg, data, base_cfg, work, data_work, t_start, budget_h, n_gpus):
    """Run the preset job(s). JOB 1 or 2: in this process, on DEVICE. JOB "both": run_parallel (one subprocess per
    GPU; one after the other with a single GPU). Returns the run folders to zip."""
    work = Path(work)
    specs = []
    for j in plan_jobs(plan, job, final_cfg):
        cfg = dict(base_cfg, model=j["model"], preproc=j["preproc"], aug=j["aug"], subset=j["subset"], plan=plan,
                   job=j["job"], dataset_version=PRESET["dataset_version"])
        run = res.run_name(j["model"], cfg["dataset_version"], j["preproc"], j["aug"], j["subset"])
        out = work / run
        out.mkdir(parents=True, exist_ok=True)
        print(f"=== job {j['job']}: {j['model']} {j['ablation']} ({res.ABLATION_LABELS[j['ablation']]}) seed {j['seed']} "
              f"-> {run}_seed{j['seed']} ===")
        d = job_data(data, j["preproc"], j["subset"], data_work, examples_dir=out / "plots")
        write_params(out / "params.yaml", cfg)
        (out / "dataset_report.json").write_text(json.dumps(d["report"], indent=2, default=str))
        specs.append(dict(name=f"job{j['job']}_{run}_seed{j['seed']}", cfg=cfg, seed=j["seed"], data=d, out=out))
    deadline = t_start + budget_h * 3600
    if job != "both":
        s = specs[0]
        cfg = dict(s["cfg"], time_budget_h=max(0.05, (deadline - time.time()) / 3600 - 0.4))  # 0.4 h for eval + export
        print(f"=== {s['name']}: training budget {cfg['time_budget_h']:.2f} h (safety stop), {cfg['workers']} workers ===")
        try:
            run_seed(cfg, s["seed"], s["data"], s["out"], work / "preds")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    else:
        run_parallel(specs, work, deadline, n_gpus)
    return [s["out"] for s in specs]


def prebuild_label_caches(yaml_paths):
    """Build Ultralytics' labels.cache files once, before two concurrent jobs could write the same file."""
    try:
        from ultralytics.cfg import get_cfg
        from ultralytics.data import build_yolo_dataset
        from ultralytics.data.utils import check_det_dataset
        cfg = get_cfg()
        for y in sorted({str(p) for p in yaml_paths}):
            d = check_det_dataset(y)
            for k in ("train", "val", "test"):
                if d.get(k):
                    build_yolo_dataset(cfg, d[k], 16, d, mode="val")
    except Exception as e:  # noqa: BLE001  (an optimisation only)
        print(f"[jobs] label-cache prebuild skipped: {type(e).__name__}: {e}")


def _tail(path, n=60):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return []


def _progress(path):
    lines = [seg.strip() for ln in _tail(path, 5) for seg in ln.split("\r") if seg.strip()]
    return lines[-1][:160] if lines else "(no output yet)"


def run_parallel(specs, work, deadline, n_gpus, poll_s=15, heartbeat_s=600):
    """JOB="both" (after teammate's notebook 04's runner): one subprocess per GPU with CUDA_VISIBLE_DEVICES and a log
    per job, both at once with 2 GPUs, one after the other with 1 GPU. A job that dies of CUDA OOM is relaunched with
    half the batch (batch > 4, twice at most); any other crash is retried once if time is left. Each job writes its
    own results json (run_seed), so a failed job never hides the other one's results."""
    import pickle
    work = Path(work)
    jobs_dir, logs = work / "jobs", work / "logs"
    jobs_dir.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    gpus = [0, 1] if n_gpus >= 2 else [0] if n_gpus == 1 else [None]
    concurrent = len(gpus) > 1 and len(specs) > 1
    try:  # weights + plot font fetched once here, not by two jobs writing the same file at the same time
        from ultralytics.utils.checks import check_font
        from ultralytics.utils.downloads import attempt_download_asset
        for m in sorted({s["cfg"]["model"] for s in specs}):
            attempt_download_asset(str(work / f"{m}.pt"))
        check_font()
    except Exception as e:  # noqa: BLE001
        print(f"[jobs] pre-download skipped: {type(e).__name__}: {e}")
    if concurrent:
        prebuild_label_caches([s["data"]["yolo_yaml"] for s in specs])
    bench_src = str(Path(__file__).resolve().parents[1])
    for s in specs:
        s.update(batch=s["cfg"]["batch"], oom_tries=0, tries=0)
        s["pkl"] = jobs_dir / f"{s['name']}.data.pkl"
        s["pkl"].write_bytes(pickle.dumps(s["data"]))
    pending, running, status, free = list(specs), {}, {}, list(gpus)
    print(f"[jobs] {len(specs)} jobs on GPU(s) {gpus}: {'at the same time' if concurrent else 'one after the other'}; "
          f"logs in {logs}")
    last_beat = time.time()
    while pending or running:
        while pending and free:
            s, gpu = pending.pop(0), free.pop(0)
            left_h = (deadline - time.time()) / 3600
            n_left = 1 if concurrent else len(pending) + 1
            budget = max(0.05, (left_h - 0.4 * n_left) / n_left)
            cfg = dict(s["cfg"], batch=s["batch"], time_budget_h=budget, device="cpu" if gpu is None else 0)
            spec = {"cfg": cfg, "seed": s["seed"], "data_pkl": str(s["pkl"]), "out_dir": str(s["out"]),
                    "preds_dir": str(work / "preds")}
            jf = jobs_dir / f"{s['name']}.json"
            jf.write_text(json.dumps(spec, indent=2, default=str))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu), PYTHONUNBUFFERED="1",
                       PYTHONPATH=os.pathsep.join([bench_src] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
            fh = open(logs / f"{s['name']}.log", "a", encoding="utf-8")
            p = subprocess.Popen([sys.executable, "-m", "runners.ultralytics_runner", str(jf)], stdout=fh,
                                 stderr=subprocess.STDOUT, env=env, cwd=str(work))
            running[s["name"]] = (s, p, gpu, fh, time.time())
            print(f"[jobs {time.strftime('%H:%M')}] start {s['name']} on GPU {gpu}: batch {s['batch']}, "
                  f"{cfg['workers']} workers, training budget {budget:.2f} h -> log {fh.name}")
        time.sleep(poll_s)
        for name, (s, p, gpu, fh, t0) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            del running[name]
            free.append(gpu)
            mins = (time.time() - t0) / 60
            if rc == 0:
                status[name] = "ok"
                print(f"[jobs {time.strftime('%H:%M')}] done  {name} in {mins:.0f} min")
                continue
            txt = "\n".join(_tail(fh.name, 80)).lower()
            left_h = (deadline - time.time()) / 3600
            if ("out of memory" in txt or "outofmemoryerror" in txt) and s["batch"] > 4 and s["oom_tries"] < 2 \
                    and left_h > 0.5:
                s["oom_tries"] += 1
                s["batch"] //= 2
                pending.insert(0, s)
                print(f"[jobs] {name}: CUDA out of memory -> relaunch with batch {s['batch']}")
            elif s["tries"] < 1 and left_h > 1.0:
                s["tries"] += 1
                pending.insert(0, s)
                print(f"[jobs] {name} failed (exit {rc}) after {mins:.0f} min -> one more try. Log tail:\n"
                      + "\n".join(_tail(fh.name, 15)))
            else:
                status[name] = f"FAILED (exit {rc})"
                print(f"[jobs] {name} FAILED (exit {rc}); its results json keeps what was done. Log tail:\n"
                      + "\n".join(_tail(fh.name, 15)))
        if running and time.time() - last_beat > heartbeat_s:
            last_beat = time.time()
            for name, (s, p, gpu, fh, t0) in running.items():
                print(f"[jobs {time.strftime('%H:%M')}] {name} (GPU {gpu}, {(time.time() - t0) / 60:.0f} min): "
                      f"{_progress(fh.name)}")
    for s in specs:  # the full logs travel with the results
        log = logs / f"{s['name']}.log"
        if log.is_file():
            shutil.copy2(log, Path(s["out"]) / log.name)
    print("[jobs] " + " | ".join(f"{k}: {v}" for k, v in status.items()))
    return status


def _job_main(job_json):
    """Entry point of one JOB="both" subprocess: python -m runners.ultralytics_runner <job.json>."""
    import pickle
    j = json.loads(Path(job_json).read_text(encoding="utf-8"))
    data = pickle.loads(Path(j["data_pkl"]).read_bytes())
    path = run_seed(j["cfg"], j["seed"], data, j["out_dir"], j["preds_dir"])
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    return 0 if (r.get("val") or {}).get("map") is not None else 1


if __name__ == "__main__":
    sys.exit(_job_main(sys.argv[1]))
