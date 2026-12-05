"""OPTIONAL entry: D-FINE-N trained with DEIM (official repo https://github.com/ShihuaHuang95/DEIM).

clone the repo -> COCO dataset config (remap_mscoco_category False) -> D-FINE-N + DEIM config with the epoch schedule
scaled to EPOCHS -> train with the repo's train.py (fine-tuned from the COCO DEIM-D-FINE-N checkpoint when it can
be downloaded, otherwise from the ImageNet HGNetv2-B0 backbone) -> predict val + test (300 queries, score >= 0.001)
-> common.coco_eval -> common.profile -> ONNX with the repo's tools/deployment/export_onnx.py.
Every stage is guarded: a failure is printed clearly, recorded in the results json, and the notebook goes on.
"""
from __future__ import annotations

import gc
import json
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from common import coco_eval, results as res
from common import profile as prof
from common.dataset import list_images

REPO_URL = "https://github.com/ShihuaHuang95/DEIM.git"
BASE_CFG = "deim_dfine/deim_hgnetv2_n_coco.yml"        # D-FINE-N architecture + DEIM training (README model zoo)
COCO_CKPT_GDRIVE = "1ZPEhiU9nhW4M5jLnYOFwTSLQC1Ugf62e"   # DEIM-D-FINE-N COCO checkpoint (README "ckpt" link)
IMGSZ = 640                                              # the repo's default eval_spatial_size
REF_BATCH, REF_EPOCHS = 128, 160                         # values of the official N recipe on COCO
PARAMS = {"imgsz": IMGSZ, "epochs": 100, "total_batch_size": 32, "lr": 0.0008, "backbone_lr": 0.0004,
          "weight_decay": 1e-4, "use_amp": True, "schedule": "DEIM N recipe scaled to EPOCHS (aug policy, mixup, "
                                                           "no-aug last epochs); lr scaled linearly with batch"}
SCORE_MIN = 0.001


def _run(cmd, cwd, log, timeout=None, keep=r"Epoch: \[\d+\].*Total time|IoU=0.50:0.95 \| area=   all \| maxDets=100|"
                                            r"best_stat|Traceback|Error|error|Not init|Tuning|Check export|Simplify"):
    """Run a command, stream the interesting lines into the notebook, keep the full log on disk."""
    print("$", " ".join(map(str, cmd)))
    t0 = time.time()
    tail = []
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.Popen(list(map(str, cmd)), cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, errors="replace")
        try:
            for line in p.stdout:
                f.write(line)
                tail = (tail + [line.rstrip()])[-40:]
                if re.search(keep, line):
                    print("   ", line.rstrip()[:220])
                if timeout and time.time() - t0 > timeout:
                    print(f"[deim] time budget reached after {(time.time() - t0) / 3600:.2f} h: stopping training")
                    p.kill()
                    break
            p.wait()
        finally:
            if p.poll() is None:
                p.kill()
    return p.returncode, tail


TV_SHIM_MARK = "# >>> benchmark: torchvision >= 0.21 compat"
TV_SHIM = TV_SHIM_MARK + ''' (added by deim_runner.py)
def _bench_tv_compat():
    """torchvision >= 0.21 calls Transform.transform() / make_params(); DEIM's transforms implement the old
    _transform() / _get_params(). Alias them on DEIM's own classes (no-op on older torchvision)."""
    import inspect
    import sys as _sys
    import torchvision.transforms.v2 as _T
    if hasattr(_T.Transform, "_transform"):
        return
    for _n, _m in list(_sys.modules.items()):
        if not _n.startswith(__name__):
            continue
        for _, _c in inspect.getmembers(_m, inspect.isclass):
            if issubclass(_c, _T.Transform) and _c.__module__.startswith(__name__):
                if "_transform" in _c.__dict__ and "transform" not in _c.__dict__:
                    _c.transform = _c.__dict__["_transform"]
                if "_get_params" in _c.__dict__ and "make_params" not in _c.__dict__:
                    _c.make_params = _c.__dict__["_get_params"]


_bench_tv_compat()
'''


def patch_repo(repo):
    """Compatibility patches applied to the fresh clone (idempotent); listed in the results json."""
    init = Path(repo) / "engine" / "data" / "transforms" / "__init__.py"
    txt = init.read_text(encoding="utf-8")
    if TV_SHIM_MARK not in txt:
        init.write_text(txt.rstrip() + "\n\n\n" + TV_SHIM, encoding="utf-8")
    return ["engine/data/transforms/__init__.py: alias _transform/_get_params for torchvision >= 0.21"]


def setup_repo(work):
    repo = Path(work) / "DEIM"
    if not (repo / "train.py").is_file():
        subprocess.run(["git", "clone", "--depth", "1", "-q", REPO_URL, str(repo)], check=True)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    return repo, commit, patch_repo(repo)


def fetch_coco_ckpt(work):
    dst = Path(work) / "deim_dfine_hgnetv2_n_coco.pth"
    if dst.is_file() and dst.stat().st_size > 1e6:
        return dst
    try:
        import gdown
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=False)
        try:
            import gdown
        except ImportError:
            return None
    try:
        gdown.download(id=COCO_CKPT_GDRIVE, output=str(dst), quiet=True)
        return dst if dst.is_file() and dst.stat().st_size > 1e6 else None
    except Exception as e:  # noqa: BLE001
        print(f"[deim] COCO checkpoint download failed ({type(e).__name__}: {e}); training from the ImageNet backbone")
        return None


def write_config(repo, coco_root, num_classes, epochs, batch, workers, out_dir):
    """Our config on top of the official N recipe; DEIM's yaml loader deep-merges dicts, so only the listed keys change."""
    import yaml
    s = epochs / REF_EPOCHS
    no_aug = max(1, round(12 * s))
    stop = max(1, epochs - no_aug)
    p0 = min(max(1, round(4 * s)), stop)
    p1 = min(max(p0 + 1, round(78 * s)), stop)
    k = batch / REF_BATCH
    root = Path(coco_root).resolve()
    cfg = {
        "__include__": [f"./{BASE_CFG}"],
        "output_dir": str(Path(out_dir).resolve()),
        "num_classes": int(num_classes), "remap_mscoco_category": False,
        "epoches": int(epochs), "no_aug_epoch": int(no_aug),
        "train_dataloader": {
            "total_batch_size": int(batch), "num_workers": int(workers),
            "dataset": {"img_folder": str(root / "train"), "ann_file": str(root / "train" / "_annotations.coco.json"),
                        "transforms": {"policy": {"epoch": [p0, p1, stop]}}},
            "collate_fn": {"mixup_epochs": [p0, p1], "stop_epoch": stop}},
        "val_dataloader": {
            "total_batch_size": int(batch), "num_workers": int(workers),
            "dataset": {"img_folder": str(root / "valid"), "ann_file": str(root / "valid" / "_annotations.coco.json")}},
        "optimizer": {"type": "AdamW", "params": [
            {"params": "^(?=.*backbone)(?!.*norm|bn).*$", "lr": PARAMS["backbone_lr"] * k},
            {"params": "^(?=.*backbone)(?=.*norm|bn).*$", "lr": PARAMS["backbone_lr"] * k, "weight_decay": 0.},
            {"params": "^(?=.*(?:encoder|decoder))(?=.*(?:norm|bn|bias)).*$", "weight_decay": 0.}],
            "lr": PARAMS["lr"] * k, "betas": [0.9, 0.999], "weight_decay": PARAMS["weight_decay"]},
    }
    path = Path(repo) / "configs" / "bench_deim_dfine_n.yml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    sched = {"epochs": epochs, "aug_policy_epochs": [p0, p1, stop], "mixup_epochs": [p0, p1], "stop_epoch": stop,
             "no_aug_epochs": no_aug, "batch": batch, "lr": PARAMS["lr"] * k, "backbone_lr": PARAMS["backbone_lr"] * k}
    return path, sched


def best_ckpt(out_dir):
    for n in ("best_stg2.pth", "best_stg1.pth", "last.pth"):
        if (Path(out_dir) / n).is_file():
            return Path(out_dir) / n
    return None


def load_model(repo, cfg_path, ckpt, device):
    import torch
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from engine.core import YAMLConfig
    cfg = YAMLConfig(str(cfg_path), resume=str(ckpt))
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    state = ck["ema"]["module"] if "ema" in ck else ck["model"]
    cfg.model.load_state_dict(state)
    model = cfg.model.deploy().to(device).eval()
    post = cfg.postprocessor.deploy().to(device).eval()
    return model, post


def predict_coco(model, post, image_dir, id_to_name, device, chunk=16):
    import torch
    import torchvision.transforms as T
    from PIL import Image
    tf = T.Compose([T.Resize((IMGSZ, IMGSZ)), T.ToTensor()])  # the repo's inference transform (tools/inference)
    images = list_images(image_dir)
    out = []
    with torch.no_grad():
        for i in range(0, len(images), chunk):
            batch = images[i:i + chunk]
            pil = [Image.open(p).convert("RGB") for p in batch]
            x = torch.stack([tf(im) for im in pil]).to(device)
            sizes = torch.tensor([[im.width, im.height] for im in pil], device=device)
            labels, boxes, scores = post(model(x), sizes)
            for p, lab, box, sc in zip(batch, labels.tolist(), boxes.tolist(), scores.tolist()):
                for c, (x0, y0, x1, y1), s in zip(lab, box, sc):
                    if s < SCORE_MIN or int(c) not in id_to_name:
                        continue
                    out.append({"file_name": p.name, "category_name": id_to_name[int(c)],
                                "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                                "score": round(float(s), 5)})
    return out


def export_onnx(repo, cfg_path, ckpt, out_path, log):
    """The repo's exporter (opset 16, dynamic batch, inputs images + orig_target_sizes, onnxsim). If it fails
    (e.g. a newer torch.onnx default), fall back to a static 1x3x640x640 legacy export with the same graph."""
    rc, tail = _run([sys.executable, "tools/deployment/export_onnx.py", "--check", "-c", cfg_path, "-r", ckpt], repo, log)
    produced = Path(str(ckpt).replace(".pth", ".onnx"))
    info = {"input": f"Nx3x{IMGSZ}x{IMGSZ} + orig_target_sizes", "nms": "none (DETR, top-300 queries)", "end2end": True,
            "tool": "DEIM tools/deployment/export_onnx.py",
            "note": "GridSample (deformable attention): not supported natively by TensorRT 8.2 (Jetson Nano)"}
    if rc != 0 or not produced.is_file():
        print("[deim] repo exporter failed, legacy static export:", *tail[-5:], sep="\n    ")
        import torch
        model, post = load_model(repo, cfg_path, ckpt, "cpu")

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model, self.post = model, post

            def forward(self, images, orig_target_sizes):
                return self.post(self.model(images), orig_target_sizes)

        x, sz = torch.rand(1, 3, IMGSZ, IMGSZ), torch.tensor([[IMGSZ, IMGSZ]])
        kw = {"dynamo": False} if "dynamo" in torch.onnx.export.__code__.co_varnames else {}
        torch.onnx.export(M().eval(), (x, sz), str(produced), input_names=["images", "orig_target_sizes"],
                          output_names=["labels", "boxes", "scores"], opset_version=16, do_constant_folding=True, **kw)
        info.update(tool="torch.onnx.export (legacy, static 1x3x640x640)", input=f"1x3x{IMGSZ}x{IMGSZ} + orig_target_sizes")
    shutil.move(str(produced), out_path)
    try:
        import onnx
        m = onnx.load(str(out_path))
        onnx.checker.check_model(m)
        info["opset"] = max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
        info["outputs"] = [o.name for o in m.graph.output]
    except Exception as e:  # noqa: BLE001
        info["check_error"] = f"{type(e).__name__}: {e}"
    return info


def run_seed(cfg, seed, data, out_dir, preds_dir):
    name = "dfine_n_deim"
    out_dir, preds_dir = Path(out_dir), Path(preds_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)
    device = "cpu" if cfg["device"] == "cpu" else "cuda"
    r = res.make_result(name, "D-FINE", seed, epochs=cfg["epochs"], imgsz=IMGSZ, dataset_version=cfg["dataset_version"],
                        kaggle_account_tag=cfg["account_tag"], smoke=cfg["smoke"], hyperparameters=dict(PARAMS),
                        prediction={"score_min": SCORE_MIN, "max_det": 300}, evaluator="common/coco_eval.py (pycocotools)",
                        dataset_report={k: v for k, v in data["report"].items() if k != "splits"})

    def stage(sname, fn):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            print(f"\n[deim] STAGE '{sname}' FAILED -> skipped: {type(e).__name__}: {e}")
            traceback.print_exc()
            r["errors"].append({"stage": sname, "error": f"{type(e).__name__}: {e}"})
            res.write_result(r, out_dir)
            return None

    work = Path(cfg["runs_dir"]).parent
    rc = stage("clone", lambda: setup_repo(work))
    if not rc:
        return res.write_result(r, out_dir)
    repo, commit, patches = rc
    r["deim_commit"], r["deim_patches"] = commit, patches
    gt_train = json.loads((Path(data["coco_root"]) / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))
    id_to_name = {c["id"]: c["name"] for c in gt_train["categories"]}
    names = list(data["info"].names)
    num_classes = max(id_to_name) + 1  # labels are the raw category ids (remap_mscoco_category False)
    run_dir = Path(cfg["runs_dir"]) / f"{name}_seed{seed}"
    cw = stage("config", lambda: write_config(repo, data["coco_root"], num_classes, cfg["epochs"], cfg["batch"],
                                                cfg["workers"], run_dir))
    if not cw:
        return res.write_result(r, out_dir)
    cfg_path, sched = cw
    r["hyperparameters"].update(sched)
    ckpt0 = stage("coco_checkpoint", lambda: fetch_coco_ckpt(work)) if not cfg.get("from_scratch") else None
    r["init"] = "COCO DEIM-D-FINE-N checkpoint (-t)" if ckpt0 else "ImageNet HGNetv2-B0 backbone"

    def do_train():
        cmd = [sys.executable, "train.py", "-c", cfg_path, "--seed", seed]
        if device != "cpu":
            cmd.append("--use-amp")
        else:
            cmd += ["-d", "cpu"]
        if ckpt0:
            cmd += ["-t", ckpt0]
        t0 = time.time()
        code, tail = _run(cmd, repo, out_dir / f"train_seed{seed}.log", timeout=cfg.get("time_budget_h", 0) * 3600)
        b = best_ckpt(run_dir)
        if b is None:
            raise RuntimeError(f"train.py exit {code}, no checkpoint. Last lines:\n" + "\n".join(tail[-15:]))
        return {"best": b, "train_time_min": round((time.time() - t0) / 60, 2), "exit": code}

    t = stage("train", do_train)
    if not t:
        return res.write_result(r, out_dir)
    r.update(train_time_min=t["train_time_min"], best_checkpoint=t["best"].name, train_exit_code=t["exit"])
    logs = list(run_dir.glob("log*.txt"))
    if logs:
        r["epochs_trained"] = len(logs[0].read_text(encoding="utf-8", errors="replace").strip().splitlines())
    best = out_dir / f"{name}_seed{seed}_best.pth"

    def strip():  # keep only the weights used for evaluation (EMA if present): ~4x smaller than the full state
        import torch
        ck = torch.load(str(t["best"]), map_location="cpu", weights_only=False)
        state = ck["ema"]["module"] if "ema" in ck else ck["model"]
        torch.save({"model": state, "source": t["best"].name, "last_epoch": ck.get("last_epoch")}, str(best))

    if stage("strip_checkpoint", strip) is None and not best.is_file():
        shutil.copy2(t["best"], best)
    res.write_result(r, out_dir)

    mp = stage("load_best", lambda: load_model(repo, cfg_path, best, device))
    if mp:
        model, post = mp
        for split, key in (("valid", "val"), ("test", "test")):
            if split not in data["info"].splits:
                continue

            def ev(split=split):
                preds = predict_coco(model, post, Path(data["coco_root"]) / split, id_to_name, device)
                coco_eval.save_predictions(preds, preds_dir / f"{name}_seed{seed}_{split}.json")
                return coco_eval.evaluate(Path(data["coco_root"]) / split / "_annotations.coco.json", preds, class_names=names)

            m = stage(f"eval_{split}", ev)
            if m:
                r[key] = res.metrics_block(m, per_class=(key == "test"))
                r[key]["n_images"] = m["n_images"]
            res.write_result(r, out_dir)
        p = stage("profile", lambda: prof.profile_torch(model, weights=best, imgsz=IMGSZ, warmup=cfg["lat_warmup"],
                                                        runs=cfg["lat_runs"]))
        if p:
            r.update(p)
        del model, post
        gc.collect()
    onnx_path = out_dir / f"{name}_seed{seed}.onnx"
    o = stage("onnx", lambda: export_onnx(repo, cfg_path, best, onnx_path, out_dir / f"export_seed{seed}.log"))
    if o:
        r["onnx"], r["onnx_path"] = o, onnx_path.name
        r["onnx_size_mb"] = prof.size_mb(onnx_path)
    return res.write_result(r, out_dir)


def write_params(path, cfg):
    import yaml
    d = {"dfine_n_deim": {**PARAMS, "epochs": cfg["epochs"], "total_batch_size": cfg["batch"],
                          "base_config": BASE_CFG, "repo": REPO_URL},
         "prediction": {"score_min": SCORE_MIN, "max_det": 300},
         "export": {"tool": "tools/deployment/export_onnx.py", "opset": 16}}
    Path(path).write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return d
