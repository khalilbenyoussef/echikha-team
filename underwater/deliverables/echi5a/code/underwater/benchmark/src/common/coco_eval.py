"""ONE evaluator for every model of the benchmark (YOLO11 / YOLO26 / YOLOv12 / RF-DETR / D-FINE).

    from coco_eval import evaluate
    m = evaluate("valid/_annotations.coco.json", preds, class_names=names)
    m["map"], m["map50"], m["recall"], m["per_class"]

Predictions: a list (or a .json path) of dicts with
    bbox  [x, y, w, h] in pixels of the original image,   score,
    image : "file_name" (preferred, matched to the GT by file name) or "image_id" (a GT id),
    class : "category_name" (preferred, matched to the GT categories BY NAME)
            or "category_id" + pred_class_names (list index -> name or {id: name}) or a GT id.
Matching by name makes Roboflow's super-category (id 0) and any id offset between tools harmless.
Metrics are pycocotools COCOeval (bbox): mAP50-95 = stats[0], mAP50 = stats[1], recall = AR@100 = stats[8].
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path

import numpy as np


def _norm(s):
    return str(s).strip().lower()


def _load_json(x):
    if isinstance(x, (str, Path)):
        return json.loads(Path(x).read_text(encoding="utf-8"))
    return x


def load_gt(gt):
    """COCO object from a path or dict, with the fields COCOeval expects filled in."""
    from pycocotools.coco import COCO
    d = copy.deepcopy(_load_json(gt))
    d.setdefault("info", {})
    d.setdefault("licenses", [])
    for a in d.get("annotations", []):
        a.setdefault("iscrowd", 0)
        if "area" not in a or not a["area"]:
            a["area"] = float(a["bbox"][2] * a["bbox"][3])
    coco = COCO()
    coco.dataset = d
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def eval_categories(coco, class_names=None):
    """GT category ids to score: the ones named in class_names, else every category with >= 1 box
    (drops Roboflow's empty super-category)."""
    cats = coco.loadCats(coco.getCatIds())
    if class_names:
        wanted = {_norm(n) for n in class_names}
        return [c["id"] for c in cats if _norm(c["name"]) in wanted]
    used = {a["category_id"] for a in coco.dataset["annotations"]}
    return [c["id"] for c in cats if c["id"] in used]


def match_predictions(coco, preds, pred_class_names=None):
    """Map file names / class names onto GT ids. Returns (matched list, stats dict)."""
    preds = _load_json(preds) or []
    by_file, by_stem = {}, {}
    for im in coco.dataset["images"]:
        name = Path(im["file_name"]).name
        by_file[name] = im["id"]
        by_stem[Path(name).stem] = im["id"]
    gt_ids = set(by_file.values())
    name_to_gt = {_norm(c["name"]): c["id"] for c in coco.loadCats(coco.getCatIds())}
    if isinstance(pred_class_names, (list, tuple)):
        pred_class_names = dict(enumerate(pred_class_names))
    out, miss_img, miss_cat = [], 0, set()
    for p in preds:
        # image
        if "file_name" in p:
            fn = Path(str(p["file_name"])).name
            img_id = by_file.get(fn, by_stem.get(Path(fn).stem))
        else:
            img_id = p.get("image_id") if p.get("image_id") in gt_ids else None
        if img_id is None:
            miss_img += 1
            continue
        # category
        if "category_name" in p:
            cname = p["category_name"]
        elif pred_class_names is not None:
            cname = pred_class_names.get(int(p["category_id"]))
        else:
            cname = None
        cat_id = name_to_gt.get(_norm(cname)) if cname is not None else p.get("category_id")
        if cat_id is None:
            miss_cat.add(str(cname))
            continue
        x, y, w, h = (float(v) for v in p["bbox"])
        out.append({"image_id": img_id, "category_id": int(cat_id), "bbox": [x, y, w, h], "score": float(p["score"])})
    stats = {"n_pred": len(preds), "n_matched": len(out), "unmatched_images": miss_img, "unknown_classes": sorted(miss_cat)}
    if miss_img or miss_cat:
        print(f"[coco_eval] WARNING: {miss_img} predictions on unknown images, unknown classes {sorted(miss_cat)}")
    return out, stats


def evaluate(gt, preds, class_names=None, pred_class_names=None, verbose=True, max_dets=100):
    """Return {"map", "map50", "map75", "recall" (AR@max_dets), "per_class": {name: {"ap", "ap50", "n_gt"}}, ...}."""
    from pycocotools.cocoeval import COCOeval
    coco = gt if hasattr(gt, "loadRes") else load_gt(gt)
    cat_ids = eval_categories(coco, class_names)
    id_to_name = {c["id"]: c["name"] for c in coco.loadCats(cat_ids)}
    n_gt = {cid: len(coco.getAnnIds(catIds=[cid], iscrowd=False)) for cid in cat_ids}
    dets, mstats = match_predictions(coco, preds, pred_class_names)
    dets = [d for d in dets if d["category_id"] in id_to_name]
    empty = {"map": 0.0, "map50": 0.0, "map75": 0.0, "recall": 0.0,
             "per_class": {id_to_name[c]: {"ap": 0.0, "ap50": 0.0, "n_gt": n_gt[c]} for c in cat_ids},
             "n_images": len(coco.dataset["images"]), "n_gt": int(sum(n_gt.values())), **mstats}
    if not dets:
        print("[coco_eval] no predictions -> all metrics 0")
        return empty
    with contextlib.redirect_stdout(io.StringIO()):
        dt = coco.loadRes(dets)
    E = COCOeval(coco, dt, iouType="bbox")
    E.params.catIds = cat_ids
    E.params.maxDets = [1, 10, max_dets]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        E.evaluate()
        E.accumulate()
        E.summarize()
    if verbose:
        print(buf.getvalue().rstrip())
    prec = E.eval["precision"]  # [T(iou), R(recall), K(cat), A(area), M(maxdet)]
    per_class = {}
    for k, cid in enumerate(E.params.catIds):
        p_all, p50 = prec[:, :, k, 0, -1], prec[0, :, k, 0, -1]
        ap = float(np.mean(p_all[p_all > -1])) if (p_all > -1).any() else 0.0
        ap50 = float(np.mean(p50[p50 > -1])) if (p50 > -1).any() else 0.0
        if n_gt[cid] == 0:  # no ground truth in this split: AP undefined (pycocotools leaves it out of the mean)
            per_class[id_to_name[cid]] = {"ap": None, "ap50": None, "n_gt": 0}
            continue
        per_class[id_to_name[cid]] = {"ap": round(ap, 5), "ap50": round(ap50, 5), "n_gt": n_gt[cid]}
    s = E.stats
    res = {"map": round(float(max(s[0], 0)), 5), "map50": round(float(max(s[1], 0)), 5),
           "map75": round(float(max(s[2], 0)), 5), "recall": round(float(max(s[8], 0)), 5),
           "map_small": round(float(s[3]), 5), "map_medium": round(float(s[4]), 5), "map_large": round(float(s[5]), 5),
           "per_class": per_class, "n_images": len(coco.dataset["images"]), "n_gt": int(sum(n_gt.values())), **mstats}
    if verbose:
        print(f"[coco_eval] mAP50-95 {res['map']:.4f}  mAP50 {res['map50']:.4f}  AR@{max_dets} {res['recall']:.4f}")
        for n, v in per_class.items():
            ap = "  -   " if v["ap"] is None else f"{v['ap']:.4f}"
            ap50 = "  -   " if v["ap50"] is None else f"{v['ap50']:.4f}"
            print(f"[coco_eval]   {n:25s} AP {ap}  AP50 {ap50}  (n_gt {v['n_gt']})")
    return res


def save_predictions(preds, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(preds), encoding="utf-8")
    return Path(path)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Score a COCO predictions json against a COCO GT json")
    ap.add_argument("gt")
    ap.add_argument("preds")
    ap.add_argument("--names", nargs="*", help="class names to score (default: every GT category with boxes)")
    ap.add_argument("--out", help="write the metrics json here")
    a = ap.parse_args()
    res = evaluate(a.gt, a.preds, class_names=a.names)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
