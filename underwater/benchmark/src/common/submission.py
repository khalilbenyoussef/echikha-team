"""Official COCO submission for the test set + its pycocotools check (logic from teammate's notebook 04).

The models predict on the prepared 640-px test images; the jury scores against UW-prepared/coco_test.json (the
original-size test annotations). So, as in notebook 04: boxes are rescaled to the original size given by
coco_test.json, image_id is looked up by FILE NAME and category_id by class NAME (never by index), and the file is
re-scored with pycocotools against coco_test.json (category ids restricted to the 12 class names: Roboflow's
super-category id 0 is not a class).
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

COCO_TEST = "coco_test.json"


def find_coco_test(*roots):
    """coco_test.json in the first root that has it (the dataset root, e.g. UW-prepared/), else None."""
    for r in roots:
        if r and (Path(r) / COCO_TEST).is_file():
            return Path(r) / COCO_TEST
    return None


def image_sizes(coco_json):
    """file name -> (width, height) of the images the predictions were made on (our test ground truth)."""
    d = json.loads(Path(coco_json).read_text(encoding="utf-8"))
    return {Path(im["file_name"]).name: (im["width"], im["height"]) for im in d["images"]}


def build(preds, coco_test, pred_sizes):
    """preds: [{"file_name", "category_name", "bbox" (xywh in the predicted image's pixels), "score"}] ->
    (submission list [{"image_id", "category_id", "bbox", "score"}] in coco_test.json's pixels, report)."""
    coco = json.loads(Path(coco_test).read_text(encoding="utf-8"))
    id_of = {Path(im["file_name"]).name: im["id"] for im in coco["images"]}
    size_of = {Path(im["file_name"]).name: (im["width"], im["height"]) for im in coco["images"]}
    cat_of = {c["name"].strip().lower(): c["id"] for c in coco["categories"]}
    out, miss_img, miss_cat, miss_size = [], set(), set(), set()
    for p in preds:
        fn, cname = Path(p["file_name"]).name, str(p["category_name"]).strip().lower()
        if fn not in id_of:
            miss_img.add(fn)
            continue
        if cname not in cat_of:
            miss_cat.add(cname)
            continue
        if fn not in pred_sizes:
            miss_size.add(fn)
            continue
        (w, h), (W0, H0) = pred_sizes[fn], size_of[fn]
        sx, sy = W0 / w, H0 / h
        x, y, bw, bh = p["bbox"]
        out.append({"image_id": id_of[fn], "category_id": cat_of[cname],
                    "bbox": [round(x * sx, 2), round(y * sy, 2), round(bw * sx, 2), round(bh * sy, 2)],
                    "score": round(float(p["score"]), 5)})
    rep = {"coco_test": str(coco_test), "boxes": len(out), "images_in_coco_test": len(id_of),
           "unknown_images": sorted(miss_img)[:5], "n_unknown_images": len(miss_img),
           "unknown_classes": sorted(miss_cat), "missing_size": len(miss_size)}
    return out, rep


def score(sub, coco_test, class_names, image_names=None):
    """pycocotools mAP50-95 / mAP50 / AR@100 of a submission against coco_test.json. image_names: score only these
    test images (SMOKE runs predict a subset); default all images of coco_test.json."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(coco_test))
    cat_of = {c["name"].strip().lower(): c["id"] for c in gt.dataset["categories"]}
    cat_ids = [cat_of[n.strip().lower()] for n in class_names if n.strip().lower() in cat_of]
    if len(cat_ids) != len(class_names):
        raise ValueError(f"coco_test.json lacks classes: {sorted(set(map(str.lower, class_names)) - set(cat_of))}")
    id_of = {Path(im["file_name"]).name: im["id"] for im in gt.dataset["images"]}
    img_ids = sorted(id_of.values()) if image_names is None else sorted(id_of[n] for n in image_names if n in id_of)
    keep = set(img_ids)
    dets = [d for d in sub if d["image_id"] in keep]
    if not dets:
        return {"map": 0.0, "map50": 0.0, "recall": 0.0, "n_images": len(img_ids), "boxes": 0}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        E = COCOeval(gt, dt, "bbox")
        E.params.catIds, E.params.imgIds = cat_ids, img_ids
        E.evaluate()
        E.accumulate()
        E.summarize()
    return {"map": round(float(E.stats[0]), 5), "map50": round(float(E.stats[1]), 5), "recall": round(float(E.stats[8]), 5),
            "n_images": len(img_ids), "boxes": len(dets)}


def make(preds, coco_test, pred_sizes, class_names, out_path, image_names=None, evaluator_map=None, flag_pts=1.0):
    """build -> write out_path -> score. Returns the report stored in the results json (coco_submission)."""
    sub, rep = build(preds, coco_test, pred_sizes)
    Path(out_path).write_text(json.dumps(sub), encoding="utf-8")
    s = score(sub, coco_test, class_names, image_names)
    full = s["n_images"] == rep["images_in_coco_test"]
    rep.update(file=Path(out_path).name, pycocotools=s,
               scope=f"all {s['n_images']} test images" if full else f"{s['n_images']} test images (subset)")
    if evaluator_map is not None:
        diff = round(abs(s["map"] - evaluator_map) * 100, 2)
        rep.update(evaluator_test_map=evaluator_map, diff_pts=diff,
                   flag=diff > flag_pts or bool(rep["n_unknown_images"] or rep["unknown_classes"]))
    return rep
