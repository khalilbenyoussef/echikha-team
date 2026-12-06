"""Official test-set submission: <team>_predictions.json from the best finished run on VAL.

    .venv/Scripts/python underwater/benchmark/make_submission.py --team MyTeam             # reads benchmark/results/
    .venv/Scripts/python underwater/benchmark/make_submission.py --team MyTeam path/to/zips --run yolo26n_A2_seed0

1. Reads every <run>_seed<k>.json (folders / zips, either version of nb_ultralytics) and picks the finished run
   (val and test scored) with the best VAL mAP50-95: choose on val, the test split is only reported (rule from
   teammate's notebook 04). --run forces one.
2. Uses that run's <run>_seed<k>_coco_test.json (written by the current notebook). For runs of the older notebook
   (no such file) it re-predicts the test images from <run>_seed<k>_best.pt in the same zip / folder, with the same
   pre-processing (UW-Enh corrected copies for PREPROC "uw"), conf 0.001, max_det 300, and builds the file with the
   same logic (common/submission.py: boxes rescaled to coco_test.json's original size, image_id by file name,
   category_id by class name).
3. Writes <team>_predictions.json (--out, default benchmark/results/submission/), re-checks it with pycocotools
   against coco_test.json on ALL test images and prints the score (a score near 0 would mean wrong ids).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE))
from common import submission  # noqa: E402
from common.dataset import COCO_JSON, DatasetInfo, find_dataset, list_images, yolo_to_coco  # noqa: E402
import aggregate  # noqa: E402  (same loader as the benchmark table)


def _sibling(src, name):
    """Bytes of the file `name` next to a results json given as 'folder/x.json' or 'archive.zip!dir/x.json'."""
    if "!" in src:
        zpath, member = src.split("!", 1)
        target = str(Path(member).parent / name).replace("\\", "/")
        with zipfile.ZipFile(zpath) as z:
            if target in z.namelist():
                return z.read(target)
        return None
    p = Path(src).parent / name
    return p.read_bytes() if p.is_file() else None


def pick_run(runs, run=None):
    done = [r for r in runs if (r.get("val") or {}).get("map") is not None and (r.get("test") or {}).get("map") is not None]
    if run:
        sel = [r for r in done if f"{r.get('run_name') or r['model']}_seed{r.get('seed')}" == run]
        if not sel:
            raise SystemExit(f"--run {run}: no finished run with that name")
        return sel[0], done
    if not done:
        raise SystemExit("no finished run (val and test scored) found")
    return max(done, key=lambda r: r["val"]["map"]), done


def repredict(r, data_root, device, work):
    """Older-notebook run: test predictions from its best.pt, same pre-processing as in training."""
    from runners.ultralytics_runner import predict_coco
    stem = f"{r.get('run_name') or r['model']}_seed{r.get('seed')}"
    w = _sibling(r["_src"], f"{stem}_best.pt")
    if w is None:
        raise SystemExit(f"{stem}: no coco_test json and no {stem}_best.pt next to {r['_src']} -> cannot re-predict")
    weights = work / f"{stem}_best.pt"
    weights.write_bytes(w)
    info = DatasetInfo(data_root)
    test_dir = info.splits["test"]["images"]
    if (r.get("preproc") or "none") == "uw":
        from common import underwater as uw
        params = {k: v for k, v in ((r.get("preproc_report") or {}).get("params") or uw.PARAMS).items()
                  if k in ("alpha", "max_gain", "clip_limit", "tile_grid", "jpeg_quality")}
        if params != {k: uw.PARAMS[k] for k in params}:
            print(f"[submission] WARNING: the run used UW-Enh params {params}, this code has {uw.PARAMS}")
        dst = work / "test_uw"
        uw.correct_dir(test_dir, dst)
        test_dir = dst
        print(f"[submission] UW-Enh applied to the test images (as in training) -> {dst}")
    print(f"[submission] re-predicting {len(list_images(test_dir))} test images with {weights.name} on {device}")
    preds = predict_coco(weights, test_dir, device=device, half=device != "cpu")
    gt = info.splits["test"]["coco"]
    if not gt:
        yolo_to_coco(info, work / "gt", splits=("test",))
        gt = work / "gt" / "test" / COCO_JSON
    from common import coco_eval
    ref = coco_eval.evaluate(gt, preds, class_names=info.names, verbose=False)["map"]  # prepared 640-px test labels
    return preds, submission.image_sizes(gt), info.names, ref


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=[str(HERE / "results")])
    ap.add_argument("--team", required=True)
    ap.add_argument("--run", default=None, help="force a run, e.g. yolo26n_A2_seed0")
    ap.add_argument("--data", default=str(HERE.parent / "data" / "raw"), help="dataset root (UW-prepared, searched)")
    ap.add_argument("--out", default=str(HERE / "results" / "submission"))
    ap.add_argument("--device", default=None, help="0 or cpu (default: GPU if available)")
    ap.add_argument("--include-smoke", action="store_true")
    a = ap.parse_args()
    runs, _, _ = aggregate.load(a.paths, a.include_smoke)
    r, done = pick_run(runs, a.run)
    print("finished runs by VAL mAP50-95 (test only reported):")
    for x in sorted(done, key=lambda x: -x["val"]["map"])[:8]:
        print(f"  {'->' if x is r else '  '} {x.get('run_name') or x['model']}_seed{x.get('seed')}: val {x['val']['map']:.4f} "
              f"| test {x['test']['map']:.4f} | {x.get('ablation_id')}{' (smoke)' if x.get('smoke') else ''}")
    stem = f"{r.get('run_name') or r['model']}_seed{r.get('seed')}"
    root = find_dataset(a.data, search_roots=())
    ct = submission.find_coco_test(root)
    if not ct:
        raise SystemExit(f"no coco_test.json in {root}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"{a.team}_predictions.json"
    names = [n for n in DatasetInfo(root).names]
    raw = _sibling(r["_src"], f"{stem}_coco_test.json")
    if raw is not None:
        sub = json.loads(raw)
        print(f"[submission] using {stem}_coco_test.json from {r['_src'].split('!')[0]} ({len(sub)} boxes)")
        cs = r.get("coco_submission") or {}
        ref = (cs.get("pycocotools") or {}).get("map") if cs.get("scope", "").startswith("all") else None
        if cs:
            print(f"[submission] the notebook's own check: pycocotools {cs['pycocotools']['map']} vs evaluator "
                  f"{cs.get('evaluator_test_map')} on {cs.get('scope')} (diff {cs.get('diff_pts')} pts)")
    else:
        import torch
        device = a.device or ("0" if torch.cuda.is_available() else "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            preds, sizes, names, ref = repredict(r, root, device, Path(tmp))
            sub, rep = submission.build(preds, ct, sizes)
            if rep["n_unknown_images"] or rep["unknown_classes"]:
                print(f"[submission] WARNING: {rep}")
    dst.write_text(json.dumps(sub), encoding="utf-8")
    s = submission.score(sub, ct, names)  # all images of coco_test.json
    n_img = len({d["image_id"] for d in sub})
    print(f"\n{dst}: {len(sub)} boxes on {n_img} images, run {stem} ({r.get('ablation_id')})")
    print(f"pycocotools vs {ct} (all {s['n_images']} test images): mAP50-95 {s['map']:.4f} | mAP50 {s['map50']:.4f} "
          f"| AR@100 {s['recall']:.4f}  (run's own evaluator: test mAP50-95 {r['test']['map']:.4f})")
    if n_img < s["n_images"]:
        print(f"WARNING: the file covers {n_img} of the {s['n_images']} test images (a SMOKE run?): the others count "
              "as missed objects in the score above")
    if ref is not None:
        diff = abs(s["map"] - ref) * 100
        print(f"consistency: same predictions scored by our evaluator on the prepared test labels: {ref:.4f} "
              f"(diff {diff:.2f} pts) -> {'OK' if diff <= 1 else 'CHECK: ids / classes / rescaling'}")


if __name__ == "__main__":
    main()
