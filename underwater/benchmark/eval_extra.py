"""Score finished runs on an extra labelled test set with the benchmark's evaluator and prediction settings.

    .venv/Scripts/python underwater/benchmark/eval_extra.py                       # Seaclear-unseen-40, default models
    .venv/Scripts/python underwater/benchmark/eval_extra.py --data path/to/set --name my_set --runs yolo26n_seed0 \
        --weights "nb04 final_long=underwater/benchmark/results/notebook04_results1.zip!backup/final_long_best.pt"

Inputs
  --data     a YOLO-format set: data.yaml (the benchmark's 12 class names) + test/images + test/labels (searched).
             Optional next to data.yaml: SOURCE.txt (quoted in the report) and images.csv with the columns
             neighbour_of_a_test_frame / other_objects_not_labelled (counted in the caveats).
  --runs     benchmark runs <run>_seed<k>: <run>_seed<k>.json and <run>_seed<k>_best.pt from the result zips / folders in
             --results (same loader as aggregate.py). A run whose json says preproc "uw" (A1, A3) gets
             common/underwater.py correct() on the images first, as in training and on the board.
  --weights  other weights, "LABEL=file.pt" or "LABEL=archive.zip!member.pt" (no UW-Enh; end with ":uw" to apply it).
             If the archive holds <member without _best.pt>.json with results.test.mAP50_95 (notebook 04 layout), that
             official-test score is shown as a reference.
Predictions: runners/ultralytics_runner.predict_coco (imgsz 640, conf 0.001, iou 0.7, max_det 300, FP16 on GPU), as in
the benchmark; scored with common/coco_eval.py (pycocotools) on the set's own labels. Classes without a box in the set
are left out of the mean (pycocotools), so mAP averages over the classes present.
Outputs (--out, default results/summary/): <name>.md and <name>.csv (per-class AP50-95 in both).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE))
from common import coco_eval  # noqa: E402
from common.dataset import COCO_JSON, DatasetInfo, find_dataset, list_images, read_yolo_labels, yolo_to_coco  # noqa: E402
import aggregate  # noqa: E402  (same run loader as the benchmark table)
from make_submission import _sibling  # noqa: E402  (file next to a run json, in a folder or a zip)

DEFAULT_RUNS = ["yolo26n_seed0", "yolo26n_A1_seed0", "yolo26n_A2_seed0", "yolo11n_seed0"]
NB04_ZIP = HERE / "results" / "notebook04_results1.zip"
DEFAULT_WEIGHTS = [f"nb04 final_long={NB04_ZIP}!backup/final_long_best.pt",
                   f"nb04 base_s0={NB04_ZIP}!backup/base_s0_best.pt"]


def _truthy(v):
    return str(v).strip().lower() in ("true", "1", "yes")


def _rel(p):
    """Path relative to the repo root when inside it (reports carry no machine-specific prefix)."""
    s = str(p)
    zpart, bang, member = s.partition("!")
    try:
        zpart = Path(zpart).resolve().relative_to(HERE.parent.parent).as_posix()
    except ValueError:
        zpart = Path(zpart).as_posix()
    return zpart + bang + member


def load_set(data):
    root = find_dataset(data, search_roots=())
    info = DatasetInfo(root)
    if "test" not in info.splits or not info.splits["test"]["labels"]:
        raise SystemExit(f"{root}: needs test/images + test/labels")
    imgs = list_images(info.splits["test"]["images"])
    per_class = Counter()
    for p in imgs:
        for c, *_ in read_yolo_labels(info.splits["test"]["labels"] / f"{p.stem}.txt"):
            per_class[info.names[c]] += 1
    meta = {"root": root, "n_images": len(imgs), "n_boxes": sum(per_class.values()), "per_class": per_class,
            "source": (root / "SOURCE.txt").read_text(encoding="utf-8").strip() if (root / "SOURCE.txt").is_file() else None}
    if (root / "images.csv").is_file():
        rows = list(csv.DictReader(open(root / "images.csv", encoding="utf-8")))
        meta["n_neighbour"] = sum(_truthy(r.get("neighbour_of_a_test_frame")) for r in rows)
        meta["n_other"] = sum(bool((r.get("other_objects_not_labelled") or "").strip()) for r in rows)
    return info, meta


def bench_models(results, names):
    runs, _, _ = aggregate.load([results])
    by_stem = {f"{r.get('run_name') or r['model']}_seed{r.get('seed')}": r for r in runs}
    out = []
    for stem in names:
        r = by_stem.get(stem)
        if r is None:
            print(f"[extra] {stem}: no run json in {results} -> skipped")
            continue
        w = _sibling(r["_src"], f"{stem}_best.pt")
        if w is None:
            print(f"[extra] {stem}: no {stem}_best.pt next to {r['_src']} -> skipped")
            continue
        src = r["_src"]
        if "!" in src:
            zpath, member = src.split("!", 1)
            src = f"{zpath}!{(Path(member).parent / f'{stem}_best.pt').as_posix()}"
        else:
            src = str(Path(src).with_name(f"{stem}_best.pt"))
        test = r.get("test") or {}
        out.append({"label": stem, "weights_bytes": w, "uw": (r.get("preproc") or "none") == "uw",
                    "uw_params": ((r.get("preproc_report") or {}).get("params")), "src": _rel(src),
                    "protocol": "benchmark", "ref_test": test.get("map"), "ref_eval": "ours",
                    "ref_pc": {k: v.get("ap") for k, v in (test.get("per_class") or {}).items()}})
    return out


def extra_models(specs):
    out = []
    for spec in specs:
        label, _, path = spec.partition("=")
        uw = path.endswith(":uw")
        path = path[:-3] if uw else path
        ref, ref_pc = None, {}
        if "!" in path:
            zpath, member = path.split("!", 1)
            with zipfile.ZipFile(zpath) as z:
                names = set(z.namelist())
                if member not in names:
                    print(f"[extra] {label}: {member} not in {zpath} -> skipped")
                    continue
                w = z.read(member)
                js = member[: -len("_best.pt")] + ".json" if member.endswith("_best.pt") else None
                if js in names:
                    test = (json.loads(z.read(js)).get("results") or {}).get("test") or {}
                    ref, ref_pc = test.get("mAP50_95"), test.get("ap50_95") or {}
            src = f"{zpath}!{member}"
        else:
            w, src = Path(path).read_bytes(), path
        out.append({"label": label.strip(), "weights_bytes": w, "uw": uw, "uw_params": None, "src": _rel(src),
                    "protocol": "notebook 04" if "notebook04" in src else "other", "ref_test": ref,
                    "ref_eval": "Ultralytics" if ref is not None else None, "ref_pc": ref_pc})
    return out


def score(models, info, device, work):
    from runners.ultralytics_runner import predict_coco
    from common import underwater as uw
    yolo_to_coco(info, work / "gt", splits=("test",))
    gt = work / "gt" / "test" / COCO_JSON
    img_dir = info.splits["test"]["images"]
    uw_dir = None
    for m in models:
        wpath = work / f"{m['label'].replace(' ', '_')}_best.pt"
        wpath.write_bytes(m.pop("weights_bytes"))
        d = img_dir
        if m["uw"]:
            p = {k: v for k, v in (m["uw_params"] or uw.PARAMS).items() if k in uw.PARAMS}
            if p != {k: uw.PARAMS[k] for k in p}:
                print(f"[extra] WARNING {m['label']}: the run used UW-Enh params {p}, this code has {uw.PARAMS}")
            if uw_dir is None:
                uw_dir = work / "test_uw"
                uw.correct_dir(img_dir, uw_dir)
            d = uw_dir
        preds = predict_coco(wpath, d, device=device, half=device != "cpu")
        r = coco_eval.evaluate(gt, preds, class_names=info.names, verbose=False)
        m.update(map=r["map"], map50=r["map50"], recall=r["recall"], n_pred=len(preds), per_class=r["per_class"],
                 unmatched=r.get("unmatched_images", 0))
        print(f"[extra] {m['label']:18s} mAP50-95 {r['map']:.4f}  mAP50 {r['map50']:.4f}  AR@100 {r['recall']:.4f}  "
              f"({len(preds)} boxes{', UW-Enh' if m['uw'] else ''})", flush=True)
    return models


def _f(v, d=3):
    return "-" if v is None else f"{v:.{d}f}"


def write(models, meta, info, name, out, device):
    present = [n for n in info.names if meta["per_class"].get(n)]
    absent = [n for n in info.names if not meta["per_class"].get(n)]
    n = meta["n_images"]
    lines = [f"# Extra test set: {meta['root'].name}", ""]
    if meta["source"]:
        lines += [f"Source: {meta['source']}", ""]
    lines += [f"**{n} images, {meta['n_boxes']} boxes, {len(present)} of the {len(info.names)} classes** "
              f"({', '.join(f'{c} {meta['per_class'][c]}' for c in present)}). No box of: {', '.join(absent) or '-'}.", "",
              f"| Model | Protocol | UW-Enh | mAP50-95 | mAP50 | Recall (AR@100) | Boxes predicted | Official test mAP50-95 "
              f"(ref.) | Official test, same {len(present)} classes (ref.) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        tag = " (Ultralytics evaluator)" if m["ref_eval"] == "Ultralytics" else ""
        ref = "-" if m["ref_test"] is None else f"{m['ref_test']:.3f}{tag}"
        pc = [m["ref_pc"][c] for c in present if (m.get("ref_pc") or {}).get(c) is not None]
        m["ref_same"] = sum(pc) / len(pc) if len(pc) == len(present) else None
        same = "-" if m["ref_same"] is None else f"{m['ref_same']:.3f}{tag}"
        lines.append(f"| {m['label']} | {m['protocol']} | {'yes' if m['uw'] else 'no'} | {_f(m['map'])} | {_f(m['map50'])} | "
                     f"{_f(m['recall'])} | {m['n_pred']} | {ref} | {same} |")
    lines += ["", "Per-class AP50-95 (classes with at least one box):", "",
              "| Model | " + " | ".join(f"{c} ({meta['per_class'][c]})" for c in present) + " |",
              "|---|" + "---|" * len(present)]
    for m in models:
        lines.append(f"| {m['label']} | " + " | ".join(_f(m["per_class"][c]["ap"], 2) for c in present) + " |")
    lines += ["", "## Caveats", "",
              f"- **{n} images only.** One image can move mAP by several points, so differences of a few points between "
              "models are not significant. Use this set as a sanity check of generalisation, not as a ranking."]
    if meta.get("n_neighbour"):
        lines.append(f"- **{meta['n_neighbour']} of the {n} images are neighbours of an official test frame** (same video "
                     "or sequence, never used in training). This set is therefore not fully independent of the test split.")
    if meta.get("n_other"):
        lines.append(f"- {meta['n_other']} images also show objects outside our 12 classes that are not labelled. A "
                     "detection on one of them counts as a false positive.")
    if absent:
        lines.append(f"- mAP averages over the {len(present)} classes present: pycocotools leaves {', '.join(absent)} "
                     "out of the mean, so false positives of those classes cost nothing here.")
        refm = next((m for m in models if m["protocol"] == "benchmark" and all(c in (m.get("ref_pc") or {}) for c in absent)), None)
        if refm:
            aps = ", ".join(f"{c} {refm['ref_pc'][c]:.2f}" for c in absent)
            lines.append(f"- Part of the gap to the official test score comes from the class mix: on the official test, "
                         f"{refm['label']} scores {aps} AP50-95 on the classes missing here. The last column restricts "
                         "the official test score to the classes present here, which is the fairer reference.")
    if any(m["protocol"] == "notebook 04" for m in models):
        lines.append("- The notebook 04 models were trained under their own protocol (25 epochs, 50 for final_long), "
                     "but they are scored here with exactly the same settings and evaluator as the benchmark runs. Their "
                     "reference test score comes from the Ultralytics evaluator and is not directly comparable.")
    lines += ["", "## Protocol", "",
              f"- Set: `{_rel(meta['root'])}` (test/images + test/labels, YOLO format).",
              "- Predictions as in the benchmark: Ultralytics, imgsz 640, conf 0.001, iou 0.7, max_det 300, "
              f"FP16 (device {device}). Scored with `common/coco_eval.py` (pycocotools, AR@100), classes matched by name.",
              "- UW-Enh runs (preproc `uw` in their json) get `common/underwater.py` correct() on the images first, as in "
              "training and on the board.",
              "- Weights: " + "; ".join(f"{m['label']} `{m['src']}`" for m in models) + ".",
              f"- Generated {time.strftime('%Y-%m-%d %H:%M')} by `benchmark/eval_extra.py`."]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "protocol", "uw_enh", "map", "map50", "recall", "n_pred", "ref_test_map",
                    "ref_test_map_same_classes", "ref_evaluator", "n_images", "n_boxes", *[f"ap_{c}" for c in present], "source"])
        for m in models:
            w.writerow([m["label"], m["protocol"], m["uw"], m["map"], m["map50"], m["recall"], m["n_pred"], m["ref_test"],
                        None if m["ref_same"] is None else round(m["ref_same"], 5), m["ref_eval"], n, meta["n_boxes"],
                        *[m["per_class"][c]["ap"] for c in present], m["src"]])
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE.parent / "data" / "seaclear_unseen"), help="extra set root (searched)")
    ap.add_argument("--name", default="seaclear_unseen", help="output file name (results/summary/<name>.md)")
    ap.add_argument("--results", default=str(HERE / "results"), help="result zips / folders of the benchmark runs")
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS, help="benchmark runs <run>_seed<k>")
    ap.add_argument("--weights", nargs="*", default=DEFAULT_WEIGHTS, help='"LABEL=file.pt" or "LABEL=a.zip!member.pt[:uw]"')
    ap.add_argument("--out", default=str(HERE / "results" / "summary"))
    ap.add_argument("--device", default=None, help="0 or cpu (default: GPU if available)")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    import torch
    device = a.device or ("0" if torch.cuda.is_available() else "cpu")
    info, meta = load_set(a.data)
    print(f"[extra] {meta['root']}: {meta['n_images']} images, {meta['n_boxes']} boxes, device {device}")
    models = bench_models(a.results, a.runs) + extra_models(a.weights)
    if not models:
        raise SystemExit("no model to score")
    with tempfile.TemporaryDirectory() as tmp:
        score(models, info, device, Path(tmp))
    print("\n" + write(models, meta, info, a.name, Path(a.out), device))
    print("wrote", Path(a.out) / f"{a.name}.md", Path(a.out) / f"{a.name}.csv")


if __name__ == "__main__":
    main()
