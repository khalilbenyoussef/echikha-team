"""Robustness to degradations (P3): yolo26n A0 (base) / A1 (UW-Enh) / A2 (UW-Aug) on degraded val and test images.

    .venv/Scripts/python underwater/benchmark/robustness.py                      # zips in results/, GPU 0
    .venv/Scripts/python underwater/benchmark/robustness.py --splits test --conditions clean jpeg20

Weights: <run>_best.pt from the result zips in results/ (A0 yolo26n_seed0, A1 yolo26n_A1_seed0, A2 yolo26n_A2_seed0);
a run whose json says preproc "uw" (A1) gets common/underwater.py correct() AFTER the degradation, as on the board.
Images: val and test of UW-prepared, labels unchanged (every condition keeps the image size).
Conditions (fixed seed per image):
  clean     the original images
  water     IN-FAMILY: common/uw_aug.degrade() with fixed mid parameters (WATER below); A2 trained on this family
  jpeg20    HELD-OUT: JPEG quality 20
  noise10   HELD-OUT: Gaussian noise, sigma 10/255
  lowres    HELD-OUT: downscale x0.4 (area) then upscale back (bilinear)
  mix       HELD-OUT: gamma 1.4 + colour drift x(0.7, 0.95, 0.9) + (0, 0.05, 0.06) (RGB order), box blur 5, JPEG 30
Predictions: runners/ultralytics_runner.predict_coco (imgsz 640, conf 0.001, iou 0.7, max_det 300, FP16 on GPU, as in
the benchmark), scored with common/coco_eval.py on the 640-px labels (mAP50-95, mAP50).
Degraded copies are lossless PNG in an ignored temp folder (--tmp), deleted after each condition; the folder is removed
at the end. Outputs (--out, default results/summary/): robustness.md / .csv / .png.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from common import coco_eval, uw_aug  # noqa: E402
from common import underwater as uw  # noqa: E402
from common.dataset import COCO_JSON, DatasetInfo, find_dataset, list_images, yolo_to_coco  # noqa: E402

MODELS = {"A0": "yolo26n_seed0", "A1": "yolo26n_A1_seed0", "A2": "yolo26n_A2_seed0"}
LABELS = {"A0": "A0 base", "A1": "A1 UW-Enh", "A2": "A2 UW-Aug"}
SPLITS = {"val": "valid", "test": "test"}
FLOOR_GB = 4.0  # never let C: drop below this (the Windows paging file grows during runs)
PNG_MB = 0.75   # upper estimate of one 640x360 lossless PNG
MARKER = ".robustness_tmp"  # the temp folder is only ever deleted when it carries this marker

# mid point of every UW-Aug range (uw_aug.random_degrade_params): Jerlov 1C = weighted median of the water types,
# depth 0.5-6 m, veil = mean of the green and blue branch mid points, gradient 0-0.6, light 0.6-1.1, snow median
WATER = dict(depth=3.25, beta_bgr=tuple(float(-np.log(n)) for n in uw_aug.JERLOV["1C"]), veil_bgr=(0.525, 0.50, 0.055),
             gradient=0.3, light=0.85, snow=40)


def _jpeg(img, q):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _water(img, rng, nprng):
    return uw_aug.degrade(img, rng=rng, **WATER)


def _noise(img, rng, nprng):
    return np.clip(img.astype(np.float32) + nprng.normal(0.0, 10.0, img.shape), 0, 255).round().astype(np.uint8)


def _lowres(img, rng, nprng):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, round(w * 0.4)), max(1, round(h * 0.4))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _mix(img, rng, nprng):
    f = (img.astype(np.float32) / 255.0) ** 1.4
    f = f * np.float32([0.9, 0.95, 0.7]) + np.float32([0.06, 0.05, 0.0])  # BGR order of RGB x(0.7,0.95,0.9)+(0,.05,.06)
    out = cv2.blur((np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8), (5, 5))
    return _jpeg(out, 30)


CONDITIONS = {  # name: (type, function, description)
    "clean": ("clean", None, "original images"),
    "water": ("in-family", _water, "uw_aug.degrade, Jerlov 1C, range 3.25 m, veil BGR (0.525, 0.50, 0.055), gradient 0.3, "
                                   "light 0.85, marine snow 40"),
    "jpeg20": ("held-out", lambda img, rng, nprng: _jpeg(img, 20), "JPEG quality 20"),
    "noise10": ("held-out", _noise, "Gaussian noise sigma 10/255"),
    "lowres": ("held-out", _lowres, "downscale x0.4 (area) then upscale (bilinear)"),
    "mix": ("held-out", _mix, "gamma 1.4 + colour drift x(0.7,0.95,0.9)+(0,0.05,0.06) RGB, box blur 5, JPEG 30"),
}
PRETTY = {"clean": "clean", "water": "water", "jpeg20": "JPEG q20", "noise10": "noise σ10", "lowres": "low-res x0.4",
          "mix": "mix", "mean_held_out": "mean held-out"}


def free_gb(path):
    return shutil.disk_usage(path).free / 1024 ** 3


def check_disk(path, need_gb):
    free = free_gb(path)
    if free - need_gb < FLOOR_GB:
        raise SystemExit(f"[robustness] stop: {free:.1f} GB free, this step needs ~{need_gb:.1f} GB, floor {FLOOR_GB} GB")
    return free


def find_runs(results_dir, work):
    """{config: (weights path, run json)} from the result zips (first zip that holds the run)."""
    found = {}
    for z in sorted(Path(results_dir).rglob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
            for cfg, stem in MODELS.items():
                if cfg in found:
                    continue
                pt = next((n for n in names if n.endswith(f"/{stem}_best.pt")), None)
                js = next((n for n in names if n.endswith(f"/{stem}.json")), None)
                if pt and js:
                    dst = work / "weights" / f"{stem}_best.pt"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(zf.read(pt))
                    found[cfg] = (dst, json.loads(zf.read(js)), f"{z.name}!{pt}")
    missing = [c for c in MODELS if c not in found]
    if missing:
        raise SystemExit(f"[robustness] no best.pt + json in the zips of {results_dir} for {missing}")
    return found


def generate(src_dir, dst_dir, cond, fn, seed, workers=8):
    files = list_images(src_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    def one(p):
        s = zlib.crc32(f"{seed}:{cond}:{p.name}".encode())
        uw.imwrite(dst_dir / f"{p.stem}.png", fn(uw.imread(p), random.Random(s), np.random.default_rng(s)))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, files))
    return len(files)


def run(a):
    from runners.ultralytics_runner import predict_coco
    import torch

    device = a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu"
    root = find_dataset(a.data, search_roots=())
    info = DatasetInfo(root)
    names = info.names
    tmp = Path(a.tmp)
    if tmp.exists() and any(tmp.iterdir()):
        if not (tmp / MARKER).is_file():
            raise SystemExit(f"[robustness] {tmp} exists and is not this script's temp folder: not touching it")
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / MARKER).write_text("temp folder of robustness.py, safe to delete\n", encoding="utf-8")
    res, meta = {}, {"device": device, "seed": a.seed, "started": time.strftime("%Y-%m-%d %H:%M")}
    try:
        print(f"[robustness] {free_gb(tmp):.1f} GB free on the temp drive (floor {FLOOR_GB} GB), device {device}")
        runs = find_runs(a.results, tmp)
        meta["runs"] = {c: {"src": src, "preproc": js.get("preproc") or "none", "val": js["val"]["map"],
                            "test": js["test"]["map"]} for c, (_, js, src) in runs.items()}
        yolo_to_coco(info, tmp / "gt", splits=tuple(SPLITS[s] for s in a.splits))
        gt = {s: tmp / "gt" / SPLITS[s] / COCO_JSON for s in a.splits}
        for cond in a.conditions:
            ctype, fn, _ = CONDITIONS[cond]
            for split in a.splits:
                t0 = time.time()
                src = info.splits[SPLITS[split]]["images"]
                n = len(list_images(src))
                n_uw = sum((runs[c][1].get("preproc") or "none") == "uw" for c in MODELS)
                check_disk(tmp, n * PNG_MB * ((cond != "clean") + n_uw) / 1024)
                img_dir = src if fn is None else tmp / cond / split
                if fn is not None:
                    generate(src, img_dir, cond, fn, a.seed)
                for cfg, (w, js, _) in runs.items():
                    d = img_dir
                    if (js.get("preproc") or "none") == "uw":  # correction after the degradation, as on the board
                        d = tmp / f"{cond}_uw" / split
                        uw.correct_dir(img_dir, d)
                    preds = predict_coco(w, d, device=device, half=device != "cpu")
                    r = coco_eval.evaluate(gt[split], preds, class_names=names, verbose=False)
                    res[(cond, split, cfg)] = {"map": r["map"], "map50": r["map50"], "n_pred": len(preds),
                                               "unmatched": r.get("unmatched_images", 0)}
                    print(f"[robustness] {cond:8s} {split:4s} {cfg}: mAP50-95 {r['map']:.4f} mAP50 {r['map50']:.4f} "
                          f"({len(preds)} boxes, {r.get('unmatched_images', 0)} unmatched)", flush=True)
                for d in (tmp / cond / split, tmp / f"{cond}_uw" / split):
                    shutil.rmtree(d, ignore_errors=True)
                print(f"[robustness] {cond} {split}: {n} images, {time.time() - t0:.0f} s, {free_gb(tmp):.1f} GB free",
                      flush=True)
    finally:
        if not a.keep_tmp:
            shutil.rmtree(tmp, ignore_errors=True)
            print(f"[robustness] temp folder removed: {tmp}")
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M")
    return res, meta


# ---------------------------------------------------------------------------------------------- output
def _mean_held_out(res, conds, split, cfg):
    v = [res[(c, split, cfg)]["map"] for c in conds if CONDITIONS[c][0] == "held-out" and (c, split, cfg) in res]
    return sum(v) / len(v) if v else None


def table_rows(res, conds, splits):
    rows = []
    for c in conds + ["mean_held_out"]:
        row = {"condition": c, "type": CONDITIONS[c][0] if c in CONDITIONS else "held-out (mean)"}
        for s in splits:
            for cfg in MODELS:
                row[f"{s}_{cfg}"] = (_mean_held_out(res, conds, s, cfg) if c == "mean_held_out"
                                     else (res.get((c, s, cfg)) or {}).get("map"))
        if c == "mean_held_out" and row[f"{splits[0]}_A0"] is None:
            continue
        for s in splits:
            for cfg in MODELS:
                v, a0 = row[f"{s}_{cfg}"], row[f"{s}_A0"]
                if cfg != "A0":
                    row[f"{s}_d{cfg}_vs_A0_pts"] = None if v is None or a0 is None else round((v - a0) * 100, 2)
                clean = (res.get(("clean", s, cfg)) or {}).get("map")
                row[f"{s}_drop_{cfg}_vs_clean_pts"] = (None if v is None or clean is None or c == "clean"
                                                       else round((v - clean) * 100, 2))
        rows.append(row)
    return rows


def _c(v, d=None):
    if v is None:
        return "-"
    return f"{v:.3f}" if d is None else f"{v:.3f} ({d:+.1f})"


def write_md(rows, res, meta, splits, out):
    head = ["Condition", "Type"] + [f"{s} {LABELS[c]}" for s in splits for c in MODELS]
    lines = ["# Robustness to degradations (P3): yolo26n A0 / A1 / A2", "",
             "mAP50-95 per condition; in brackets: config minus A0 on the same images, in mAP points (x100). "
             "Last row: mean over the held-out conditions.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [f"**{PRETTY[r['condition']]}**" if r["condition"] == "mean_held_out" else PRETTY[r["condition"]], r["type"]]
        for s in splits:
            for cfg in MODELS:
                cells.append(_c(r[f"{s}_{cfg}"], None if cfg == "A0" else r.get(f"{s}_d{cfg}_vs_A0_pts")))
        lines.append("| " + " | ".join(cells) + " |")
    head2 = ["Condition", "Type"] + [f"{s} {c}" for s in splits for c in MODELS]
    lines += ["", "## Drop vs each model's own clean score (mAP points)", "",
              "| " + " | ".join(head2) + " |", "|" + "---|" * len(head2)]
    for r in rows:
        if r["condition"] == "clean":
            continue
        cells = [PRETTY[r["condition"]], r["type"]]
        cells += [f"{r[f'{s}_drop_{c}_vs_clean_pts']:+.1f}" if r[f"{s}_drop_{c}_vs_clean_pts"] is not None else "-"
                  for s in splits for c in MODELS]
        lines.append("| " + " | ".join(cells) + " |")
    diffs = [abs((res[("clean", s, c)]["map"] - meta["runs"][c][s]) * 100) for s in splits for c in MODELS
             if ("clean", s, c) in res]
    lines += ["", "## Protocol", "",
              f"- Models: yolo26n seed 0, best.pt from the result zips: "
              + "; ".join(f"{c} `{meta['runs'][c]['src']}` (preproc {meta['runs'][c]['preproc']})" for c in MODELS) + ".",
              "- A1 (UW-Enh) gets `common/underwater.py` correct() after the degradation, as on the board (clean: the "
              "same JPEG q95 corrected copies as in the benchmark; degraded: lossless).",
              f"- Images: UW-prepared val (1057) and test (532), labels unchanged; degraded copies as lossless PNG, "
              f"fixed seed {meta['seed']} per image, deleted after the run.",
              "- Predictions as in the benchmark: Ultralytics, imgsz 640, conf 0.001, iou 0.7, max_det 300, FP16 "
              f"({meta['device']}); scored with `common/coco_eval.py` (pycocotools) on the 640-px labels.",
              "- Conditions: " + "; ".join(f"**{PRETTY[c]}** ({CONDITIONS[c][0]}): {CONDITIONS[c][2]}"
                                           for c in CONDITIONS) + ".",
              "- In-family = inside UW-Aug's degradation family (A2 trained on it); held-out = not part of UW-Aug.",
              (f"- Sanity check: the clean scores reproduce the Kaggle run jsons within {max(diffs):.2f} mAP points."
               if diffs else ""),
              f"- Run {meta['started']} - {meta['finished']}, laptop GPU (RTX 3050). Single seed per model: differences "
              "of about 1 point are within run-to-run noise."]
    (out / "robustness.md").write_text("\n".join(l for l in lines if l is not None) + "\n", encoding="utf-8")
    return "\n".join(lines)


def write_csv(rows, out):
    with open(out / "robustness.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_png(rows, splits, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    text, grid, band = "#333333", "#e6e6e6", "#f4f4f4"
    colors = {"A0": "#257de0", "A1": "#f47230", "A2": "#00b894"}  # categorical slots 1-3 (validated all-pairs)
    markers = {"A0": "o", "A1": "s", "A2": "D"}
    dodge = {"A0": 0.22, "A1": 0.0, "A2": -0.22}  # legend order top to bottom
    rows = list(rows)
    n = len(rows)
    ys = {r["condition"]: n - 1 - i - (0.5 if r["condition"] == "mean_held_out" else 0) for i, r in enumerate(rows)}
    fig, axes = plt.subplots(1, len(splits), figsize=(4.6 * len(splits) + 1.6, 0.52 * n + 1.6), dpi=150, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, splits):
        for r in rows:
            if r["type"].startswith("held-out"):
                ax.axhspan(ys[r["condition"]] - 0.45, ys[r["condition"]] + 0.45, color=band, zorder=0, lw=0)
        for cfg in MODELS:
            pts = [(r[f"{s}_{cfg}"], ys[r["condition"]] + dodge[cfg]) for r in rows if r[f"{s}_{cfg}"] is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls="none", marker=markers[cfg], ms=8, color=colors[cfg],
                    mec="white", mew=1.5, zorder=3, label=LABELS[cfg])
        top = rows[0]
        if ax is axes[0]:
            for cfg in MODELS:
                v = top[f"{s}_{cfg}"]
                if v is not None:
                    ax.annotate(LABELS[cfg], (v, ys[top["condition"]] + dodge[cfg]), xytext=(-9, 0), ha="right",
                                textcoords="offset points", va="center", fontsize=7.5, color=text)
        ax.axhline(ys["mean_held_out"] + 0.75 if "mean_held_out" in ys else -1, color="#bbbbbb", lw=0.8, zorder=1)
        ax.set_title(f"{s} ({'1,057' if s == 'val' else '532'} images)", fontsize=10, color=text, loc="left")
        ax.grid(axis="x", color=grid, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#999999")
        ax.tick_params(colors=text, labelsize=8, length=0)
        ax.set_xlabel("mAP50-95", fontsize=9, color=text)
    yl = [f"{PRETTY[r['condition']]}  ({r['type']})" if r["type"] in ("in-family", "held-out")
          else PRETTY[r["condition"]] for r in rows]
    axes[0].set_yticks([ys[r["condition"]] for r in rows])
    axes[0].set_yticklabels(yl)
    axes[0].set_ylim(min(ys.values()) - 0.7, max(ys.values()) + 0.7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Robustness to degradations: yolo26n, mAP50-95 per condition", x=0.01, ha="left", fontsize=11,
                 color=text)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "robustness.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE / "results"), help="folder with the result zips")
    ap.add_argument("--data", default=str(HERE.parent / "data" / "raw"), help="dataset root (UW-prepared, searched)")
    ap.add_argument("--tmp", default=str(HERE.parent / "data" / "robustness_tmp"), help="ignored temp folder")
    ap.add_argument("--out", default=str(HERE / "results" / "summary"))
    ap.add_argument("--device", default="0", help="0 or cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    ap.add_argument("--keep-tmp", action="store_true", help="keep the degraded copies (debug)")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if "clean" not in a.conditions:
        a.conditions = ["clean"] + a.conditions  # deltas and drops need the clean score
    res, meta = run(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = table_rows(res, a.conditions, a.splits)
    print("\n" + write_md(rows, res, meta, a.splits, out))
    write_csv(rows, out)
    write_png(rows, a.splits, out)
    print("wrote", out / "robustness.md", out / "robustness.csv", out / "robustness.png")


if __name__ == "__main__":
    main()
