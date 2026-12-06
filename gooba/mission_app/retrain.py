"""Fine-tune the detector on what the operator verified, then let the gate decide. A person launches this.

    python retrain.py --weights best.pt --train-dir TRAIN_BALANCED --val-dir VAL_CLEAN --device 0

  --feedback   the folder written by "Export training set" (default data/feedback_set: images/, labels/, feedback.yaml)
  --train-dir  the ORIGINAL balanced training set (folder with images/ and labels/); repeatable. It is mixed back in (replay).
  --val-dir    the frozen clean validation set (folder with images/ and labels/). Never changes between runs.

Steps, each one a rule from feedback.py:
 1. refuse if there are too few verified frames, or if any of them is also a validation image (identical file);
 2. mix: all original training images + the verified frames repeated so they are about 15% of an epoch (replay against forgetting);
 3. fine-tune from the current weights, backbone frozen, small learning rate (plain SGD, because "auto" would ignore it);
 4. score the current and the candidate weights on the frozen clean validation set, with the same code, in this run;
 5. feedback.promote(): the candidate is kept only if it beats the current model by the margin. Nothing is replaced
    automatically: the report says what to change, and a person does it.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import feedback

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def pairs(folder):
    """[(image, label_or_None)] of a YOLO folder (images/ and labels/ side by side)."""
    folder = Path(folder)
    out = []
    for p in sorted((folder / "images").iterdir()):
        if p.suffix.lower() in IMG_EXT:
            lab = folder / "labels" / (p.stem + ".txt")
            out.append((p, lab if lab.exists() else None))
    return out


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def put(src, dst):
    try:
        os.symlink(Path(src).resolve(), dst)
    except OSError:
        shutil.copy(src, dst)


def build_mixed(train_dirs, feedback_dir, val_dir, work, share=0.15, max_repeat=5, min_frames=30):
    """Write work/images and work/labels. Returns the counts. Raises if the feedback set cannot be trusted."""
    fb = pairs(feedback_dir)
    if len(fb) < min_frames:
        raise SystemExit(f"only {len(fb)} verified frames; at least {min_frames} are needed (small sets only add noise)")
    val_hashes = {md5(p) for p, _ in pairs(val_dir)}
    clash = [p.name for p, _ in fb if md5(p) in val_hashes]
    if clash:
        raise SystemExit(f"{len(clash)} verified frames are identical to validation images ({clash[:3]}...): "
                         "they would make the validation score meaningless. Remove them.")
    original = [x for d in train_dirs for x in pairs(d)]
    if not original:
        raise SystemExit("the original training set is empty: replay is mandatory (it prevents forgetting)")
    work = Path(work)
    if work.exists():
        shutil.rmtree(work)
    (work / "images").mkdir(parents=True)
    (work / "labels").mkdir()
    for i, (img, lab) in enumerate(original):
        put(img, work / "images" / f"o{i:06d}{img.suffix.lower()}")
        (work / "labels" / f"o{i:06d}.txt").write_text(lab.read_text() if lab else "")
    repeat = max(1, min(max_repeat, round(share / (1 - share) * len(original) / len(fb))))
    for i, (img, lab) in enumerate(fb):
        for k in range(repeat):
            put(img, work / "images" / f"f{i:06d}_{k}{img.suffix.lower()}")
            (work / "labels" / f"f{i:06d}_{k}.txt").write_text(lab.read_text() if lab else "")
    n_fb = len(fb) * repeat
    return {"original_images": len(original), "feedback_frames": len(fb), "feedback_repeat": repeat,
            "feedback_share": round(n_fb / (n_fb + len(original)), 3)}


def yaml_for(path, train, val, names):
    import yaml
    yaml.safe_dump({"train": str(Path(train) / "images"), "val": str(Path(val) / "images"), "names": names}, open(path, "w"))
    return path


def score(weights, data, args, tag):
    from ultralytics import YOLO
    r = YOLO(str(weights)).val(data=str(data), imgsz=args.imgsz, device=args.device, workers=0 if args.device == "cpu" else 4,
                               plots=False, verbose=False, project=str(Path(args.out) / "eval"), name=tag, exist_ok=True)
    return {"mAP50-95": float(r.box.map), "per_class": {int(c): float(r.box.ap[i]) for i, c in enumerate(r.box.ap_class_index)}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="current model, .pt")
    ap.add_argument("--feedback", default="data/feedback_set")
    ap.add_argument("--train-dir", action="append", required=True)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--out", default="data/retrain")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--freeze", type=int, default=10, help="freeze the first N layers (10 = the backbone; 0 = none). Default 10: on our smoke test, training everything on a small set cost -0.26 mAP, freezing -0.02")
    ap.add_argument("--min-frames", type=int, default=30)
    a = ap.parse_args(argv)

    import yaml
    from ultralytics import YOLO
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = yaml.safe_load(open(Path(a.feedback) / "feedback.yaml"))["names"]
    mix = build_mixed(a.train_dir, a.feedback, a.val_dir, out / "mixed", min_frames=a.min_frames)
    print("mixed training set:", json.dumps(mix))
    data = yaml_for(out / "mixed.yaml", out / "mixed", a.val_dir, names)
    val_yml = yaml_for(out / "val.yaml", a.val_dir, a.val_dir, names)

    YOLO(a.weights).train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, seed=0, optimizer="SGD",
                          lr0=a.lr0, lrf=0.1, freeze=a.freeze or None, momentum=0.937, warmup_epochs=0, patience=a.epochs, plots=False,
                          workers=0 if a.device == "cpu" else 4, project=str(out), name="train", exist_ok=True)
    candidate = out / "train" / "weights" / "best.pt"
    current, new = score(a.weights, val_yml, a, "current"), score(candidate, val_yml, a, "candidate")
    ok, why = feedback.promote(current["mAP50-95"], new["mAP50-95"])
    worse = {names[c]: round(new["per_class"].get(c, 0) - v, 4) for c, v in current["per_class"].items()
             if new["per_class"].get(c, 0) - v < -0.03}
    report = {"mixed": mix, "epochs": a.epochs, "lr0": a.lr0, "freeze": a.freeze, "current_clean_val": current["mAP50-95"],
              "candidate_clean_val": new["mAP50-95"], "promote": ok, "decision": why, "classes_that_got_worse_by_over_0.03": worse,
              "candidate": str(candidate) if ok else None}
    if ok:
        shutil.copy(candidate, out / "candidate.pt")
        report["onnx"] = str(YOLO(str(candidate)).export(format="onnx", imgsz=a.imgsz, opset=12, device="cpu", simplify=True))
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print("\nNEXT:", ("set \"model\" in config.json to " + report["onnx"] + " and restart. Nothing was replaced automatically."
                      if ok else "keep the current model. The candidate is not better by the margin."))
    return report


if __name__ == "__main__":
    main()
