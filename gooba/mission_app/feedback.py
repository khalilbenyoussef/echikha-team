"""Human-verified continual learning: what the operator checked becomes training data, under four rules.

This is not RLHF (preference ranking for language models). It is fine-tuning on human-verified boxes:
 1. only boxes a person judged are labels; the model's own unverified boxes never are (pseudo labels drift:
    arXiv 2207.08185, 2106.00168);
 2. a frame is used only if a person also said no object is missing (an unlabelled object would be taught as background);
 3. the original training set is mixed back in, against forgetting (arXiv 2306.03534);
 4. frames from the test or validation sets are never exported, and a retrained model replaces the current one only if it
    beats it on the frozen clean validation set by a margin (our choice: the seed spread we measured). A person launches it.

  python feedback.py gate --current 0.6030 --candidate 0.6120
"""
import argparse
import json
import shutil
from pathlib import Path

MARGIN = 0.0054          # mAP50-95; the spread between seeds measured on this project (our choice of threshold)


def usable_frames(db):
    """Frames a person has fully checked. db: sqlite connection with row factory."""
    out = []
    for f in db.execute("select * from frames where verdict='complete' order by id").fetchall():
        dets = db.execute("select * from detections where frame_id=?", (f["id"],)).fetchall()
        if all(d["status"] in ("confirmed", "dismissed") for d in dets):
            out.append((f, [d for d in dets if d["status"] == "confirmed"]))
    return out


def export(db, frames_dir, out, classes, new_footage):
    """Write YOLO images and labels. Returns a summary; writes nothing when the frames are evaluation images."""
    usable = usable_frames(db)
    if not new_footage:
        return {"checked_frames": len(usable), "exported": 0, "folder": None,
                "reason": "These frames are test images. They are never used for training."}
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir()
    for f, boxes in usable:
        width, height = f["width"], f["height"]
        shutil.copy(Path(frames_dir) / f["raw"], out / "images" / f"fb_{f['id']}.jpg")
        lines = ["{} {:.6f} {:.6f} {:.6f} {:.6f}".format(classes.index(d["cls"]), (d["x1"] + d["x2"]) / 2 / width,
                 (d["y1"] + d["y2"]) / 2 / height, (d["x2"] - d["x1"]) / width, (d["y2"] - d["y1"]) / height) for d in boxes]
        (out / "labels" / f"fb_{f['id']}.txt").write_text("".join(line + "\n" for line in lines))
    (out / "feedback.yaml").write_text(
        "# Replace the first path with the original balanced training images before training (replay).\n"
        "train:\n  - ORIGINAL_BALANCED_TRAIN/images\n  - {}\nval: FROZEN_CLEAN_VAL/images\nnames: {}\n".format(
            (out / "images").as_posix(), json.dumps(classes)))
    return {"checked_frames": len(usable), "exported": len(usable), "folder": str(out), "reason": None}


def promote(current, candidate, margin=MARGIN):
    gain = candidate - current
    if gain >= margin:
        return True, f"replace: +{gain:.4f} on clean validation, at least the margin {margin}"
    return False, f"keep the current model: {gain:+.4f} is below the margin {margin}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    gate = sub.add_parser("gate")
    gate.add_argument("--current", type=float, required=True)
    gate.add_argument("--candidate", type=float, required=True)
    a = ap.parse_args()
    print(promote(a.current, a.candidate)[1])
