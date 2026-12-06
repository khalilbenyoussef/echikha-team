"""On the PC: score predictions written by board_bench.py --predict, so FP32 and FP16 are judged the same way.

  python score.py predictions_a.json predictions_b.json --labels test/labels --images test/images
"""
import argparse, json
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics.utils.metrics import ap_per_class

IOUS = np.linspace(0.5, 0.95, 10)


def truth(label, w, h):
    boxes = []
    for line in label.read_text().splitlines() if label.exists() else []:
        v = line.split()
        c, xy = int(v[0]), np.array(v[1:], float)
        if len(xy) == 4:                                   # box: centre and size
            cx, cy, bw, bh = xy
            box = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
        else:                                              # polygon
            box = [xy[0::2].min(), xy[1::2].min(), xy[0::2].max(), xy[1::2].max()]
        boxes.append([c, box[0] * w, box[1] * h, box[2] * w, box[3] * h])
    return np.array(boxes, float).reshape(-1, 5)


def overlap(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def score(preds, labels, sizes):
    tp, conf, pcls, tcls = [], [], [], []
    for name, found in preds.items():
        gt = truth(labels / (name + ".txt"), *sizes[name])
        det = np.array(sorted(found, key=lambda d: -d[1]), float).reshape(-1, 6)
        hit = np.zeros((len(det), len(IOUS)), bool)
        if len(det) and len(gt):
            m = overlap(det[:, 2:6], gt[:, 1:5]) * (det[:, 0][:, None] == gt[:, 0][None])
            for t, thr in enumerate(IOUS):
                used = np.zeros(len(gt), bool)
                for i in range(len(det)):                  # best scores claim their best free object first
                    free = np.where(used, 0, m[i])
                    j = int(free.argmax())
                    if free[j] >= thr:
                        used[j] = hit[i, t] = True
        tp.append(hit); conf.append(det[:, 1]); pcls.append(det[:, 0]); tcls.append(gt[:, 0])
    out = ap_per_class(np.concatenate(tp), np.concatenate(conf), np.concatenate(pcls), np.concatenate(tcls))
    p, r, ap = out[2], out[3], out[5]
    return {"mAP50-95": float(ap.mean()), "mAP50": float(ap[:, 0].mean()), "recall": float(r.mean()),
            "precision": float(p.mean()), "images": len(preds)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", nargs="+")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images", required=True)
    a = ap.parse_args()
    sizes = {p.stem: Image.open(p).size for p in Path(a.images).glob("*.jpg")}
    results = []
    for f in a.predictions:
        d = json.loads(Path(f).read_text())
        r = score(d["predictions"], Path(a.labels), sizes)
        results.append(r)
        print(f"{Path(f).name} [{d['engine']}]: " + ", ".join(f"{k} {v:.4f}" if k != "images" else f"{k} {v}" for k, v in r.items()))
    if len(results) == 2:
        print(f"mAP50-95 loss, second against first: {100 * (results[0]['mAP50-95'] - results[1]['mAP50-95']):+.2f} points")


if __name__ == "__main__":
    main()
