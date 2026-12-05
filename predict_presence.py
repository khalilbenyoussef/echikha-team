"""Image-level presence prediction from the litter detector: target = 1 if any detection > threshold.

Runs the exported ONNX model with onnxruntime only (no torch: light, same path as on the Jetson). Each image is cut
into TILE px slices (SAHI-style, with overlap) plus one letterboxed full-image pass; the image score is the highest
class confidence over all slices and anchors (= the best detection; NMS cannot change the maximum).
The threshold is tuned on the labelled CSV with F1, then applied to the test CSV -> submission in SampleSubmission format.

    .venv/Scripts/python predict_presence.py --onnx out/best.onnx --images "work/camairai/CAMAIRAI BOX READY" \
        --train data/Train.csv --sample data/SampleSubmission.csv --out out/submission.csv
"""
import argparse, csv
from pathlib import Path
import cv2, numpy as np, onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument("--onnx", required=True); ap.add_argument("--images", required=True)
ap.add_argument("--train", required=True); ap.add_argument("--sample", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--tile", type=int, default=640); ap.add_argument("--overlap", type=float, default=0.2)
a = ap.parse_args()

sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name

def starts(size, tile, overlap):
    if size <= tile: return [0]
    step = int(tile * (1 - overlap)); s = list(range(0, size - tile + 1, step))
    return s if s[-1] == size - tile else s + [size - tile]

def letterbox(im, size):
    h, w = im.shape[:2]; r = size / max(h, w)
    im = cv2.resize(im, (round(w * r), round(h * r)))
    out = np.full((size, size, 3), 114, np.uint8); out[:im.shape[0], :im.shape[1]] = im
    return out

def max_conf(crop):
    x = np.ascontiguousarray(crop[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    out = sess.run(None, {inp: x})[0]                 # (1, 4 + nc, anchors): boxes + sigmoid class scores
    if out.ndim == 3 and out.shape[-1] == 6:          # end-to-end export (1, 300, 6): conf in column 4
        return float(out[0, :, 4].max())
    return float(out[0, 4:].max())

def image_score(path):
    im = cv2.imread(str(path)); H, W = im.shape[:2]; T = a.tile
    crops = [letterbox(im[y:y + T, x:x + T], T) for y in starts(H, T, a.overlap) for x in starts(W, T, a.overlap)]
    return max([max_conf(c) for c in crops] + [max_conf(letterbox(im, T))])

def f1(y, p):
    tp = sum(1 for t, q in zip(y, p) if t and q); fp = sum(1 for t, q in zip(y, p) if not t and q); fn = sum(1 for t, q in zip(y, p) if t and not q)
    return 2 * tp / max(1, 2 * tp + fp + fn)

def auc(y, s):   # Mann-Whitney: probability that a positive scores higher than a negative
    pos = [v for t, v in zip(y, s) if t]; neg = [v for t, v in zip(y, s) if not t]
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / max(1, len(pos) * len(neg))

img_dir = Path(a.images)
train = [(r["img_IDs"], int(r["target"])) for r in csv.DictReader(open(a.train))]
sample = [r["img_IDs"] for r in csv.DictReader(open(a.sample))]
s_tr = [image_score(img_dir / f"{i}.jpg") for i, _ in train]
y = [t for _, t in train]

cands = sorted(set(s_tr)); cands = [cands[0] - 1e-6] + [(u + v) / 2 for u, v in zip(cands, cands[1:])] + [cands[-1] + 1e-6]
thr, best = max(((t, f1(y, [v > t for v in s_tr])) for t in cands), key=lambda z: (z[1], z[0]))
print(f"train: {len(y)} images, {sum(y)} positive | detector score min/median/max = {min(s_tr):.4f} / {np.median(s_tr):.4f} / {max(s_tr):.4f}")
print(f"AUC of the detector score vs target: {auc(y, s_tr):.3f}   (0.5 = no signal)")
print(f"best threshold {thr:.4f} -> F1 {best:.3f} on Train ({sum(v > thr for v in s_tr)} predicted positive)")
print(f"baseline 'everything = 1' -> F1 {f1(y, [1] * len(y)):.3f}")

s_te = [image_score(img_dir / f"{i}.jpg") for i in sample]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n"); w.writerow(["img_IDs", "target"])
    for i, v in zip(sample, s_te): w.writerow([i, int(v > thr)])
print(f"wrote {a.out}: {len(sample)} rows, {sum(v > thr for v in s_te)} predicted 1")
