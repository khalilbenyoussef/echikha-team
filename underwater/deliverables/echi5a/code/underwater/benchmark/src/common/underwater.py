"""Underwater colour correction for the pre-processing ablation (PREPROC = "uw": runs A1 and A3).

    1. red-channel compensation  R' = R + alpha * (mean G - mean R) * (1 - R) * G   (Ancuti et al., 2018; [0,1] units)
    2. gray-world white balance  each channel scaled to the mean grey level (gains clipped to [1/max_gain, max_gain])
    3. CLAHE on the L channel of LAB (clip limit 2.0, 8x8 tiles); a and b are not touched

Fast and vectorised: step 1 is two saturating uint8 OpenCV calls, step 2 one 256-entry LUT per channel, step 3
OpenCV's CLAHE. There is no per-pixel Python loop. The same function runs on Kaggle (cached corrected copies of
the dataset, before training and before prediction) and on the Jetson Nano inside the end-to-end latency
(jetson/bench_jetson.py --preproc uw). It stays Python 3.8 / old NumPy compatible.

    from common.underwater import correct
    out = correct(bgr)                                   # uint8 BGR in -> uint8 BGR out, same size

    python underwater.py SRC_DIR DST_DIR                 # correct a folder (same file names and sizes)
    python underwater.py SRC_DIR --examples 3 --out DIR  # before | after side-by-side JPEGs for the report
    python underwater.py SRC_DIR --bench 50              # ms per image on this machine
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

PARAMS = {"alpha": 1.0, "max_gain": 3.0, "clip_limit": 2.0, "tile_grid": 8, "jpeg_quality": 95}
NAME = "uw: red compensation + gray-world WB + CLAHE(LAB L)"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
_ARANGE = np.arange(256, dtype=np.float32)
_local = threading.local()  # cv2.CLAHE keeps internal buffers: one object per thread


def _clahe(clip_limit, tile_grid):
    key = (float(clip_limit), int(tile_grid))
    cache = getattr(_local, "clahe", None)
    if cache is None:
        cache = _local.clahe = {}
    c = cache.get(key)
    if c is None:
        c = cache[key] = cv2.createCLAHE(clipLimit=key[0], tileGridSize=(key[1], key[1]))
    return c


def _lut(gain):
    return np.clip(_ARANGE * gain + 0.5, 0, 255).astype(np.uint8)


def correct(bgr, alpha=PARAMS["alpha"], max_gain=PARAMS["max_gain"], clip_limit=PARAMS["clip_limit"],
            tile_grid=PARAMS["tile_grid"], steps=("red", "wb", "clahe")):
    """uint8 BGR (H, W, 3) -> corrected uint8 BGR of the same size. Grey or BGRA input is converted to BGR."""
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    elif bgr.shape[2] == 4:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
    b, g, r = cv2.split(bgr)
    mb, mg, mr = cv2.mean(bgr)[:3]

    # 1. red compensation, only when red is weaker than green (the usual underwater case)
    k = alpha * (mg - mr) / 255.0
    if "red" in steps and k > 0:
        # (255 - R) * G * k / 255 in uint8 with rounding and saturation, then a saturating add
        r = cv2.add(r, cv2.multiply(cv2.bitwise_not(r), g, scale=k / 255.0))
        mr = cv2.mean(r)[0]

    # 2. gray-world white balance with one LUT per channel
    if "wb" in steps:
        grey = (mb + mg + mr) / 3.0
        lo, hi = 1.0 / max_gain, max_gain
        b, g, r = (cv2.LUT(c, _lut(min(hi, max(lo, grey / max(m, 1.0))))) for c, m in ((b, mb), (g, mg), (r, mr)))
    out = cv2.merge((b, g, r))

    # 3. CLAHE on L (LAB), colours untouched
    if "clahe" in steps:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_, a_, b_ = cv2.split(lab)
        out = cv2.cvtColor(cv2.merge((_clahe(clip_limit, tile_grid).apply(l_), a_, b_)), cv2.COLOR_LAB2BGR)
    return out


# ------------------------------------------------------------------------------------------------ file helpers
def imread(path):
    """cv2.imread that also works with non-ASCII Windows paths."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise ValueError("cannot decode image: %s" % path)
    return img


def imwrite(path, img, jpeg_quality=PARAMS["jpeg_quality"]):
    ext = Path(path).suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise ValueError("cannot encode image: %s" % path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def list_images(folder):
    folder = Path(folder)
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS) if folder.is_dir() else []


def _ms_stats(ms):
    if not ms:
        return {"n": 0}
    a = np.asarray(ms, dtype=np.float64)
    return {"n": int(a.size), "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3), "mean_ms": round(float(a.mean()), 3)}


def correct_dir(src_dir, dst_dir, workers=None, skip_existing=True, jpeg_quality=PARAMS["jpeg_quality"], **kw):
    """Correct every image of src_dir into dst_dir with the SAME file names (the evaluator matches by file name)
    and sizes (boxes stay valid). Threads: OpenCV releases the GIL. Returns timing of correct() alone."""
    from concurrent.futures import ThreadPoolExecutor
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    files = list_images(src_dir)
    todo = [p for p in files if not (skip_existing and (dst_dir / p.name).is_file())]

    def one(p):
        img = imread(p)
        t = time.perf_counter()
        out = correct(img, **kw)
        ms = (time.perf_counter() - t) * 1000.0
        imwrite(dst_dir / p.name, out, jpeg_quality)
        return ms

    workers = workers or min(8, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        ms = list(ex.map(one, todo))
    return dict(_ms_stats(ms), images=len(files), corrected=len(todo), workers=workers)


def side_by_side(img, out, label=True):
    """before | after on one canvas (same height), with small captions."""
    h = img.shape[0]
    pair = np.hstack([img, np.full((h, max(4, h // 160), 3), 255, np.uint8), out])
    if label:
        s = max(0.5, h / 900.0)
        th = max(1, int(round(2 * s)))
        for text, x in (("before", 10), ("after (uw)", pair.shape[1] - img.shape[1] + 10)):
            cv2.putText(pair, text, (x, int(30 * s) + 4), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), th + 2, cv2.LINE_AA)
            cv2.putText(pair, text, (x, int(30 * s) + 4), cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), th, cv2.LINE_AA)
    return pair


def save_examples(src_dir, out_dir, n=3, prefix="uw_example", seed=0, **kw):
    """n before/after JPEGs from src_dir, picked as the n images whose red channel is weakest relative to green
    (where the correction matters most), ties broken by name. Returns the written paths."""
    files = list_images(src_dir)
    if not files:
        return []
    rng = np.random.RandomState(seed)
    pool = [files[i] for i in sorted(rng.choice(len(files), min(len(files), 60), replace=False))]
    scored = []
    for p in pool:
        mb, mg, mr = cv2.mean(imread(p))[:3]
        scored.append((mr - mg, p.name, p))
    out_dir = Path(out_dir)
    paths = []
    for i, (_, _, p) in enumerate(sorted(scored)[:n], 1):
        img = imread(p)
        dst = out_dir / ("%s_%d.jpg" % (prefix, i))
        imwrite(dst, side_by_side(img, correct(img, **kw)), 92)
        paths.append(dst)
    return paths


def bench(src_dir, n=50, repeat=3, **kw):
    """ms per image of correct() alone on this machine (images preloaded)."""
    imgs = [imread(p) for p in list_images(src_dir)[:n]]
    if not imgs:
        return {"n": 0}
    correct(imgs[0], **kw)
    ms = []
    for _ in range(repeat):
        for im in imgs:
            t = time.perf_counter()
            correct(im, **kw)
            ms.append((time.perf_counter() - t) * 1000.0)
    shape = "%dx%d" % (imgs[0].shape[1], imgs[0].shape[0])
    return dict(_ms_stats(ms), image_size=shape, opencv=cv2.__version__)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst", nargs="?")
    ap.add_argument("--examples", type=int, default=0)
    ap.add_argument("--out", default="uw_examples")
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    if a.dst:
        print(json.dumps(correct_dir(a.src, a.dst, workers=a.workers)))
    if a.examples:
        print("\n".join(str(p) for p in save_examples(a.src, a.out, a.examples)))
    if a.bench:
        print(json.dumps(bench(a.src, a.bench)))


if __name__ == "__main__":
    main()
