"""UW-Aug (AUG="uw"): physics-based underwater degradation + blur / low contrast, on TRAINING images only.

From teammate's notebook 04: degrade(), random_degrade_params() and the Jerlov table are uw_lib's code with the same
formulas; the transform list and probabilities are those of its uw_augmentations() (UnderwaterDegrade p=0.5,
MotionBlur (3, 7) p=0.15, GaussianBlur (3, 5) p=0.10, RandomBrightnessContrast(0.2, (-0.4, 0.1)) p=0.3, ToGray p=0.01),
plus hsv_h=0.03. The four Albumentations transforms are re-implemented here with OpenCV and the same parameters:
Ultralytics' own Albumentations step does nothing (no message) when albumentations is not installed, and this
version runs identically on Kaggle and on the laptop. Ultralytics' default Albumentations set (p=0.01 blurs, CLAHE,
...) is left as it is, so A2 differs from A0 only by UW-Aug + hsv_h.

Hook (Ultralytics 8.4.227): install() swaps the training dataset's class for a subclass whose build_transforms()
inserts UWAug right before RandomHSV, where the Albumentations step sits, so it survives close_mosaic (which rebuilds
the transforms). Every call is counted: per-process stats files, summed by collect_stats(). The first images where the
degradation was applied are saved side by side (input | output, boxes drawn) as proof.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np

# Probabilities of teammate's notebook 04 (uw_augmentations + hsv_h of its train_job.py)
PARAMS = {"p_degrade": 0.5, "p_motion_blur": 0.15, "p_gaussian_blur": 0.10, "p_low_contrast": 0.30, "p_to_gray": 0.01,
          "hsv_h": 0.03}
DESCRIPTION = ("UW-Aug (from teammate's notebook 04): physics-based degradation I = J*t + B*(1-t), t = exp(-beta*d), "
               "Jerlov water types I..9C, range 0.5-6 m, marine snow (p 0.5) + motion blur 3-7 (0.15) + Gaussian blur "
               "3-5 (0.10) + low contrast (0.30) + gray (0.01); hsv_h 0.03; training images only")


# ---- from teammate's notebook 04 (uw_lib.degrade / JERLOV / random_degrade_params), formulas unchanged ----------------
def degrade(img, depth, beta_bgr, veil_bgr, gradient=0.0, light=1.0, snow=0, rng=random):
    """Physics-based underwater degradation (simplified image formation model, Akkaynak & Treibitz 2018):
    I_c = J_c * t_c + B_c * (1 - t_c),  t_c = exp(-beta_c * d). beta is wavelength-dependent (red >> green > blue),
    B_c is the blue-green backscatter veil, the range d grows towards the top of the frame (forward-looking camera).
    'snow' adds marine-snow particles. uint8 BGR in, uint8 BGR out."""
    H, W = img.shape[:2]
    f = img.astype(np.float32) / 255
    d = depth * (1 + gradient * np.linspace(1, 0, H, dtype=np.float32))[:, None, None]
    t = np.exp(-d * np.asarray(beta_bgr, np.float32)[None, None, :])
    out = (f * t + np.asarray(veil_bgr, np.float32)[None, None, :] * (1 - t)) * light
    if snow:
        layer = np.zeros((H, W), np.float32)
        for _ in range(snow):
            cv2.circle(layer, (rng.randrange(W), rng.randrange(H)), rng.choice((1, 1, 2, 3)), rng.uniform(0.3, 0.9), -1)
        out += cv2.GaussianBlur(layer, (0, 0), 1.0)[..., None]
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


# Jerlov water types (I, IA, IB, II, III open ocean; 1C..9C coastal): per-metre transmission N_lambda (B, G, R), as
# tabulated for underwater image synthesis in UWCNN (Li, Anwar & Porikli, Pattern Recognition 2020, Table I).
JERLOV = {"I": (0.982, 0.961, 0.805), "IA": (0.975, 0.955, 0.804), "IB": (0.968, 0.95, 0.83), "II": (0.94, 0.925, 0.8),
          "III": (0.89, 0.885, 0.75), "1C": (0.875, 0.885, 0.75), "3C": (0.8, 0.82, 0.71), "5C": (0.67, 0.73, 0.67),
          "7C": (0.5, 0.61, 0.62), "9C": (0.29, 0.46, 0.55)}
JERLOV_W = {"I": 0.04, "IA": 0.04, "IB": 0.08, "II": 0.14, "III": 0.14, "1C": 0.16, "3C": 0.16, "5C": 0.12, "7C": 0.07,
            "9C": 0.05}


def random_degrade_params(rng=random):
    """Water type sampled from the Jerlov classes (shallow coastal types weighted up), range 0.5-6 m, beta = -ln(N).
    Veil colour: blue-green backscatter (notebook 04 measured red/green ~0.6 on this dataset)."""
    wt = rng.choices(list(JERLOV), weights=list(JERLOV_W.values()))[0]
    beta = tuple(-np.log(n) for n in JERLOV[wt])
    green = rng.random() < 0.5
    veil = (rng.uniform(0.30, 0.55), rng.uniform(0.40, 0.70), rng.uniform(0.00, 0.12)) if green else \
           (rng.uniform(0.45, 0.80), rng.uniform(0.30, 0.60), rng.uniform(0.00, 0.10))
    return dict(depth=rng.uniform(0.5, 6.0), beta_bgr=beta, veil_bgr=veil, gradient=rng.uniform(0.0, 0.6),
                light=rng.uniform(0.6, 1.1), snow=rng.choice((0, 0, 40, 120, 250)))


# ---- OpenCV versions of the Albumentations transforms of notebook 04's uw_augmentations() -----------------------------
def _odd(lo, hi, rng):
    return rng.choice([k for k in range(lo, hi + 1) if k % 2])


def motion_blur(img, rng=random, blur_limit=(3, 7)):
    """A.MotionBlur: a line kernel of odd size in blur_limit, random direction."""
    k = _odd(*blur_limit, rng)
    kernel = np.zeros((k, k), np.float32)
    c, a = (k - 1) / 2, np.deg2rad(rng.uniform(0, 180))
    dx, dy = np.cos(a) * c, np.sin(a) * c
    cv2.line(kernel, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
    return cv2.filter2D(img, -1, kernel / kernel.sum())


def gaussian_blur(img, rng=random, blur_limit=(3, 5)):
    k = _odd(*blur_limit, rng)
    return cv2.GaussianBlur(img, (k, k), 0)


def brightness_contrast(img, rng=random, brightness_limit=0.2, contrast_limit=(-0.4, 0.1)):
    """A.RandomBrightnessContrast (brightness_by_max): out = img * (1 + c) + b * 255. contrast_limit (-0.4, 0.1)
    mostly LOWERS contrast (turbid water)."""
    alpha = 1.0 + rng.uniform(*contrast_limit)
    beta = rng.uniform(-brightness_limit, brightness_limit) * 255
    return cv2.LUT(img, np.clip(np.arange(256, dtype=np.float32) * alpha + beta, 0, 255).astype(np.uint8))


def to_gray(img, rng=None):
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def augment(img, p=PARAMS["p_degrade"], rng=random):
    """One UW-Aug draw (same order as notebook 04's Albumentations list). Returns (image, applied step names).
    Uses the process-wide `random` like Ultralytics' own transforms (seeded per dataloader worker)."""
    applied = []
    if rng.random() < p:
        img = degrade(img, rng=rng, **random_degrade_params(rng))
        applied.append("degrade")
    for name, fn in (("motion_blur", motion_blur), ("gaussian_blur", gaussian_blur),
                     ("low_contrast", brightness_contrast), ("to_gray", to_gray)):
        if rng.random() < PARAMS[f"p_{name}"]:
            img = fn(img, rng)
            applied.append(name)
    return img, applied


# ---- the training-pipeline transform (counted, with proof images) ------------------------------------------------------
class UWAug:
    """Ultralytics transform: labels["img"] (uint8 BGR, after mosaic / affine) -> UW-Aug. Boxes are unchanged."""

    def __init__(self, p=PARAMS["p_degrade"], out_dir=None, n_samples=6, flush_every=10):
        self.p, self.out_dir, self.n_samples, self.flush_every = p, out_dir, n_samples, flush_every
        self.pid = None

    def _start(self):  # first call in this process (dataloader workers are forked copies): fresh counters
        self.pid, self.key = os.getpid(), f"{os.getpid()}_{time.time_ns()}"
        self.calls, self.ms, self.ms_degrade, self.counts, self.saved, self.bad = 0, 0.0, 0.0, {}, 0, 0

    def __call__(self, labels):
        if self.pid != os.getpid():
            self._start()
        img = labels.get("img")
        if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
            self.bad += 1  # counted and reported, never skipped silently
            self.flush()
            return labels
        t0 = time.perf_counter()
        out, applied = augment(img, self.p)
        dt = (time.perf_counter() - t0) * 1000
        labels["img"] = np.ascontiguousarray(out)
        self.calls += 1
        self.ms += dt
        for a in applied:
            self.counts[a] = self.counts.get(a, 0) + 1
        if "degrade" in applied:
            self.ms_degrade += dt
        if self.out_dir:
            if self.calls <= 3 or self.calls % self.flush_every == 0:
                self.flush()
            if "degrade" in applied and self.saved < self.n_samples:
                self._save_sample(img, out, labels, applied)
        return labels

    def flush(self):
        if not self.out_dir:
            return
        d = Path(self.out_dir) / "stats"
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"{self.key}.tmp"
        tmp.write_text(json.dumps({"pid": self.pid, "calls": self.calls, "ms": round(self.ms, 2),
                                   "ms_degrade": round(self.ms_degrade, 2), "counts": self.counts, "bad": self.bad}))
        os.replace(tmp, d / f"{self.key}.json")

    def _save_sample(self, before, after, labels, applied):
        d = Path(self.out_dir) / "samples"
        d.mkdir(parents=True, exist_ok=True)
        if len(list(d.glob("*.jpg"))) >= self.n_samples:  # cap across worker processes
            self.saved = self.n_samples
            return
        vis = after.copy()
        inst = labels.get("instances")
        try:  # after mosaic/affine the boxes are absolute xyxy
            if inst is not None and not inst.normalized and inst._bboxes.format == "xyxy":
                for x0, y0, x1, y1 in inst.bboxes.astype(int):
                    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 255), 2)
        except Exception:  # noqa: BLE001  (drawing is cosmetic)
            pass
        pair = np.concatenate([before, np.full((before.shape[0], 8, 3), 255, np.uint8), vis], 1)
        cv2.putText(pair, "training input", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(pair, "after UW-Aug: " + "+".join(applied), (before.shape[1] + 18, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2)
        cv2.imwrite(str(d / f"{self.key}_{self.saved}.jpg"), pair, [cv2.IMWRITE_JPEG_QUALITY, 88])
        self.saved += 1


def _insert(compose, kw):
    names = [type(t).__name__ for t in compose.transforms]
    if "RandomHSV" not in names:
        raise RuntimeError(f"UW-Aug: no RandomHSV in the training transforms {names} (augment=False?)")
    compose.transforms.insert(names.index("RandomHSV"), UWAug(**kw))
    return compose


def install(dataset, hyp, p=PARAMS["p_degrade"], out_dir=None, n_samples=6):
    """Insert UWAug in an Ultralytics training dataset (before RandomHSV). Returns the transform names (checked)."""
    base = type(dataset)
    if not getattr(base, "_uw_aug", False):
        name = "UWAug" + base.__name__
        cls = globals().get(name)
        if cls is None:
            def build_transforms(self, hyp=None, _base=base):
                return _insert(_base.build_transforms(self, hyp), self.uw_aug_kw)
            cls = type(name, (base,), {"build_transforms": build_transforms, "_uw_aug": True, "__module__": __name__})
            globals()[name] = cls  # importable by name (pickling to spawned workers)
        dataset.__class__ = cls
    dataset.uw_aug_kw = {"p": p, "out_dir": str(out_dir) if out_dir else None, "n_samples": n_samples}
    dataset.transforms = dataset.build_transforms(hyp)
    names = [type(t).__name__ for t in dataset.transforms.transforms]
    if "UWAug" not in names:
        raise RuntimeError(f"UW-Aug was not inserted: {names}")
    return names


def collect_stats(out_dir):
    """Sum the per-process counters (lower bound: each process flushes every 10 calls)."""
    files = sorted((Path(out_dir) / "stats").glob("*.json"))
    tot = {"calls": 0, "ms": 0.0, "ms_degrade": 0.0, "counts": {}, "bad": 0, "processes": len(files)}
    for f in files:
        s = json.loads(f.read_text())
        tot["calls"] += s["calls"]
        tot["ms"] += s["ms"]
        tot["ms_degrade"] += s["ms_degrade"]
        tot["bad"] += s.get("bad", 0)
        for k, v in s["counts"].items():
            tot["counts"][k] = tot["counts"].get(k, 0) + v
    n, nd = tot["calls"], tot["counts"].get("degrade", 0)
    tot["ms_per_call"] = round(tot["ms"] / n, 2) if n else None
    tot["ms_per_degraded_image"] = round(tot["ms_degrade"] / nd, 2) if nd else None
    tot["degrade_rate"] = round(nd / n, 3) if n else None
    tot["ms"], tot["ms_degrade"] = round(tot["ms"], 1), round(tot["ms_degrade"], 1)
    return tot


def samples(out_dir):
    return sorted((Path(out_dir) / "samples").glob("*.jpg"))


def bench(image_paths, n=20, size=640, seed=0):
    """CPU cost of UW-Aug per training image (one thread), on real images letterboxed to size x size like the mosaic
    output it sees in training. Also checks that it changes the image."""
    rng = random.Random(seed)
    imgs = []
    for p in list(image_paths)[:n]:
        im = cv2.imread(str(p))
        if im is None:
            continue
        k = size / max(im.shape[:2])
        im = cv2.resize(im, (round(im.shape[1] * k), round(im.shape[0] * k)), interpolation=cv2.INTER_AREA)
        canvas = np.full((size, size, 3), 114, np.uint8)
        canvas[:im.shape[0], :im.shape[1]] = im
        imgs.append(canvas)
    if not imgs:
        raise RuntimeError("UW-Aug bench: no readable image")
    t_deg, t_all, changed = [], [], 0
    for im in imgs:
        t0 = time.perf_counter()
        out = degrade(im, rng=rng, **random_degrade_params(rng))
        t_deg.append((time.perf_counter() - t0) * 1000)
        changed += int(np.abs(out.astype(np.int16) - im).mean() > 1)
        t0 = time.perf_counter()
        augment(im, rng=rng)
        t_all.append((time.perf_counter() - t0) * 1000)
    if not changed:
        raise RuntimeError("UW-Aug bench: degrade() left every image unchanged")
    return {"images": len(imgs), "size": f"{size}x{size}", "degrade_ms_p50": round(float(np.median(t_deg)), 2),
            "chain_ms_mean": round(float(np.mean(t_all)), 2), "changed": changed}


def montage(paths, out_path, width=1200):
    """Stack the proof samples (input | output pairs) into one report figure."""
    rows = [cv2.imread(str(p)) for p in paths]
    rows = [cv2.resize(r, (width, round(r.shape[0] * width / r.shape[1]))) for r in rows if r is not None]
    if not rows:
        return None
    cv2.imwrite(str(out_path), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Path(out_path)
