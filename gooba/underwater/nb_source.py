# %% [markdown]
# # SmallTrash-Net · underwater litter · GREENATHON 1.0
# Dataset: **detect underwater** https://universe.roboflow.com/fatmas-workspace-kgmvv/detect-underwater-lfukb
#
# **Before running** (Kaggle): Accelerator **GPU T4 x2** · Internet **on** · Add-ons > Secrets > `ROBOFLOW_API_KEY` (attached to this notebook).
# Then **Save Version > Save & Run All**. Results land in `/kaggle/working/out`.
#
# Teammates change only `MODEL` in the next cell: `yolo12n.pt`, `yolo11n.pt` or `yolo26n.pt` (nano, for the Jetson Nano).

# %% [markdown]
# ## Settings

# %%
import os, json
MODEL = os.environ.get("UW_MODEL", "yolo12n.pt")
# (arm, seed, optimiser) in priority order. A = balanced baseline, B = +water cast, C = +blur/contrast, D = +light noise
# optimiser: "default" (library choice) or "adamw_cos" (AdamW + cosine schedule, its own ablation row)
RUNS = json.loads(os.environ.get("UW_RUNS", '[["A",0,"default"],["D",0,"default"],["A",1,"default"],["D",1,"default"],["B",0,"default"],["C",0,"default"],["D",0,"adamw_cos"]]'))
# AdamW 1e-3 -> 1e-5, cosine, weight decay 5e-4: values reported by Nguyen, arXiv 2506.23505
OPTIMS = {"default": {}, "adamw_cos": {"optimizer": "AdamW", "lr0": 1e-3, "lrf": 0.01, "cos_lr": True,
                                       "momentum": 0.9, "weight_decay": 5e-4}}
EPOCHS = int(os.environ.get("UW_EPOCHS", 50))
# "report": keep the dataset's split, remove only identical images, and ALSO score on val/test images with no look-alike in train.
# "strict": additionally delete training images that look like a val/test image (loses most bag_plastic and tire_rubber).
LEAK_MODE = os.environ.get("UW_LEAK", "report")
TWIN = 0.98   # thumbnail correlation above this = the same scene moments apart (checked by eye)
PATIENCE = 15
IMGSZ = int(os.environ.get("UW_IMGSZ", 640))   # the jury measures at 640
BATCH = int(os.environ.get("UW_BATCH", 16))
TOTAL_HOURS = float(os.environ.get("UW_HOURS", 10.5))  # Kaggle kills a session at 12 h
WORKSPACE, PROJECT, VERSION = "fatmas-workspace-kgmvv", "detect-underwater-lfukb", 1
LOCAL_DATA = os.environ.get("UW_DATA", "")     # set to a folder holding data.yaml to skip the download
DEVICE = os.environ.get("UW_DEVICE", "0")
WORK = os.environ.get("UW_WORK", "/kaggle/temp/uw")
OUT = os.environ.get("UW_OUT", "/kaggle/working/out")
IN_KAGGLE = os.path.isdir("/kaggle/working")

# %%
import subprocess, sys
if IN_KAGGLE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.226", "roboflow", "onnx", "onnxslim"], check=True)

# %%
import glob, math, random, shutil, time, traceback, collections
from pathlib import Path
import numpy as np, yaml
from PIL import Image, ImageFilter, ImageDraw
START = time.time()
WORK, OUT = Path(WORK), Path(OUT)
WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
def log(*a):
    print(f"[{(time.time()-START)/60:7.1f} min]", *a, flush=True)

# %% [markdown]
# ## 1. Download (Roboflow, or an attached Kaggle dataset)

# %%
def find_yaml(root):
    hits = sorted(Path(root).rglob("data.yaml"))
    return hits[0].parent if hits else None

def download(fmt, dest):
    from roboflow import Roboflow
    from kaggle_secrets import UserSecretsClient
    project = Roboflow(api_key=UserSecretsClient().get_secret("ROBOFLOW_API_KEY")).workspace(WORKSPACE).project(PROJECT)
    errors = []
    for v in [VERSION] + [i for i in range(1, 8) if i != VERSION]:
        try:
            project.version(v).download(fmt, location=str(dest), overwrite=True)
            log(f"downloaded version {v} as {fmt}")
            return dest
        except Exception as e:
            errors.append(f"v{v}: {e}")
    raise RuntimeError("Roboflow download failed: " + " | ".join(errors[:3]))

SRC = Path(LOCAL_DATA) if LOCAL_DATA else (find_yaml("/kaggle/input") if IN_KAGGLE else None)
if SRC is None:
    SRC = find_yaml(download("yolov8", WORK / "raw"))
assert SRC, "no data.yaml found"
cfg = yaml.safe_load(open(SRC / "data.yaml"))
NAMES = cfg["names"] if isinstance(cfg["names"], list) else [cfg["names"][k] for k in sorted(cfg["names"])]
log("source:", SRC, "classes:", NAMES)

# %% [markdown]
# ## 2. Read, clean, and measure look-alike frames
# The images come from video. Many validation and test images have a near-identical frame (seconds apart) in train,
# so scores on the full split are optimistic. We keep the split, remove identical images only, and **also report scores
# on the val/test images that have no look-alike in train** ("clean" subsets). Nothing is moved into val or test.

# %%
import hashlib
from concurrent.futures import ThreadPoolExecutor

def to_box(parts):
    """YOLO box or polygon line -> (class, cx, cy, w, h) clipped to the image, or None."""
    try:
        c = int(float(parts[0])); v = [float(x) for x in parts[1:]]
    except (ValueError, IndexError):
        return None
    if len(v) == 4:
        cx, cy, w, h = v; x1, y1, x2, y2 = cx-w/2, cy-h/2, cx+w/2, cy+h/2
    elif len(v) >= 6 and len(v) % 2 == 0:
        x1, x2, y1, y2 = min(v[0::2]), max(v[0::2]), min(v[1::2]), max(v[1::2])
    else:
        return None
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(1, x2), min(1, y2)
    if not (x2 - x1 > 1e-4 and y2 - y1 > 1e-4 and 0 <= c < len(NAMES)):
        return None
    return (c, (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1)

def source_name(p):
    return Path(p).name.split(".rf.")[0]

def fingerprint(p):
    """(md5 of the file, normalised 64x36 grey thumbnail) or None if unreadable"""
    try:
        digest = hashlib.md5(p.read_bytes()).hexdigest()
        with Image.open(p) as im:
            im.draft("L", (480, 270))
            t = np.asarray(im.convert("L").resize((64, 36), Image.BILINEAR), np.float32).ravel()
    except Exception:
        return None
    t = t - t.mean()
    return digest, t / (np.linalg.norm(t) + 1e-6)

def read_split(folder):
    img_dir = SRC / folder / "images"
    if not img_dir.is_dir():
        return [], 0, 0
    paths = [p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in IMG_EXT]
    with ThreadPoolExecutor(8) as ex:
        prints = list(ex.map(fingerprint, paths))
    items, bad_img, bad_box = [], 0, 0
    for p, fp in zip(paths, prints):
        if fp is None:
            bad_img += 1; continue
        lab, boxes = SRC / folder / "labels" / (p.stem + ".txt"), []
        if lab.exists():
            for line in lab.read_text().splitlines():
                if line.strip():
                    b = to_box(line.split())
                    if b: boxes.append(b)
                    else: bad_box += 1
        items.append({"path": p, "boxes": list(dict.fromkeys(boxes)), "src": source_name(p), "md5": fp[0], "thumb": fp[1]})
    return items, bad_img, bad_box

splits, report = {}, {}
for key, folders in {"train": ["train"], "val": ["valid", "val"], "test": ["test"]}.items():
    for f in folders:
        items, bi, bb = read_split(f)
        if items:
            break
    splits[key] = items
    report[key] = {"images_found": len(items), "unreadable": bi, "bad_boxes": bb}
assert all(splits.values()), "a split is missing: " + str(report)

eval_md5 = {x["md5"] for x in splits["val"] + splits["test"]}
n = len(splits["train"])
splits["train"] = [x for x in splits["train"] if x["md5"] not in eval_md5]
report["train"]["removed_identical_to_eval"] = n - len(splits["train"])

def similarity(a, b):
    return np.stack([x["thumb"] for x in a]) @ np.stack([x["thumb"] for x in b]).T

if LEAK_MODE == "strict":
    drop = similarity(splits["train"], splits["val"] + splits["test"]).max(1) > TWIN
    splits["train"] = [x for x, d in zip(splits["train"], drop) if not d]
    report["train"]["removed_look_alikes"] = int(drop.sum())

CLEAN = {}
for k in ("val", "test"):
    alike = similarity(splits[k], splits["train"]).max(1) > TWIN
    CLEAN[k] = [not a for a in alike]
    if not any(CLEAN[k]):
        CLEAN[k] = [True] * len(alike); report[k]["clean_warning"] = "no image without a look-alike; clean = full"
    report[k]["images_with_a_look_alike_in_train"] = int(alike.sum())
    report[k]["clean_subset_size"] = sum(CLEAN[k])
for k in splits:
    report[k]["images_used"] = len(splits[k])
report["leak_mode"] = LEAK_MODE
log(json.dumps(report, indent=1))

# ## 3. Class balancing (mandatory), training images only
# Repeat-factor sampling (Gupta et al., LVIS, arXiv 1908.03195, Appendix B.2; fractional repeats rounded at random = our choice): for class c with image frequency f,
# r_c = max(1, sqrt(t / f)); an image takes the largest r_c of its classes. Our choices: t = the most frequent class's
# image frequency, repeats capped at 6. Every arm gets the **same images and the same number of copies**.
# Limit: objects often share an image, so balancing evens out **images** per class much more than **boxes** per class.

# %%
def repeat_counts(train, cap=6, seed=0):
    n = len(train)
    f = collections.Counter(c for x in train for c in {b[0] for b in x["boxes"]})
    t = max(v / n for v in f.values()) if f else 0
    r = {c: max(1.0, math.sqrt(t / (v / n))) for c, v in f.items()}
    rng, out = random.Random(seed), []
    for x in train:
        ri = min(cap, max([r[b[0]] for b in x["boxes"]], default=1.0))
        out.append(int(ri) - 1 + (rng.random() < ri - int(ri)))   # number of EXTRA copies
    return out

def instances(items, extra=None):
    c = collections.Counter()
    for i, x in enumerate(items):
        k = 1 + (extra[i] if extra else 0)
        for b in x["boxes"]:
            c[b[0]] += k
    return {NAMES[j]: c.get(j, 0) for j in range(len(NAMES))}

EXTRA = repeat_counts(splits["train"])
def images_with(items, extra=None):
    c = collections.Counter()
    for i, x in enumerate(items):
        for j in {b[0] for b in x["boxes"]}:
            c[j] += 1 + (extra[i] if extra else 0)
    return {NAMES[j]: c.get(j, 0) for j in range(len(NAMES))}

balance = {"images_with_class_before": images_with(splits["train"]), "images_with_class_after": images_with(splits["train"], EXTRA),
           "train_before": instances(splits["train"]), "train_after": instances(splits["train"], EXTRA),
           "val": instances(splits["val"]), "test": instances(splits["test"]),
           "train_images_before": len(splits["train"]), "train_images_after": len(splits["train"]) + sum(EXTRA)}
json.dump({"cleaning": report, "balance": balance}, open(OUT / "data_report.json", "w"), indent=1)
log("instances per class")
for name in NAMES:
    print(f"  {name:16s} train {balance['train_before'][name]:6d} -> {balance['train_after'][name]:6d} | val {balance['val'][name]:5d} | test {balance['test'][name]:5d}")
log("images containing each class, before -> after:",
    {n: f"{balance['images_with_class_before'][n]}->{balance['images_with_class_after'][n]}" for n in NAMES})
log("train images:", balance["train_images_before"], "->", balance["train_images_after"])

# %%
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(11, 4)); i = np.arange(len(NAMES))
ax.bar(i - 0.2, [balance["train_before"][n] for n in NAMES], 0.4, label="before")
ax.bar(i + 0.2, [balance["train_after"][n] for n in NAMES], 0.4, label="after")
ax.set_xticks(i, NAMES, rotation=45, ha="right"); ax.set_ylabel("train instances"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "class_balance.png", dpi=130); plt.close(fig)

# %% [markdown]
# ## 4. Underwater degradations (applied to the extra copies only; boxes unchanged)
# Formulas from Nabahirwa et al., arXiv 2509.17561:
# water cast I = J·e^(−βd) + A·(1 − e^(−βd)); bluish β=(.12,.07,.03) A=(.05,.10,.25);
# greenish β=(.12,.04,.08) A=(.05,.20,.10); d ∈ [0.5, 2.0].
# Low contrast, blur, noise: same paper, with milder ranges that are **our** choice (contrast 0.75 to 1.0: at 0.6 faint objects vanished on this dataset,
# blur radius 0.5 to 2). Related prior work on restyling rare underwater classes: Chen et al., arXiv 2101.07959.
# We do **not** enhance images before detection (arXiv 2311.18814, 2411.14626).

# %%
CASTS = [((0.12, 0.07, 0.03), (0.05, 0.10, 0.25)), ((0.12, 0.04, 0.08), (0.05, 0.20, 0.10))]
D_RANGE = (0.5, 2.0)

def water_cast(a, rng):
    beta, A = CASTS[rng.integers(len(CASTS))]
    t = np.exp(-np.array(beta) * rng.uniform(*D_RANGE))
    return a * t + np.array(A) * (1 - t)

def degrade(im, arm, rng, p_noise):
    """arm B: cast; C: + low contrast and blur (each with p=0.5); D: + light noise"""
    a = water_cast(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0, rng)
    if arm in "CD" and rng.random() < 0.5:
        k = rng.uniform(0.75, 1.0)
        a = (a * k - 128/255) * k + 128/255
    out = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    if arm in "CD" and rng.random() < 0.5:
        out = out.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.5, 2.0))))
    if arm == "D":
        a = np.asarray(out, dtype=np.float32) / 255.0
        u = rng.random()
        if u < p_noise:                       # Gaussian, sigma 0.05
            a = np.clip(a + rng.normal(0, 0.05, a.shape), 0, 1)
        elif u < 2 * p_noise:                 # salt and pepper, p = 0.01
            m = rng.random(a.shape[:2]); a = a.copy(); a[m < 0.005] = 0; a[m > 0.995] = 1
        out = Image.fromarray((a * 255).astype(np.uint8))
    return out

def write_label(path, boxes):
    path.write_text("".join(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n" for b in boxes))

def link(src, dst):
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy(src, dst)

def shrink(src, dst):
    """save a copy whose long side is IMGSZ (labels are normalised, so they stay valid)"""
    with Image.open(src) as im:
        k = IMGSZ / max(im.size)
        im.draft("RGB", (IMGSZ, IMGSZ))
        im = im.convert("RGB")
        W, H = im.size
        k = min(1.0, IMGSZ / max(W, H))
        if k < 1:
            im = im.resize((round(W * k), round(H * k)), Image.BILINEAR)
        im.save(dst, quality=95)
    return dst

SMALL = WORK / "small"; EVAL = WORK / "eval"
for d in (SMALL, EVAL):
    if d.exists():
        shutil.rmtree(d)
(SMALL / "train").mkdir(parents=True)
with ThreadPoolExecutor(8) as ex:
    list(ex.map(lambda t: t[1].__setitem__("small", shrink(t[1]["path"], SMALL / "train" / f"{t[0]:06d}.jpg")), enumerate(splits["train"])))

FILES = {}
for split in ("val", "test", "val_clean", "test_clean"):
    (EVAL / split / "images").mkdir(parents=True); (EVAL / split / "labels").mkdir(parents=True)
for split in ("val", "test"):
    FILES[split] = []
    for i, x in enumerate(splits[split]):
        if split == "val":
            dst = shrink(x["path"], EVAL / split / "images" / f"{i:06d}.jpg")
        else:                                   # test keeps the original size: predictions use original pixel coordinates
            dst = EVAL / split / "images" / f"{i:06d}{x['path'].suffix.lower()}"
            link(x["path"], dst)
        write_label(EVAL / split / "labels" / f"{i:06d}.txt", x["boxes"])
        FILES[split].append((dst, x["path"].name))
        if CLEAN[split][i]:
            link(dst, EVAL / f"{split}_clean" / "images" / dst.name)
            write_label(EVAL / f"{split}_clean" / "labels" / (dst.stem + ".txt"), x["boxes"])
log("resized and linked; clean val", sum(CLEAN["val"]), "clean test", sum(CLEAN["test"]))
CLEAN_YML = WORK / "clean.yaml"
yaml.safe_dump({"train": str(EVAL / "val_clean" / "images"), "val": str(EVAL / "val_clean" / "images"),
                "test": str(EVAL / "test_clean" / "images"), "names": NAMES}, open(CLEAN_YML, "w"))

def build_arm(arm):
    root = WORK / f"arm_{arm}"
    yml = root / "data.yaml"
    if yml.exists():
        return yml
    img, lab = root / "train" / "images", root / "train" / "labels"
    img.mkdir(parents=True, exist_ok=True); lab.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    copies = max(1, sum(EXTRA))
    p_noise = min(0.4, 0.05 * (len(splits["train"]) + copies) / copies)   # about 5% of all train images per noise type
    for i, x in enumerate(splits["train"]):
        ext = ".jpg"
        link(x["small"], img / f"{i:06d}{ext}"); write_label(lab / f"{i:06d}.txt", x["boxes"])
        for k in range(EXTRA[i]):
            stem = f"{i:06d}_r{k}"
            if arm == "A":
                link(x["small"], img / f"{stem}{ext}")
            else:
                with Image.open(x["small"]) as im:
                    degrade(im, arm, rng, p_noise).save(img / f"{stem}.jpg", quality=95)
            write_label(lab / f"{stem}.txt", x["boxes"])
    yaml.safe_dump({"train": str(img), "val": str(EVAL / "val" / "images"), "test": str(EVAL / "test" / "images"),
                    "names": NAMES}, open(yml, "w"))
    log(f"arm {arm}: {len(list(img.iterdir()))} training images")
    return yml

# %% [markdown]
# ## 5. Look at the data: boxes and degradations
# Open `out/samples.jpg` and `out/degradations.jpg`: boxes must sit on objects; copies must look like water.

# %%
def sheet(tiles, path, cols=4, size=420):
    rows = math.ceil(len(tiles) / cols)
    S = Image.new("RGB", (cols * size, rows * size), "white")
    for n, t in enumerate(tiles):
        t = t.copy(); t.thumbnail((size, size)); S.paste(t, ((n % cols) * size, (n // cols) * size))
    S.save(path, quality=90)

rs = random.Random(1).sample(splits["train"], min(8, len(splits["train"])))
tiles = []
for x in rs:
    im = Image.open(x["path"]).convert("RGB"); d = ImageDraw.Draw(im); W, H = im.size
    for c, cx, cy, w, h in x["boxes"]:
        d.rectangle([(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H], outline="red", width=3)
        d.text(((cx-w/2)*W, (cy-h/2)*H), NAMES[c], fill="yellow")
    tiles.append(im)
sheet(tiles, OUT / "samples.jpg")
tiles, shifts, rng = [], [], np.random.default_rng(7)
for x in rs[:4]:
    im = Image.open(x["path"]).convert("RGB")
    tiles.append(im)
    for arm in "BCD":
        tiles.append(degrade(im, arm, rng, 0.5))
    shifts.append(np.abs(np.asarray(tiles[-3], float) - np.asarray(im, float)).mean(axis=(0, 1)))
sheet(tiles, OUT / "degradations.jpg")
log("mean |change| per channel of the water cast (0-255):", np.round(np.mean(shifts, axis=0), 1).tolist())

# %% [markdown]
# ## 6. COCO ids for the submission file
# `image_id` and `category_id` are taken from the Roboflow COCO export of the test split when available.

# %%
IMG_ID, CAT_ID, ID_SOURCE = {}, {n: i + 1 for i, n in enumerate(NAMES)}, "FALLBACK (check with the organisers)"
try:
    coco_root = Path(os.environ.get("UW_COCO", "")) if os.environ.get("UW_COCO") else download("coco", WORK / "coco")
    for jf in coco_root.rglob("_annotations.coco.json"):
        if jf.parent.name == "test":
            d = json.load(open(jf))
            IMG_ID = {im["file_name"]: im["id"] for im in d["images"]}
            ids = {c["name"]: c["id"] for c in d["categories"]}
            if all(n in ids for n in NAMES):
                CAT_ID, ID_SOURCE = {n: ids[n] for n in NAMES}, "Roboflow COCO export"
except Exception as e:
    log("COCO export not available:", e)
BY_SRC = {source_name(k): v for k, v in IMG_ID.items()}
matched = sum((name in IMG_ID) or (source_name(name) in BY_SRC) for _, name in FILES["test"])
log(f"ids from: {ID_SOURCE}; test images matched to COCO ids: {matched}/{len(FILES['test'])}")

# %% [markdown]
# ## 7. Preflight: one tiny epoch, so errors show in the first minutes

# %%
from ultralytics import YOLO, settings
settings.update({"wandb": False, "raytune": False})
from ultralytics.utils.torch_utils import get_num_params
cpu = DEVICE == "cpu"

def train(model, data, name, seed, epochs, deadline=None, **kw):
    m = YOLO(model)
    state = {"cut": False}
    if deadline:
        def stop_if_late(trainer):
            if time.time() > deadline:
                state["cut"] = True; trainer.stop = True
        m.add_callback("on_fit_epoch_end", stop_if_late)
    batch = BATCH
    while True:
        try:
            m.train(data=str(data), epochs=epochs, patience=PATIENCE, imgsz=IMGSZ, batch=batch, seed=seed,
                    device=DEVICE, workers=0 if cpu else 4, project=str(OUT / "train"), name=name, exist_ok=True,
                    verbose=False, plots=epochs > 1, **kw)
            break
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and batch > 4:
                batch //= 2; log("out of memory, batch ->", batch)
                import torch; torch.cuda.empty_cache(); m = YOLO(model)
            else:
                raise
    return Path(m.trainer.save_dir) / "weights" / "best.pt", batch, state["cut"], m.trainer

yml_a = build_arm("A")
best, *_ = train(MODEL, yml_a, "preflight", 0, 1, fraction=min(1.0, 64 / balance["train_images_after"]))
YOLO(str(best)).val(data=str(yml_a), split="val", imgsz=IMGSZ, device=DEVICE, workers=0 if cpu else 4, verbose=False, plots=False)
log("PREFLIGHT OK: data, training and validation work. It is now safe to close your computer.")

# %% [markdown]
# ## 8. Experiments
# Rules fixed before any result: same settings for every arm; choose on **clean validation** mAP50-95; test results are
# reported for every run (the rulebook asks for all seeds), on the full split and on the clean subset. Each run is saved as soon as it ends.
# A run that would not fit in the time budget is skipped.

# %%
# held-out distortions for a secondary robustness check: NOT the ones used in training
def held_out(im, rng):
    a = np.asarray(im.convert("RGB"), np.float32) / 255.0
    a = np.clip((a ** 1.4) * np.array([0.7, 0.95, 0.9]) + np.array([0.0, 0.05, 0.06]), 0, 1)
    out = Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.BoxBlur(1.5))
    p = WORK / "tmp.jpg"; out.save(p, quality=30)
    return Image.open(p).convert("RGB")

hard = WORK / "hard"
if hard.exists():
    shutil.rmtree(hard)
(hard / "images").mkdir(parents=True); (hard / "labels").mkdir()
rng = np.random.default_rng(99)
for dst, _ in [f for f, ok_ in zip(FILES["val"], CLEAN["val"]) if ok_]:
    held_out(Image.open(dst), rng).save(hard / "images" / (dst.stem + ".jpg"), quality=95)
    shutil.copy(EVAL / "val" / "labels" / (dst.stem + ".txt"), hard / "labels")
HARD_YML = WORK / "hard.yaml"
yaml.safe_dump({"train": str(hard / "images"), "val": str(hard / "images"), "names": NAMES}, open(HARD_YML, "w"))

def evaluate(weights, data, split, tag, half=False):
    r = YOLO(str(weights)).val(data=str(data), split=split, imgsz=IMGSZ, device=DEVICE, half=half and not cpu,
                               workers=0 if cpu else 4, plots=False, verbose=False, project=str(OUT / "eval"), name=tag, exist_ok=True)
    b = r.box
    per = {NAMES[c]: {"mAP50": float(b.ap50[i]), "mAP50-95": float(b.ap[i])} for i, c in enumerate(b.ap_class_index)}
    return {"mAP50-95": float(b.map), "mAP50": float(b.map50), "recall": float(b.mr), "precision": float(b.mp), "per_class": per}

def predictions(weights, path):
    m, rows = YOLO(str(weights)), []
    for n, (dst, original) in enumerate(FILES["test"]):
        image_id = IMG_ID.get(original, BY_SRC.get(source_name(original), n + 1 if not IMG_ID else None))
        if image_id is None:
            continue
        r = m.predict(str(dst), imgsz=IMGSZ, conf=0.001, max_det=300, device=DEVICE, verbose=False)[0]
        for (x1, y1, x2, y2), s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            rows.append({"image_id": image_id, "category_id": CAT_ID[NAMES[int(c)]],
                         "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)], "score": round(s, 5)})
    assert rows, "no predictions written: test images did not match any COCO image id"
    json.dump(rows, open(path, "w"))
    json.dump({str(d.name): o for d, o in FILES["test"]}, open(OUT / "test_file_names.json", "w"))
    return len(rows)

RESULTS = []
def save_summary():
    json.dump({"model": MODEL, "imgsz": IMGSZ, "epochs": EPOCHS, "patience": PATIENCE, "batch": BATCH, "classes": NAMES,
               "id_source": ID_SOURCE, "runs": RESULTS}, open(OUT / "results.json", "w"), indent=1)
    ok = [r for r in RESULTS if r.get("status") == "ok"]
    lines = [f"# {MODEL} results", "", "| arm | optimiser | seed | epochs | cut by time | val mAP50-95 | val mAP50 | test mAP50-95 | test mAP50 | test recall | held-out distortions val mAP50-95 | clean val mAP50-95 | clean test mAP50-95 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ok:
        lines.append(f"| {r['arm']} | {r['optim']} | {r['seed']} | {r['epochs_run']} | {r['cut_by_time']} | {r['val']['mAP50-95']:.4f} | {r['val']['mAP50']:.4f} | "
                     f"{r['test']['mAP50-95']:.4f} | {r['test']['mAP50']:.4f} | {r['test']['recall']:.4f} | {r['hard']['mAP50-95']:.4f} | {r['val_clean']['mAP50-95']:.4f} | {r['test_clean']['mAP50-95']:.4f} |")
    lines += ["", "## Ablation (mean ± std over seeds; runs cut by the time limit are left out)", "",
              "| arm | optimiser | seeds | val mAP50-95 | test mAP50-95 | clean val mAP50-95 | clean test mAP50-95 |", "|---|---|---|---|---|---|---|"]
    full = [r for r in ok if not r["cut_by_time"]]
    for arm, optim in sorted({(r["arm"], r["optim"]) for r in full}):
        rr = [r for r in full if (r["arm"], r["optim"]) == (arm, optim)]
        def f(split):
            v = [r[split]["mAP50-95"] for r in rr]
            return f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}" if len(v) > 1 else f"{v[0]:.4f} (1 seed, spread unknown)"
        lines.append(f"| {arm} | {optim} | {len(rr)} | {f('val')} | {f('test')} | {f('val_clean')} | {f('test_clean')} |")
    lines += [f"\nSubmission ids: {ID_SOURCE}"] + [f"FAILED/SKIPPED: {r['arm']} {r['optim']} seed {r['seed']}: {r['status']}" for r in RESULTS if r.get("status") != "ok"]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")

last_duration = 0
for arm, seed, optim in RUNS:
    tag = f"{Path(MODEL).stem}_{arm}_{optim}_s{seed}"
    deadline = START + TOTAL_HOURS * 3600
    if time.time() + max(600, 1.1 * last_duration) > deadline:
        RESULTS.append({"arm": arm, "seed": seed, "optim": optim, "status": "skipped: not enough time"}); save_summary(); continue
    t0 = time.time()
    try:
        log("TRAIN", tag)
        yml = build_arm(arm)
        best, batch, cut, trainer = train(MODEL, yml, tag, seed, EPOCHS, deadline=deadline - 900, **OPTIMS[optim])
        keep = OUT / "weights"; keep.mkdir(exist_ok=True)
        shutil.copy(best, keep / f"{tag}.pt")
        res = {"arm": arm, "seed": seed, "optim": optim, "tag": tag, "status": "ok", "batch": batch, "cut_by_time": cut,
               "epochs_run": trainer.epoch + 1, "train_hours": round((time.time() - t0) / 3600, 2),
               "val": evaluate(best, yml, "val", tag + "_val"), "test": evaluate(best, yml, "test", tag + "_test"),
               "val_clean": evaluate(best, CLEAN_YML, "val", tag + "_valc"), "test_clean": evaluate(best, CLEAN_YML, "test", tag + "_testc"),
               "hard": evaluate(best, HARD_YML, "val", tag + "_hard"),
               "val_fp16": evaluate(best, yml, "val", tag + "_fp16", half=True)["mAP50-95"]}
        res["n_predictions"] = predictions(best, OUT / f"predictions_{tag}.json")
        RESULTS.append(res)
        log(tag, "val mAP50-95", round(res["val"]["mAP50-95"], 4), "test", round(res["test"]["mAP50-95"], 4))
    except Exception as e:
        traceback.print_exc()
        RESULTS.append({"arm": arm, "seed": seed, "optim": optim, "status": f"error: {e}"})
    last_duration = time.time() - t0
    save_summary()

# %% [markdown]
# ## 9. Best model by validation: ONNX export, size, parameters, FLOPs, submission file

# %%
ok = [r for r in RESULTS if r["status"] == "ok"]
assert ok, "no run succeeded: read the errors above"
top = max(ok, key=lambda r: r["val_clean"]["mAP50-95"])
tag = top["tag"]
w = OUT / "weights" / f"{tag}.pt"
shutil.copy(OUT / f"predictions_{tag}.json", OUT / "TEAM_predictions.json")
m = YOLO(str(w))
def gflops(model):                       # measured with thop at the input size (2 x multiply-adds)
    import copy, torch, thop
    net = copy.deepcopy(model).cpu().float().eval()
    return thop.profile(net, inputs=[torch.zeros(1, 3, IMGSZ, IMGSZ)], verbose=False)[0] * 2 / 1e9
info = {"best_run": tag, "params": int(get_num_params(m.model)), "GFLOPs": float(gflops(m.model)), "MACs_G": float(gflops(m.model)) / 2,
        "pt_MB": round(w.stat().st_size / 1e6, 2), "val_fp32": top["val"]["mAP50-95"], "val_fp16_on_gpu_proxy": top["val_fp16"]}
try:
    onnx = m.export(format="onnx", imgsz=IMGSZ, opset=12, device="cpu", simplify=True)
    info["onnx"] = Path(onnx).name; info["onnx_MB"] = round(Path(onnx).stat().st_size / 1e6, 2)
except Exception as e:
    info["onnx_error"] = str(e)
json.dump(info, open(OUT / "model_info.json", "w"), indent=1)
(OUT / "versions.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)
log(json.dumps(info, indent=1))
print((OUT / "summary.md").read_text(encoding="utf-8"))
log("DONE")
