"""Dataset helpers shared by every benchmark notebook (single source of truth).

Handles the two Roboflow export layouts:
  YOLO : <root>/data.yaml + <root>/{train,valid,test}/{images,labels}/      (labels: box or polygon lines)
  COCO : <root>/{train,valid,test}/_annotations.coco.json + images in the same folder
Converted copies are always written to a NEW folder (images are symlinked / hard-linked / copied);
the source dataset (read-only on Kaggle) is never modified.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "valid", "test", "test_unseen")
SPLIT_ALIASES = {"train": ("train",), "valid": ("valid", "val", "validation"), "test": ("test",),
                 "test_unseen": ("test_unseen",)}
# (split, results-json key) scored by every runner. test_unseen (optional): the dataset's own extra test split (in
# UW-prepared: 242 of the 532 test images, by its name the unseen-scene ones); evaluated when present, never trained on.
EVAL_SPLITS = (("valid", "val"), ("test", "test"), ("test_unseen", "test_unseen"))
COCO_JSON = "_annotations.coco.json"


# ----------------------------------------------------------------------------------------------------------
# small utilities
def _yaml_load(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _yaml_dump(obj, path):
    import yaml
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)


def list_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def link_or_copy(src, dst):
    """symlink -> hard link -> copy (Windows without developer mode cannot symlink)."""
    src, dst = Path(src).resolve(), Path(dst)
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    for fn in (os.symlink, os.link):
        try:
            fn(src, dst)
            return
        except (OSError, NotImplementedError, AttributeError):
            pass
    shutil.copy2(src, dst)


def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def image_size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size  # (w, h)


def norm_name(s):
    return str(s).strip().lower()


# ----------------------------------------------------------------------------------------------------------
# locating the dataset
def _looks_like_root(p: Path):
    if (p / "data.yaml").is_file():
        return True
    return any((p / s / COCO_JSON).is_file() for a in SPLIT_ALIASES.values() for s in a)


def _fresh_cache(work_dir, source):
    """Conversion caches (smoke subset, YOLO/COCO copies) are reused only for the same source dataset: running
    SMOKE=True then SMOKE=False in one session, or another dataset, must never reuse stale ground truth."""
    work_dir = Path(work_dir)
    stamp = work_dir / "source.txt"
    if work_dir.exists() and (not stamp.is_file() or stamp.read_text(encoding="utf-8") != source):
        print(f"[dataset] cache {work_dir} was built from another dataset -> rebuilding")
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    stamp.write_text(source, encoding="utf-8")
    return work_dir


def find_dataset(data_root=None, search_roots=("/kaggle/input",), prefer=None, max_depth=6):
    """Return the dataset root. Uses data_root if it holds data.yaml or <split>/_annotations.coco.json,
    otherwise searches data_root and search_roots for one (the CONFIG path may be wrong on another account).
    `prefer`: substring (e.g. dataset version "A") used to pick among several candidates."""
    if data_root and _looks_like_root(Path(data_root)):
        return Path(data_root)
    roots = [Path(r) for r in ([data_root] if data_root else []) + list(search_roots) if r and Path(r).exists()]
    found = []
    for r in roots:
        for dirpath, dirnames, filenames in os.walk(r):
            depth = len(Path(dirpath).relative_to(r).parts)
            if depth >= max_depth:
                dirnames[:] = []
            if "data.yaml" in filenames:
                found.append(Path(dirpath))
            elif COCO_JSON in filenames and Path(dirpath).name.lower() in sum(SPLIT_ALIASES.values(), ()):
                found.append(Path(dirpath).parent)
    found = sorted(set(found), key=lambda p: (len(p.parts), str(p)))
    if not found:
        raise FileNotFoundError(f"no data.yaml or {COCO_JSON} under {[str(r) for r in roots]}")
    if data_root and Path(data_root).exists():  # DATA_ROOT one level too high: keep what is under it
        under = [p for p in found if Path(data_root).resolve() in p.resolve().parents]
        found = under or found
    if len(found) > 1:
        print("[dataset] several candidates:", *[f"  {p}" for p in found], sep="\n")
        if prefer:
            pref = [p for p in found if str(prefer).lower() in str(p).lower()]
            if pref:
                found = pref
    print(f"[dataset] using {found[0]}" + ("" if data_root is None else f" (CONFIG DATA_ROOT was {data_root})"))
    return found[0]


# ----------------------------------------------------------------------------------------------------------
# reading class lists
def coco_categories(coco):
    """[(id, name)] sorted by id, without Roboflow's super-category: the category named as the
    'supercategory' of the others that carries no annotation (Roboflow exports it with id 0)."""
    cats = sorted(coco.get("categories", []), key=lambda c: c["id"])
    used = {a["category_id"] for a in coco.get("annotations", [])}
    supers = {c.get("supercategory") for c in cats}
    keep = [c for c in cats if not (c["name"] in supers and c["id"] not in used and len(cats) > 1)]
    return [(c["id"], c["name"]) for c in keep]


def yaml_names(data_yaml):
    names = _yaml_load(data_yaml).get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    return [str(n) for n in names] if names else []


class DatasetInfo:
    """What is on disk: formats present, class names, per-split folders."""

    def __init__(self, root):
        self.root = Path(root)
        self.data_yaml = self.root / "data.yaml" if (self.root / "data.yaml").is_file() else None
        self.splits = {}
        for split, aliases in SPLIT_ALIASES.items():
            for a in aliases:
                d = self.root / a
                if d.is_dir():
                    img_dir = d / "images" if (d / "images").is_dir() else d
                    lbl_dir = d / "labels" if (d / "labels").is_dir() else None
                    coco = d / COCO_JSON if (d / COCO_JSON).is_file() else None
                    self.splits[split] = {"dir": d, "images": img_dir, "labels": lbl_dir, "coco": coco}
                    break
        self.has_yolo = self.data_yaml is not None and any(s["labels"] for s in self.splits.values())
        self.has_coco = any(s["coco"] for s in self.splits.values())
        if self.data_yaml:
            self.names = yaml_names(self.data_yaml)
        elif self.has_coco:
            first = next(s["coco"] for s in self.splits.values() if s["coco"])
            self.names = [n for _, n in coco_categories(json.loads(Path(first).read_text(encoding="utf-8")))]
        else:
            self.names = []
        if not self.splits:
            raise FileNotFoundError(f"no train/valid/test folder in {self.root}")

    @property
    def formats(self):
        return [f for f, ok in (("yolo", self.has_yolo), ("coco", self.has_coco)) if ok]

    def __repr__(self):
        return f"DatasetInfo({self.root}, formats={self.formats}, splits={list(self.splits)}, nc={len(self.names)})"


# ----------------------------------------------------------------------------------------------------------
# YOLO label parsing
def read_yolo_labels(txt):
    """[(cls, xc, yc, w, h)] normalised; polygon lines (YOLO-seg) are reduced to their bounding box."""
    out = []
    p = Path(txt)
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c, nums = int(float(v[0])), [float(x) for x in v[1:]]
        if len(nums) == 4:
            xc, yc, w, h = nums
        else:  # polygon x1 y1 x2 y2 ...
            xs, ys = nums[0::2], nums[1::2]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            xc, yc, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        out.append((c, xc, yc, w, h))
    return out


# ----------------------------------------------------------------------------------------------------------
# conversions (always into a fresh output folder)
def _coco_skeleton(names, first_id):
    cats = []
    if first_id > 0:  # Roboflow style: id 0 is a super-category without annotations
        cats.append({"id": 0, "name": "objects", "supercategory": "none"})
    cats += [{"id": first_id + i, "name": n, "supercategory": "objects" if first_id > 0 else "none"}
             for i, n in enumerate(names)]
    return {"info": {"description": "converted by benchmark/src/common/dataset.py"}, "licenses": [],
            "images": [], "annotations": [], "categories": cats}


def yolo_to_coco(info: DatasetInfo, out_root, first_id=1, splits=SPLITS):
    """Write <out_root>/<split>/_annotations.coco.json (+ images linked next to it, Roboflow COCO layout).
    Category ids are first_id + yolo_class (first_id=1 adds the Roboflow-style super-category id 0)."""
    out_root = Path(out_root)
    for split in splits:
        s = info.splits.get(split)
        if not s or not s["labels"]:
            continue
        coco, ann_id = _coco_skeleton(info.names, first_id), 1
        dst = out_root / split
        dst.mkdir(parents=True, exist_ok=True)
        for img_id, img in enumerate(list_images(s["images"])):
            w, h = image_size(img)
            link_or_copy(img, dst / img.name)
            coco["images"].append({"id": img_id, "file_name": img.name, "width": w, "height": h})
            for c, xc, yc, bw, bh in read_yolo_labels(s["labels"] / f"{img.stem}.txt"):
                x, y, bw, bh = (xc - bw / 2) * w, (yc - bh / 2) * h, bw * w, bh * h
                x, y = max(0.0, x), max(0.0, y)
                bw, bh = min(bw, w - x), min(bh, h - y)
                if bw <= 0 or bh <= 0:
                    continue
                coco["annotations"].append({"id": ann_id, "image_id": img_id, "category_id": first_id + c,
                                            "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                                            "area": round(bw * bh, 2), "iscrowd": 0, "segmentation": []})
                ann_id += 1
        (dst / COCO_JSON).write_text(json.dumps(coco), encoding="utf-8")
        print(f"[yolo->coco] {split}: {len(coco['images'])} images, {len(coco['annotations'])} boxes")
    return out_root


def coco_to_yolo(info: DatasetInfo, out_root, splits=SPLITS):
    """Write <out_root>/<split>/{images,labels} + data.yaml from the COCO jsons (class order = info.names)."""
    out_root = Path(out_root)
    name_to_idx = {norm_name(n): i for i, n in enumerate(info.names)}
    for split in splits:
        s = info.splits.get(split)
        if not s or not s["coco"]:
            continue
        coco = json.loads(Path(s["coco"]).read_text(encoding="utf-8"))
        id_to_idx = {cid: name_to_idx[norm_name(n)] for cid, n in coco_categories(coco) if norm_name(n) in name_to_idx}
        anns = {}
        for a in coco["annotations"]:
            anns.setdefault(a["image_id"], []).append(a)
        (out_root / split / "images").mkdir(parents=True, exist_ok=True)
        (out_root / split / "labels").mkdir(parents=True, exist_ok=True)
        for im in coco["images"]:
            src = Path(s["coco"]).parent / im["file_name"]
            link_or_copy(src, out_root / split / "images" / Path(im["file_name"]).name)
            w, h = im["width"], im["height"]
            lines = []
            for a in anns.get(im["id"], []):
                if a["category_id"] not in id_to_idx:
                    continue
                x, y, bw, bh = a["bbox"]
                lines.append(f"{id_to_idx[a['category_id']]} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
            (out_root / split / "labels" / f"{Path(im['file_name']).stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        print(f"[coco->yolo] {split}: {len(coco['images'])} images")
    _yaml_dump({"names": list(info.names), "nc": len(info.names)}, out_root / "data.yaml")
    return out_root


def write_yolo_yaml(info: DatasetInfo, out_path):
    """data.yaml with absolute split paths (Roboflow's '../train/images' entries break outside its layout)."""
    if not info.has_yolo:
        raise ValueError("dataset has no YOLO labels; run coco_to_yolo first")
    d = {"path": str(info.root.resolve()), "names": {i: n for i, n in enumerate(info.names)}}
    for split, key in (("train", "train"), ("valid", "val"), ("test", "test")):
        if split in info.splits:
            d[key] = str(info.splits[split]["images"].resolve())
    if "val" not in d:
        d["val"] = d.get("test", d["train"])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    _yaml_dump(d, out_path)
    return Path(out_path)


def make_subset(info: DatasetInfo, out_root, n=None, seed=0):
    """Smoke subset: n = {'train': 50, 'valid': 20, 'test': 20}. Copies whatever formats exist."""
    n = n or {"train": 50, "valid": 20, "test": 20}
    out_root, rng = Path(out_root), random.Random(seed)
    if info.data_yaml:
        _yaml_dump({"names": list(info.names), "nc": len(info.names)}, out_root / "data.yaml")
    for split, s in info.splits.items():
        imgs = list_images(s["images"])
        pick = sorted(rng.sample(imgs, min(n.get(split, 20), len(imgs))))
        if s["labels"]:
            for img in pick:
                link_or_copy(img, out_root / split / "images" / img.name)
                lbl = s["labels"] / f"{img.stem}.txt"
                dst = out_root / split / "labels" / f"{img.stem}.txt"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(lbl, dst) if lbl.is_file() else dst.write_text("")
        if s["coco"]:
            coco = json.loads(Path(s["coco"]).read_text(encoding="utf-8"))
            keep_names = {p.name for p in pick}
            imgs_c = [im for im in coco["images"] if Path(im["file_name"]).name in keep_names]
            ids = {im["id"] for im in imgs_c}
            coco["images"], coco["annotations"] = imgs_c, [a for a in coco["annotations"] if a["image_id"] in ids]
            for im in imgs_c:
                link_or_copy(Path(s["coco"]).parent / im["file_name"], out_root / split / Path(im["file_name"]).name)
            (out_root / split).mkdir(parents=True, exist_ok=True)
            (out_root / split / COCO_JSON).write_text(json.dumps(coco), encoding="utf-8")
        print(f"[subset] {split}: {len(pick)} images")
    return out_root


# ----------------------------------------------------------------------------------------------------------
# sanity checks
def sanity_checks(info: DatasetInfo, strict=False, hash_check=True):
    """Counts per split, class order everywhere, label problems, images shared between splits (MD5).
    Raises on a class-NAME mismatch (comparisons would be meaningless); returns a report dict."""
    rep = {"root": str(info.root), "formats": info.formats, "names": list(info.names), "splits": {}, "problems": []}
    nc = len(info.names)
    if nc == 0:
        raise ValueError("no class names found (data.yaml 'names' or COCO categories)")
    for split, s in info.splits.items():
        imgs = list_images(s["images"])
        r = {"images": len(imgs)}
        if s["labels"]:
            lbls = {p.stem for p in Path(s["labels"]).glob("*.txt")}
            inst, empty, missing, bad = Counter(), 0, 0, 0
            for img in imgs:
                if img.stem not in lbls:
                    missing += 1
                    continue
                rows = read_yolo_labels(s["labels"] / f"{img.stem}.txt")
                empty += not rows
                for c, xc, yc, w, h in rows:
                    if not 0 <= c < nc or w <= 0 or h <= 0:
                        bad += 1
                    else:
                        inst[info.names[c]] += 1
            r.update(label_files=len(lbls), missing_labels=missing, empty_labels=empty, bad_boxes=bad,
                     instances={n: inst.get(n, 0) for n in info.names})
            if bad:
                rep["problems"].append(f"{split}: {bad} boxes with class id out of range or zero size")
        if s["coco"]:
            coco = json.loads(Path(s["coco"]).read_text(encoding="utf-8"))
            cnames = [n for _, n in coco_categories(coco)]
            r["coco_images"], r["coco_boxes"] = len(coco["images"]), len(coco["annotations"])
            if [norm_name(n) for n in cnames] != [norm_name(n) for n in info.names]:
                if sorted(map(norm_name, cnames)) != sorted(map(norm_name, info.names)):
                    raise ValueError(f"{split}: COCO classes {cnames} != data.yaml classes {info.names}")
                rep["problems"].append(f"{split}: COCO class ORDER differs from data.yaml (names match; "
                                       "the evaluator matches by name, so scores stay valid)")
            if "instances" not in r:
                id2n = dict(coco_categories(coco))
                cnt = Counter(id2n.get(a["category_id"]) for a in coco["annotations"])
                r["instances"] = {n: cnt.get(n, 0) for n in cnames}
        rep["splits"][split] = r
    if hash_check:
        hashes = {split: {file_md5(p): p.name for p in list_images(s["images"])} for split, s in info.splits.items()}
        if "test_unseen" in hashes and "test" in hashes:  # expected: a subset of test, not a leak
            rep["test_unseen_in_test"] = len(set(hashes["test_unseen"]) & set(hashes["test"]))
        for a, b in (("train", "test"), ("train", "valid"), ("valid", "test"), ("train", "test_unseen"),
                     ("valid", "test_unseen")):
            if a in hashes and b in hashes:
                shared = set(hashes[a]) & set(hashes[b])
                rep[f"shared_{a}_{b}"] = len(shared)
                if shared:
                    ex = [hashes[b][h] for h in list(shared)[:3]]
                    rep["problems"].append(f"{len(shared)} identical images in {a} and {b} (e.g. {ex})")
    # print a compact summary
    print(f"[sanity] {info}")
    print(f"[sanity] classes ({nc}): {info.names}")
    for split, r in rep["splits"].items():
        extra = {k: v for k, v in r.items() if k != "instances"}
        print(f"[sanity] {split:5s} {extra}")
        if "instances" in r:
            print(f"[sanity]       instances: {r['instances']}")
    if "test_unseen_in_test" in rep:
        print(f"[sanity] test_unseen: {rep['test_unseen_in_test']} of its images are also in test (expected: a subset)")
    for p in rep["problems"]:
        print("[sanity] WARNING:", p)
    if strict and rep["problems"]:
        raise ValueError("sanity check failed (strict=True): " + "; ".join(rep["problems"]))
    return rep


def prepare(data_root, work_dir, need=("yolo",), smoke=False, smoke_n=None, prefer=None, strict=False,
            search_roots=("/kaggle/input",)):
    """One call for the notebooks: locate -> (smoke subset) -> sanity checks -> conversions.
    Returns dict(info, yolo_yaml, coco_root, report, source_root). `need` is a subset of {"yolo", "coco"}.
    source_root = the located dataset root (UW-prepared/: train_noext.txt, coco_test.json), also in SMOKE mode.
    Caches go to work_dir/smoke or work_dir/full and are rebuilt when the source dataset changes."""
    root = find_dataset(data_root, search_roots=search_roots, prefer=prefer)
    work_dir = _fresh_cache(Path(work_dir) / ("smoke" if smoke else "full"), str(Path(root).resolve()))
    info = DatasetInfo(root)
    report = sanity_checks(info, strict=strict)
    if smoke:
        sub = work_dir / "data_smoke"
        if not sub.exists():
            make_subset(info, sub, smoke_n)
        info = DatasetInfo(sub)
        sanity_checks(info, hash_check=False)
    out = {"info": info, "report": report, "yolo_yaml": None, "coco_root": None, "source_root": Path(root)}
    if "yolo" in need:
        yinfo = info
        if not info.has_yolo:
            yinfo = DatasetInfo(coco_to_yolo(info, work_dir / "data_yolo"))
        out["yolo_yaml"] = write_yolo_yaml(yinfo, work_dir / "data_yolo.yaml")
        out["yolo_info"] = yinfo
    # COCO ground truth is always built: the common evaluator scores every model against it
    if info.has_coco and all(s["coco"] for s in info.splits.values()):
        out["coco_root"] = info.root
    else:
        dst = work_dir / "data_coco"
        if not (dst / "train" / COCO_JSON).is_file():
            yolo_to_coco(info, dst)
        out["coco_root"] = dst
    out["preproc"] = {"name": "none"}
    return out


def apply_preproc(data, preproc, work_dir, workers=None, examples_dir=None, n_examples=3):
    """PREPROC = "uw": corrected copies of EVERY split (train, valid, test) of the YOLO layout, cached in
    work_dir/data_uw[_smoke]/, used for training AND prediction. File names and image sizes are unchanged and the
    labels are linked, so the COCO ground truth (left untouched) and the evaluator still match by file name.
    The cache is rebuilt when the correction parameters change. Returns the updated `data` dict."""
    if preproc in (None, "", "none"):
        data["preproc"] = {"name": "none"}
        return data
    if preproc != "uw":
        raise ValueError(f'PREPROC must be "none" or "uw", got {preproc!r}')
    if not data.get("yolo_info"):
        raise ValueError('PREPROC="uw" needs the YOLO layout (prepare(..., need=("yolo",)))')
    from . import underwater as uw
    import time as _time
    src = data["yolo_info"]
    smoke = "data_smoke" in str(src.root) or "data_smoke" in str(data["info"].root)
    root = Path(work_dir) / ("data_uw_smoke" if smoke else "data_uw")
    params = {"name": uw.NAME, **uw.PARAMS, "source": str(src.root)}
    stamp = root / "uw_params.json"
    if root.exists() and (not stamp.is_file() or json.loads(stamp.read_text(encoding="utf-8")) != params):
        print(f"[preproc] parameters or source changed -> rebuilding {root}")
        shutil.rmtree(root)
    t0 = _time.time()
    report = {"name": "uw", "description": uw.NAME, "params": dict(uw.PARAMS), "cache": str(root), "splits": {}}
    for split, s in src.splits.items():
        st = uw.correct_dir(s["images"], root / split / "images", workers=workers)
        if s["labels"]:
            for lbl in Path(s["labels"]).glob("*.txt"):
                link_or_copy(lbl, root / split / "labels" / lbl.name)
        report["splits"][split] = st
        print(f"[preproc] uw {split:5s}: {st['images']} images ({st['corrected']} new), "
              f"correct() p50 {st.get('p50_ms', '-')} ms/image, {st['workers']} threads")
    _yaml_dump({"names": list(src.names), "nc": len(src.names)}, root / "data.yaml")
    stamp.write_text(json.dumps(params, indent=2), encoding="utf-8")
    uinfo = DatasetInfo(root)
    report["total_s"] = round(_time.time() - t0, 1)
    # per-split timings above run in parallel threads (contention): also time correct() alone, one image at a time
    first = "test" if "test" in src.splits else next(iter(src.splits))
    report["bench_cpu_sequential"] = uw.bench(src.splits[first]["images"], n=30, repeat=2)
    print(f"[preproc] correct() alone: {report['bench_cpu_sequential']}")
    if examples_dir and n_examples and "test" in src.splits:
        report["examples"] = [p.name for p in uw.save_examples(src.splits["test"]["images"], examples_dir, n_examples)]
        print(f"[preproc] before/after examples -> {examples_dir}")
    data = dict(data, info=uinfo, yolo_info=uinfo, yolo_yaml=write_yolo_yaml(uinfo, Path(work_dir) / "data_uw.yaml"),
                preproc=report)
    return data


SUBSETS = ("all", "noext", "nocp")


def apply_subset(data, subset, work_dir):
    """Data ablations (from teammate's notebook 04), on the TRAIN split only (val/test untouched):
      "noext": train without the external Seaclear images = only the files listed in <root>/train_noext.txt
      "nocp" : train without the copy-paste images = every train image whose name does not start with "cp_"
    Writes an image-list file (Ultralytics finds each label via /images/ -> /labels/) and a data.yaml whose train
    entry points at it; nothing is copied. Applied after apply_preproc, so UW-Enh copies are filtered the same way.
    Raises (never falls back to the full train set) when the list file or the cp_ files are missing."""
    if subset in (None, "", "all"):
        data["subset"] = {"name": "all"}
        return data
    if subset not in SUBSETS:
        raise ValueError(f"SUBSET must be one of {SUBSETS}, got {subset!r}")
    yinfo = data.get("yolo_info")
    if not yinfo or "train" not in yinfo.splits:
        raise ValueError(f'SUBSET="{subset}" needs the YOLO layout with a train split')
    imgs = list_images(yinfo.splits["train"]["images"])
    src = Path(data.get("source_root") or yinfo.root)
    rep = {"name": subset, "train_before": len(imgs)}
    if subset == "noext":
        lst = src / "train_noext.txt"
        if not lst.is_file():
            raise FileNotFoundError(f'SUBSET="noext" needs train_noext.txt in the dataset root; not found in {src}')
        listed = {Path(line.strip()).name for line in lst.read_text(encoding="utf-8").splitlines() if line.strip()}
        keep = [p for p in imgs if p.name in listed]
        src_train = DatasetInfo(src).splits.get("train")
        n_src = {p.name for p in list_images(src_train["images"])} if src_train else set()
        rep.update(list_file=lst.name, listed=len(listed), listed_not_in_train=len(listed - n_src) if n_src else None,
                   rule="keep the train images listed in train_noext.txt (= without the Seaclear images)")
        if rep["listed_not_in_train"]:
            print(f"[subset] WARNING: {rep['listed_not_in_train']} names of {lst.name} are not in {src}/train")
    else:
        keep = [p for p in imgs if not p.name.startswith("cp_")]
        rep["rule"] = 'drop the train images whose name starts with "cp_" (copy-paste balancing)'
        if len(keep) == len(imgs):
            raise ValueError(f'SUBSET="nocp": no cp_* image in {yinfo.splits["train"]["images"]}: nothing to remove')
    if not keep or len(keep) == len(imgs):
        raise ValueError(f'SUBSET="{subset}" would keep {len(keep)} of {len(imgs)} train images: check the dataset')
    rep.update(train_after=len(keep), removed=len(imgs) - len(keep))
    smoke = "data_smoke" in str(yinfo.root) or "data_smoke" in str(data["info"].root)
    tag = f"{subset}{'_uw' if 'data_uw' in str(yinfo.root) else ''}{'_smoke' if smoke else ''}"
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    lst_out = work_dir / f"train_{tag}.txt"
    tmp = lst_out.with_suffix(".tmp")
    tmp.write_text("".join(f"{p}\n" for p in keep), encoding="utf-8")
    os.replace(tmp, lst_out)
    d = _yaml_load(data["yolo_yaml"])
    d["train"] = str(lst_out)
    yaml_out = work_dir / f"data_{tag}.yaml"
    _yaml_dump(d, yaml_out)
    rep.update(list=str(lst_out), yaml=str(yaml_out))
    print(f"[subset] {subset}: train {len(keep)} of {len(imgs)} images ({rep['removed']} removed; {rep['rule']})")
    return dict(data, yolo_yaml=yaml_out, subset=rep)
