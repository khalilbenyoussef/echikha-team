"""Build the step-4 test fixture underwater/data/standin_abl/ from the 90-image stand-in (git-ignored, ~8 MB):
train_noext.txt (2/3 of train listed, like UW-prepared's), 8 cp_* copies (image + label) and a coco_test.json at
2x the test image size (Roboflow-style category id 0 + classes by name), so SUBSET noext / nocp and the
submission rescaling can be tested without the real dataset.

    .venv/Scripts/python underwater/benchmark/tests/make_standin_abl.py
"""
import json
import shutil
from pathlib import Path

from PIL import Image

DATA = Path(__file__).resolve().parents[2] / "data"
src, root = DATA / "standin", DATA / "standin_abl"
shutil.rmtree(root, ignore_errors=True)
shutil.copytree(src, root)
tr = sorted((root / "train/images").iterdir())
for p in tr[:8]:
    shutil.copy2(p, p.with_name("cp_" + p.name))
    lbl = root / "train/labels" / (p.stem + ".txt")
    shutil.copy2(lbl, lbl.with_name("cp_" + lbl.name))
tr = sorted((root / "train/images").iterdir())
keep = [p for i, p in enumerate(tr) if i % 3 != 0]
(root / "train_noext.txt").write_text("".join(f"./train/images/{p.name}\n" for p in keep))
names = [ln.strip("- \n") for ln in open(root / "data.yaml") if ln.startswith("- ")]
cats = [{"id": 0, "name": "standin", "supercategory": "none"}] + \
       [{"id": i + 1, "name": n, "supercategory": "standin"} for i, n in enumerate(names)]
imgs, anns = [], []
for k, p in enumerate(sorted((root / "test/images").iterdir())):
    w, h = Image.open(p).size
    W, H = 2 * w, 2 * h
    imgs.append({"id": 100 + k, "file_name": p.name, "width": W, "height": H})
    for line in (root / "test/labels" / (p.stem + ".txt")).read_text().splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c, nums = int(v[0]), list(map(float, v[1:]))
        if len(nums) == 4:
            xc, yc, bw, bh = nums
        else:
            xs, ys = nums[0::2], nums[1::2]
            xc, yc, bw, bh = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)
        x, y, bw, bh = (xc - bw / 2) * W, (yc - bh / 2) * H, bw * W, bh * H
        anns.append({"id": len(anns) + 1, "image_id": 100 + k, "category_id": c + 1, "bbox": [x, y, bw, bh],
                     "area": bw * bh, "iscrowd": 0})
(root / "coco_test.json").write_text(json.dumps({"images": imgs, "annotations": anns, "categories": cats}))
print(f"{root}: {len(tr)} train ({len(keep)} in train_noext.txt, 8 cp_*), {len(imgs)} test images in coco_test.json")
