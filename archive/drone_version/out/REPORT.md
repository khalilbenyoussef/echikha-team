# SmallTrash-Net: smoke test report (GREENATHON 1.0, ENSIT)

## TL;DR
- **The dataset in `./data/Data` is not the one described in the brief** (~10k georeferenced images, COCO polygons, 19 subclasses).
  It is a Roboflow export (`base-kqfkj` v4): **3,676 images, already tiled to 640×640**, YOLO-seg polygons, **7 classes, no subclasses, no GPS**.
- **The official train/valid/test split leaks.** 88% of the `valid/` images (90% of `test/`) have overlapping crops of the
  *same frame* in `train/`, and 100% share a video sequence with it. The notebook now pools all images and re-splits by
  sequence: **3,123 train / 549 val (14.9%), 48 groups, 0 shared**.
- **The pipeline runs end to end on your real data** (load, split, tile, train, val, official-valid comparison,
  SAHI on stitched 4K frames, ONNX opset 12). Last run: all 28 cells OK (CPU, see §4 for why).
- **Kaggle:** `SmallTrash_Net_Kaggle.ipynb` is ready (yolo26s, 120 epochs, batch 32). Expect **~3,672 tiles, ~0.3 GB**:
  far below 60 GB, so JPEG quality and NEG_RATIO stay as they are.
- `images.zip` + `Train/Test.csv` are **medical ultrasound scans**, not drone images; the litter detector has no signal there (AUC 0.47).

---

## 1. Dataset facts (measured on the files)

| | |
|---|---|
| Format | YOLO-seg polygons (`class x1 y1 x2 y2 …`, normalised), 10–158 points per object. Converted to boxes. |
| Images | 3,676, all **640×640** (train 2,946 / valid 551 / test 179). 0 corrupt, 0 coordinates outside the image, 0 bad class ids |
| Objects | 7,921 (1 box < 2 px dropped). 32 images have no object. Median 1 object per image, p90 5, max 24 |
| Duplicates | 27 positions with Roboflow augmented copies (flipped etc., 30 extra files; 11 straddle official splits). 1 duplicated label line (`frame_3069_patch_0_0`) |

**Classes** (names from `data.yaml`, including the `Cardboar` typo):

| Class | Objects | Share | Median box (px) | Our train / val |
|---|---|---|---|---|
| Plastic | 3,898 | 49.2% | 124 | 3,354 / 540 |
| Fabrics | 991 | 12.5% | 151 | 924 / 67 |
| Other | 786 | 9.9% | 108 | 708 / 78 |
| Glass | 757 | 9.6% | 174 | 652 / 105 |
| Cardboar | 559 | 7.1% | 125 | 482 / 77 |
| Metal | 528 | 6.7% | 149 | 486 / 42 |
| Wood | 402 | 5.1% | 212 | 331 / 71 |

**Box size** (longest side at native tile resolution): p10 = 52 px, median = 135 px, p90 = 269 px.
Only **0.7% of boxes are < 32 px** and 15% are < 64 px (COCO size buckets: 1.7% small / 39.6% medium / 58.6% large).

**Where images come from.** The file names encode it (`<original>_jpg.rf.<hash>.jpg`):

| Family | Images | Original name | Source |
|---|---|---|---|
| `frame` | 2,537 | `frame_<N>_patch_<x>_<y>` | 553 frames of 4K video (3840×1920); crops at pixel (x, y) on a 320 or 590 px stride, so they overlap |
| `dji` | 872 | `renamed_DJI_<id>_tile_<r>_<c>` | 64 DJI photos (up to 3840×2880), 320 px stride (pixel-identical overlaps, verified) |
| `num` | 267 | `<N>` | stand-alone images |

**Groups (`group_of`).** There is no beach name or GPS; the README only says "Mahdia Governorate". Consecutive frames
(median 9 frame numbers apart) show the same spot, so a group is a **sequence**:
- video frames chained while the frame-number gap is ≤ 60: 27 groups
- DJI photos chained while the gap is ≤ 4: 7 runs
- stand-alone images in blocks of 20 ids: 14 groups

That gives **48 groups**, the largest holding 12% of all images.

## 2. What changed in the notebook, and why
Original kept as `SmallTrash_Net_Kaggle.orig.ipynb`.

1. **`group_of()`**. The old default (`img_path.parent.name`) returns `"images"` for every file here. That means fewer than 5 groups, which falls back to a random split, which leaks.
   It is replaced by `parse_name()` + `make_group_of()` (sequence chaining, see §1). Unknown naming falls back to the beach folder, else one group per image.
2. **Loader**
   - Label path built from path parts. The old `str.replace("/images/", "/labels/")` finds **no labels on Windows**.
   - Image size read from the header with PIL instead of decoding every image with `cv2`.
   - Boxes clipped to the image; degenerate boxes, malformed lines and unknown class ids are counted and dropped.
   - Class order taken from `data.yaml`, so class ids stay stable even in subsets.
3. **Split**
   - All official folders are pooled, because they leak.
   - Group split: the best of 300 random group splits, scored on validation image share and per-class share.
   - Asserts that train and val share no group; Roboflow's augmented copies are removed from val; `split.csv` is saved.
4. **Tiling**
   - Images ≤ 640 px are **copied byte-for-byte**, with no JPEG re-encoding.
   - Empty images are **kept**: they are curated negatives, and the old rule would have dropped about 80% of them.
   - New disk and tile estimate with a > 60 GB warning, plus a guard that `WORK` is not inside the dataset.
5. **New cells**
   - tile check (`check_tiles.jpg`)
   - per-class **mAP50 and mAP50-95** with validation object counts
   - **score on the official `valid/`** (all / seen in our train / unseen), to show the leak
6. **SAHI on full frames.** Validation patches are **stitched back into their 4K frame or DJI photo** using the offsets in
   their names, and ground-truth boxes cut at patch borders are merged. Inference runs on 2 video frames + 1 DJI photo.
   This uses the *full* validation split, so it works with `SUBSET` too. Images are saved as `sahi_*.jpg`
   (green = ground truth, red = prediction), with recall and precision at IoU 0.5 in the title.
7. **Devices.** CPU fallback; the old cell crashed with `device=0` when there is no GPU. SAHI no longer hard-codes `cuda:0`. New `WORKERS` setting.
8. **Export.**
   - `nms=None` is now explicit. YOLO26's NMS-free head needs TensorRT ≥ 8.5 (`Mod` operator), and JetPack 4 ships **TensorRT 8.2**,
     so the ONNX output is `1×(4+nc)×8400` and **NMS runs after inference**.
   - Checks: no `Mod`/`TopK`/`NonMaxSuppression` operator in the graph, and identical `.pt` vs `.onnx` boxes on validation tiles (IoU 1.000).
9. **`SINGLE_CLASS = False`** option: `True` maps every class to `"litter"` (overrides `CLASS_LEVEL`).
10. Tools:
    - `make_smoketest.py` builds `smoketest.ipynb` / `localtrain.ipynb` from the Kaggle notebook (only an overrides cell differs).
    - `predict_presence.py` does image-level prediction with ONNX + onnxruntime (no torch).

## 3. Kaggle settings and estimates
- `DATA_ROOT=/kaggle/input/tun-med-mar-uav-litter`: change the slug. If the path is wrong, the notebook looks for `data.yaml` under `/kaggle/input` itself.
- `WORK=/kaggle/tmp/smalltrash`, `OUT=/kaggle/working`, `SUBSET=None`, `MODEL="yolo26s.pt"`, `EPOCHS=120`, `BATCH=32`, `WORKERS=4`.
- **Upload only the folder that contains `data.yaml`** (`data/Data`). Kaggle would unzip `images.zip` (the ultrasound images).
- **Tiles:** 3,672 (3,123 train + 549 val), all copied as-is, **≈ 0.3 GB**. No action needed. If a full-resolution version of the dataset is
  used instead, the estimate cell computes the count before tiling and warns above 60 GB.
- **Training time (rough estimate, not measured):** ~1.5–2 h on 2×T4. If multi-GPU DDP fails in the notebook, set `DEVICE = 0`.

## 4. Smoke-test results (60 images, yolo26n, 2 epochs, batch 4)

| Run | Where | Result |
|---|---|---|
| 1 | RTX 3050, workers=2 | All cells OK. Training took 54 s at 0.7 GB VRAM. Revealed two issues: val had only 3 images (no SAHI on full frames), and the ONNX check assumed the wrong output shape |
| 2 | RTX 3050, workers=2 | **Crash** at training: `WinError 1455` (page file too small) when dataloader workers load torch's 4 GB of CUDA DLLs |
| 3 | RTX 3050, workers=0 | **Crash** at training: OpenCV out of memory. Windows had 16.5 of 19.5 GB of commit used by other apps (VS Code, Oracle XE, SQL Server, Chrome…) |
| 4 | CPU-only torch | **All 28 cells OK**: load 11 s, train 29 s, val 2 s, official comparison 73 s, SAHI 6 s, export 3 s |

- **Tiles (run 4):** train 51 with objects / 0 empty kept; val 12 / 0. `check_tiles.jpg`: boxes sit on the litter
  (bottles, slippers, glass, bags), and objects at tile edges are clipped correctly.
- **SAHI on stitched frames:** `frame_1002` (3840×1920, 30 patches, 216 ground-truth boxes → 100 after merging), `frame_675` (12 patches, 6 objects),
  `dji_273` (7 patches, 1 object seen 7 times). Images: `sahi_0..2.jpg`, plus ground truth only in `stitched_gt_0..2.jpg`.
- **Export:** ONNX opset 12, input 1×3×640×640, output 1×11×8400. Only Conv/Sigmoid/Mul/Split/Add/Concat/MaxPool/Reshape/
  Transpose/MatMul/Softmax/Resize/Slice/Sub/Div operators, all supported by TensorRT 8.2.
- The scores (mAP50 0.41 on 12 val tiles) mean nothing: 51 training images, 2 epochs.
- `out/best.pt` / `out/best.onnx` are this toy model. **Do not use them.**

**80-epoch local training (yolo26s): not run.** There was not enough free memory (see run 3), and you chose to train on Kaggle.
`localtrain.ipynb` holds that local configuration if you free about 6 GB of commit memory, or enlarge the page file, later.

## 5. `images.zip` / `Train.csv` / `Test.csv`
- **What they are:** 134 grayscale **abdominal ultrasound scans** (kidney/liver, fan-shaped), about 1039×812 px, no EXIF, plus a stray macOS `.DS_Store`.
  **Not drone images, not the same domain as `Data/`.** They look like a separate medical classification task.
- **Train.csv:** 100 rows, **64 × target=1, 36 × target=0**. **Test.csv:** 34 rows (same ids and order as SampleSubmission.csv). All ids are in the zip.
- **Format test** (2-epoch model; score = best detection over 640 px slices plus the full image):
  - **AUC 0.465**, i.e. no signal.
  - The F1-best threshold sits below every score, so everything is predicted 1: **F1 0.780**, the same as the "everything = 1" baseline.
- `out/submission.csv`: 34 rows, `img_IDs,target`, same order as the sample, all 1. **The format is valid, but the predictions are meaningless.**
  A litter detector cannot solve an ultrasound task; it needs its own classifier.

## 6. Risks for the real training
1. **Class imbalance.** Plastic is 49% versus 5% for Wood (about 10:1), and Metal has only 42 validation objects, so per-class
   validation AP will be noisy (±0.05–0.1). Look at `runs/smalltrash/confusion_matrix.png` before merging anything:
   - If scoring is class-agnostic ("detect litter"): `SINGLE_CLASS = True`. Usually better recall, and the Glass/Plastic confusion on transparent bottles disappears.
   - If Cardboard and Wood get confused (both brown and flat on sand): `CLASS_LEVEL = {"Cardboar": "Cardboard_Wood", "Wood": "Cardboard_Wood"}` (961 objects).
   - To just fix the typo: `CLASS_LEVEL = {"Cardboar": "Cardboard"}`.
   - Check the challenge's class list before merging; keep all 7 if they are scored per class.
2. **Tiny boxes.** Not an issue for training (0.7% < 32 px at native resolution). At **deployment** they are: a 4K frame
   downscaled to 640 px is 6× smaller, so the median object goes from 135 px to about 22 px, and p10 to about 9 px.
   Keep sliced inference, which means about 33 inferences per 3840×1920 frame. Benchmark it on the Nano, and use yolo26n there (yolo26s is heavy for a Nano).
3. **Leakage.**
   - Fixed at the pixel and sequence level.
   - Remaining: groups are inferred from numbering (no GPS), so the *same beach* filmed in two different sequences can still appear on both sides.
   - Numeric blocks of 20 can split neighbouring images at block boundaries.
   - `best.pt` is selected on val, so the val score is slightly optimistic; there is no separate held-out test set.
4. **Official `valid/` scores are inflated.** 88% of them have a sibling crop in official `train/`. Cell 9b reports seen vs unseen; quote only our leak-free val.
5. **Jetson.** NMS-free export is impossible on TensorRT 8.2, so a custom C++/DeepStream pipeline must add NMS. `YOLO("best.engine")` does it automatically.
6. **Dataset version.** If the Kaggle dataset turns out to be the 10k full-resolution COCO version you described: the COCO loader, tiling and
   disk estimate are ready, but re-check `group_of` (folder names or GPS) in the printout of cell 3.

## 7. Files
- **Notebooks:**
  - `SmallTrash_Net_Kaggle.ipynb`: Kaggle-ready.
  - `smoketest.ipynb`: executed, with outputs.
  - `localtrain.ipynb`: local 80-epoch configuration, not run.
  - `SmallTrash_Net_Kaggle.orig.ipynb`: backup of the original.
- **Scripts:** `make_smoketest.py`, `predict_presence.py`.
- **Logs:** `smoke_run1.log`, `smoke_run2_crashed.log`, `smoke_run3_oom.log`, `smoke_run.log` (run 4).
- **`out/`:**
  - `REPORT.md`, `check_images.jpg`, `check_tiles.jpg`, `stitched_gt_0..2.jpg`, `sahi_0..2.jpg`, `split.csv`, `submission.csv`
  - `best.pt` / `best.onnx` (toy model), `runs/`
- **`work/`:** smoke-test tiles (`tiles/`, `run_*/`, `stitch_test/`) and the extracted ultrasound zip (`camairai/`).
