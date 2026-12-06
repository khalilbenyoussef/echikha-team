# Underwater benchmark: status (2026-12-05, evening)

Timeline: round 1 is training on Kaggle (accounts 1-4 since the afternoon, 5-9 from about 19:30; 4.5 h safety
budget each) → results by about **00:30** → `aggregate.py` picks FINAL_CFG → round 2 (seeds) → results by
about **05:30** → Jetson Nano measurement **2026-12-06 9:00** → deadline 12:00.

## State at 03:00 (2026-12-06)

- **Round 1 results** (seed 0, test mAP50-95; val in brackets): yolo11n **0.615** (0.629), yolo26n **0.620** (0.625),
  yolo26n A1 (UW-Enh) **0.609** (0.598). A1 drops 2.7 pts on val vs A0 → no FINAL_CFG beats the base yet.
- A2 (`abl-1` job 2, acc6): done, in the tables. **A3 (`abl-2` job 2, acc7) is lost: no zip will come.** It is marked
  in the ablation table and the root README as not run in the 50-epoch protocol (notebook 04 augenh_s0: val 0.578 /
  test 0.589, 25 epochs).
- **Seeds-base (09:18)**: jobs 1 (acc1) and 2 (acc3) done. yolo26n A0 over seeds 0, 1, 2: val **0.621 ± 0.003**,
  test **0.621 ± 0.002** (mAP50 0.876 ± 0.006, test_unseen 0.608 ± 0.002). The Welch test against A2 needs 2+ A2 seeds
  (A2 has seed 0 only, and does not beat A0 on val, so seeds-final is skipped). The submission is unchanged (seed 0,
  same file, pycocotools 0.6156).
- **Board (2026-12-06, jury run)**: yolo26n 17.2 FPS / p95 59.3 ms, yolo11n 15.9 / 65.3, yolo12n 9.3 / 109.2; A1 speed
  (yolo26n engine + UW-Enh) 12.7 / 80.4 (UW-Enh alone p95 19.8 ms); A2 = A0 speed (same network). 10-min stress:
  16.3 → 16.2 FPS, 42 → 61.5 °C, no throttling. Files in `benchmark/results/board/` (root = jury run; earlier runs in
  run1/ run2/ run3/; `abl/`, `stress/`).
- **Jetson Nano** (TensorRT 8.2 FP16, 640, end-to-end): yolo26n **17.2 FPS / p95 60.0 ms**, yolo11n **16.0 / 64.6 ms**.
  Neither meets FPS >= 30 and p95 < 40 ms; embedded pick yolo26n. FP16 = FP32 accuracy (yolo11n, 200 val images:
  0.6043 vs 0.6040 mAP50-95).
- **Final submission (07:52)**: `benchmark/results/submission/echi5a_predictions.json` = the board model, yolo26n
  seed 0 (`make_submission.py --team echi5a --run yolo26n_seed0`, team decision: one model for submission, board
  and report; not RF-DETR); pycocotools 0.6156 on all 532 test images, 0.38 pt from our evaluator. The earlier
  yolo11n file (echikha, 0.6110) was deleted.

## Accounts and exact CONFIG

Common to every account: Accelerator **GPU T4 x2**, Internet **On**, dataset input `uw-prepared` added,
`DATA_ROOT = "/kaggle/input/uw-prepared/UW-prepared"` (or the path shown under **Input**), `SMOKE = False`,
`DEVICE = 0`. Real run: **Save Version → Save & Run All (Commit)**. Download the zip from the version's **Output**.

### Round 1

Accounts 1-4 already run the **previous** `nb_ultralytics.ipynb` (commit 76e609f). Their results stay valid: the
current notebook reproduces it exactly, and `aggregate.py` reads their jsons (no `aug` / `subset` field = aug
"none", subset "all"). Their order below is the one you gave; the `kaggle_account_tag` in each json says which
account ran it.

| Account | Notebook | CONFIG | Run | Result zip |
|---|---|---|---|---|
| 1 | `nb_ultralytics` @ 76e609f | `MODEL="yolo26n"`, `PREPROC="none"`, `EPOCHS=50`, `PATIENCE=50`, `TIME_BUDGET_H=4.5`, `SEEDS=[0]` (rest default: `DATASET_VERSION="A"`, `BATCH=32`) | yolo26n **A0** seed 0 | `yolo26n_results.zip` |
| 2 | `nb_ultralytics` @ 76e609f | as account 1 with `PREPROC="uw"` | yolo26n **A1** (UW-Enh) seed 0 | `yolo26n_A1_results.zip` |
| 3 | `nb_ultralytics` @ 76e609f | as account 1 with `MODEL="yolo11n"` | yolo11n A0 seed 0 | `yolo11n_results.zip` |
| 4 | `nb_ultralytics` @ 76e609f | as account 1 with `MODEL="yolo12n"` | yolo12n A0 seed 0 | `yolo12n_results.zip` |
| 5 | `nb_rfdetr_nano` (unchanged) | `ACCOUNT_TAG="account-5"`, notebook defaults: `DATASET_VERSION="A"`, `SEEDS=[0]`, `EPOCHS=100`, `PATIENCE=10`, `BATCH_SIZE=8`, `TIME_BUDGET_H=5.0`. **Run `SMOKE=True` first** (Run All, ~10 min): RF-DETR could not be checked on the real data locally | RF-DETR Nano seed 0 | `rfdetr_nano_results.zip` |
| 6 | `nb_ultralytics` (current) | `PLAN="abl-1"`, `JOB=2`, `ACCOUNT_TAG="account-6"` | yolo26n **A2** (UW-Aug) seed 0 | `abl-1-job2_account-6_results.zip` |
| 7 | `nb_ultralytics` (current) | `PLAN="abl-2"`, `JOB=2`, `ACCOUNT_TAG="account-7"` | yolo26n **A3** (UW-Aug + UW-Enh) seed 0 | `abl-2-job2_account-7_results.zip` |
| 8 | `nb_ultralytics` (current) | `PLAN="abl-3"`, `JOB=1`, `ACCOUNT_TAG="account-8"` | yolo26n **noext** seed 0 | `abl-3-job1_account-8_results.zip` |
| 9 | `nb_ultralytics` (current) | `PLAN="abl-3"`, `JOB=2`, `ACCOUNT_TAG="account-9"` | yolo26n **nocp** seed 0 | `abl-3-job2_account-9_results.zip` |

With a preset, only `PLAN`, `JOB`, `ACCOUNT_TAG` matter: the preset fixes dataset A, `EPOCHS=50`, `PATIENCE=50`,
`TIME_BUDGET_H=4.5` (safety stop only; `"cut": true` in the json if it ends a training), `SEEDS` per job,
batch 32, 4 dataloader workers (`JOB` 1 or 2). The first training epoch prints
`[train] epoch 1 took X min -> 50 epochs ~ Y h (budget ...: all 50 epochs fit / the budget will cut it near
epoch N)`.

### Round 2 (seeds), on accounts freed by round 1

| Run | CONFIG (current `nb_ultralytics`) | When | Result zip |
|---|---|---|---|
| seeds-base job 1 | `PLAN="seeds-base"`, `JOB=1`, `ACCOUNT_TAG=<that account>` | as soon as an account is free | `seeds-base-job1_<tag>_results.zip` (yolo26n A0 seed 1) |
| seeds-base job 2 | `PLAN="seeds-base"`, `JOB=2`, `ACCOUNT_TAG=<tag>` | as soon as an account is free | `seeds-base-job2_<tag>_results.zip` (yolo26n A0 seed 2) |
| seeds-final job 1 | `PLAN="seeds-final"`, `JOB=1`, `FINAL_CFG="<A1/A2/A3>"`, `ACCOUNT_TAG=<tag>` | after accounts 2, 6, 7 are back and `aggregate.py` printed `recommended FINAL_CFG` | `seeds-final-job1_<tag>_results.zip` |
| seeds-final job 2 | `PLAN="seeds-final"`, `JOB=2`, `FINAL_CFG=` same, `ACCOUNT_TAG=<tag>` | same | `seeds-final-job2_<tag>_results.zip` |

`FINAL_CFG` rule (teammate's notebook 04): best of A1 / A2 / A3 on **val** mAP50-95 (seed 0); UW-Enh (A1, A3) must
win by >= 1 point because of its CPU cost on the Nano; the test split is only reported. If `aggregate.py` notes that
the pick does not beat A0 on val, the final recipe is the base: skip seeds-final (seeds-base already gives A0 three
seeds). With 3 seeds on both sides, `final_vs_base.md` gives the gain and the Welch t-test.

## What is left (in order)

1. **~00:30**: download the round-1 zips into `underwater/benchmark/results/`, then
   `python underwater/benchmark/aggregate.py`. Read `benchmark_table.md`, `ablation_table.md` (noext, nocp, A0-A3,
   Δ vs A0, DROP flags, classes moved) and the printed `recommended FINAL_CFG`. Check `cut` (none expected) and the
   `coco_test.json` column (each run's submission file, scored by pycocotools; flagged when > 1 pt from our evaluator).
2. Launch round 2 (table above).
3. **~05:30**: download round 2, re-run `aggregate.py` (mean ± std over seeds 0-2, `final_vs_base.md` with the Welch
   p-value), then `python underwater/benchmark/make_submission.py --team <TeamName>` →
   `results/submission/<TeamName>_predictions.json` (best finished run on val; prints its pycocotools score on all
   532 test images and a consistency check).
4. **Jetson, 9:00** (`jetson/SETUP_JETSON.md`): copy `jetson/*.py`, `jetson/*.sh`,
   `benchmark/src/common/underwater.py` and the `*_best.pt` files; `build_engines.sh`, then
   `FINAL=<pick>_seed0_best bash run_all.sh`; copy `out/*.json` to `benchmark/results/board/` and re-run
   `aggregate.py` (embedded pick).
5. **Report**: tables and charts from `results/summary/`; figures `benchmark/figures/uw_preproc_example_{1,2,3}.jpg`
   (UW-Enh) and a run's `plots/seed0_uw_aug_samples.jpg` (UW-Aug, input | output).

## Real dataset (Kaggle `uw-prepared`, checked locally in `underwater/data/raw/`)

- **Dataset root**: the folder `UW-prepared` (holds `data.yaml`, `coco_test.json`, `train_noext.txt`), one level
  inside the Kaggle dataset. If `DATA_ROOT` stops one level too high, the notebook still finds it.
- **Format**: YOLO, box labels; all images 640x360. Splits `train`, `val`, `test`, `test_unseen`.
  `coco_test.json` = the 532 test images at their original size (1920x1080), same file names, Roboflow category
  ids (0 = super-category "detect-underwater", 1-12 = the classes by name).
- **Classes (12, in this order)**: animal_etc, animal_fish, animal_shells, animal_sponge, animal_urchin,
  bag_plastic, bottle_glass, bottle_plastic, can_metal, net_plastic, rope_fiber, tire_rubber.
- **Data ablations**: `train_noext.txt` lists 8 668 of the 11 806 train images (all present) = train without the
  Seaclear images; 2 493 train images are copy-paste images (`cp_*`).

| Split | Images | Boxes | Empty labels | Missing labels | Bad boxes |
|---|---|---|---|---|---|
| train | 11 806 | 38 958 | 920 (negatives, 8 %) | 0 | 0 |
| val | 1 057 | 3 388 | 173 (16 %) | 0 | 0 |
| test | 532 | 1 398 | 101 (19 %) | 0 | 0 |
| test_unseen | 242 | 947 | 43 | 0 | 0 |

| Class | train | val | test | test_unseen |
|---|---|---|---|---|
| animal_etc | 4 601 | 487 | 253 | 171 |
| animal_fish | 2 583 | 89 | **14** | **14** |
| animal_shells | 2 443 | 127 | 67 | 51 |
| animal_sponge | 2 525 | 174 | 55 | 39 |
| animal_urchin | 8 275 | 1 107 | 354 | 303 |
| bag_plastic | 2 135 | 154 | 53 | **10** |
| bottle_glass | 3 259 | 296 | 137 | 101 |
| bottle_plastic | 2 664 | 163 | 64 | 47 |
| can_metal | 2 540 | 152 | 69 | 40 |
| net_plastic | 1 868 | 139 | 59 | 44 |
| rope_fiber | 3 072 | 308 | 112 | 99 |
| tire_rubber | 2 993 | 192 | 161 | 28 |

- **Duplicates between splits (MD5)**: 0 for train-val, train-test and val-test. All 242 `test_unseen` images are
  byte-identical to `test` images (a subset of test; by its name the test images unlike the training scenes, to
  confirm with whoever prepared it), not a leak. 217 exact duplicates inside train (balancing copies), harmless.
- **Balance**: train 1 868 (net_plastic) to 8 275 (animal_urchin) boxes, 4.4x; val/test keep the natural
  distribution. **animal_fish has only 14 test boxes** (bag_plastic 10 in test_unseen): their per-class AP is very
  noisy; rely on the overall mAP.

## Done and tested

Real-data checks are local smoke runs on `data/raw/UW-prepared` (SMOKE subset 50 train / 20 val / 20 test /
20 test_unseen, 1 epoch, laptop RTX 3050, batch 4, workers 0). Smoke metrics only prove the pipeline.

| Piece | Tested how | Result |
|---|---|---|
| `nb_ultralytics`, `PLAN="custom"` (default), yolo26n | real data, after all the changes | **exactly the previous numbers**: val 0.01097, test 0.02561, test_unseen 0.00783, errors [] |
| UW-Aug hook (`common/uw_aug.py`) | unit test on an Ultralytics training dataset + real-data runs | inserted before RandomHSV, still there after `close_mosaic`, picklable; counts 40/40 calls; 18 ms per degraded 640x640 image on one laptop CPU thread (~10 ms per call on average) |
| preset abl-1 job 2 (A2) | real data | errors []; UW-Aug 50 calls counted / 50 expected, degradation on 56 %; 6 samples + montage in `plots/`; `hsv_h` 0.03 in the json |
| preset abl-2 job 2 (A3) | real data | errors []; UW-Enh copies + UW-Aug (50/50 calls), both sets of proof images |
| preset abl-3 job 1 (noext) | real data | errors []; Ultralytics trained on the 36 listed images of the 50-image subset (14 Seaclear removed); all 8 668 listed names exist |
| preset abl-3 job 2 (nocp) | real data | errors []; 37 of 50 (13 `cp_*` removed) |
| `JOB="both"` (abl-1) | real data, one GPU → the two jobs one after the other, each in its own subprocess | both ok; job 1 = exactly 0.01097 / 0.02561, job 2 = the in-process A2 val / test mAP50-95; one zip with both run folders + job logs |
| submission file `<run>_seed<k>_coco_test.json` | every real-data run | pycocotools vs the 1920x1080 `coco_test.json` = our evaluator on the 640-px labels (0.0 pt apart): rescaling, image ids by file name, category ids by name are right |
| `make_submission.py` | new-notebook zip (uses its file) and old-notebook A1 zip (re-predicts the 532 test images with UW-Enh from its best.pt) | same predictions: pycocotools on coco_test.json = our evaluator (0.00 pt); warns when a file covers only a SMOKE subset |
| `aggregate.py` | all real-data smoke zips (old + new notebook) + synthetic 3-seed runs | ablation table rows noext, nocp, A0-A3 with Δ, DROP flags, classes moved; FINAL_CFG recommendation with the UW-Enh −1 pt rule; Welch t-test (p = 0.0085 on the synthetic +3 pt case) |
| step-4 matrix | every preset × `JOB` 1 / 2 / "both", stand-in fixture (`data/standin_abl`: `train_noext.txt`, `cp_*` copies, 2x `coco_test.json`) and real data | **31 / 31 OK** (18 stand-in, 13 real data): errors [], submission file within 0.0 pt of our evaluator everywhere, UW-Aug proof in every A2/A3 run, subsets 36/50 and 37/50; every job inside `JOB="both"` gives exactly the numbers of the same job run alone; preset A0 = 0.01097 / 0.02561 and preset A1 = 0.01697 / 0.02206, the previous notebook's yolo26n A0 / A1 smoke numbers. Then `aggregate.py` → 3-seed A0 vs A2 Welch test → `make_submission.py` ran end to end on these real-data results |
| `nb_rfdetr_nano`, `nb_deim_dfine_n` | unchanged since 76e609f (stand-in smokes then) | RF-DETR on real data: 1 epoch + val OK locally, then out of memory saving its 440 MB checkpoint (laptop limit) → **SMOKE=True on Kaggle first** |
| `jetson/bench_jetson.py` | Python 3.8 syntax + laptop run on `.pt` | `--preproc auto` applies UW-Enh to `*_A1` / `*_A3` weights, timed inside end-to-end |

Not testable here: TensorRT engines and the Jetson scripts (tomorrow on the Nano); `JOB="both"` with **two** GPUs
at the same time (the laptop has one: the concurrent path, label-cache prebuild and `CUDA_VISIBLE_DEVICES=1` only
run on Kaggle; round 1 and 2 use `JOB` 1 / 2, so nothing depends on it).

## Known limits and risks

- **RF-DETR Nano and D-FINE-N are compared on the Kaggle GPU only**: their attention / GridSample ops are not
  supported by TensorRT 8.2 on the Nano.
- **UW-Enh cost on the Nano is unknown until tomorrow** (2.1 ms per 640x360 frame on the laptop CPU, several times
  more on the A57). It is inside the end-to-end time, hence the +1 pt val rule for A1 / A3.
- **UW-Aug costs CPU at training time** (~10 ms per image in the dataloader workers; nothing on the board). On a
  4-vCPU Kaggle machine this can slow an epoch a little; the epoch-1 line shows the projection. Some UW-Aug
  samples are very dark green (Jerlov 9C at 6 m): that is notebook 04's parameter range, kept as is.
- A2 differs from A0 by UW-Aug **and** `hsv_h` 0.03 (as in notebook 04); Ultralytics' default Albumentations set
  (p = 0.01 blurs, CLAHE) stays in both.
- The UW-Enh copies are re-encoded as JPEG (quality 95), a small extra compression A0 does not get.
- `quant_eval_jetson.py` has no UW-Enh option: for an A1/A3 final model it scores raw val images (the FP32-FP16
  difference is still fair, not the absolute mAP).
- Jury scale in `aggregate.py` (`JURY`) = the official one (embedded GPU category, end-to-end at 640): FPS level 1
  >= 30 (6 pts), 2: 15-30 (4), 3: 5-15 (2), 4: < 5 (1); p95 < 40 ms 4 pts, 40-100 ms 2, > 100 ms 1 (max 10).
- Ultralytics 8.4.227 prints `WARNING 'half' is deprecated` at prediction: harmless with the pinned version.
- The laptop's C: drive is nearly full and the Windows paging file grows during runs (free space swung between
  4 and 9 GB today): keep heavy local runs to a minimum.
