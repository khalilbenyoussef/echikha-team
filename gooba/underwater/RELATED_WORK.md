# Related work: what to use for augmentation and training (2026-12-05)

Not added to the research graph. Read levels:
- **[text]** read in the paper's own text
- **[summary]** from a tool's summary of a part I did not get verbatim: open the table before citing a number
- **[search]** search-result snippet only: do not cite without opening

## 1. What this means for us

| Decision | Choice | Why |
|---|---|---|
| Underwater enhancement before the detector (CLAHE, white balance, fusion) | **Do not use as the main method** | Three studies below show no gain or a loss; it would also add time on the Jetson |
| Augmentation | **Add underwater-style degraded copies to the training set** (colour cast, haze, blur, low contrast, light noise) | Costs nothing on the board; parameters published (3.1) |
| Noise | Keep it light (about 5% of training images per noise type) | 3.1: light injection kept clean accuracy and raised noisy accuracy |
| Initial weights | COCO-pretrained | Used by the SeaClear, TrashCan and underwater studies |
| Copy-paste / generated images | Skip | 3.5: evidence is weak and mixed; needs time we do not have |
| Learned enhancement module (UnitModule) | Skip, cite | Gains reported, but needs another codebase and adds layers |
| Splitting | Keep video neighbours / same site together where file names allow | 3.4: accuracy collapses on unseen sites, so near-duplicate frames inflate scores |
| Expected gain | **Small. +2 points mAP50-95 is not assured** | Measured gains below are about 0.7 to 2.4 AP, mostly against weaker baselines |

**Originality warning.** Augmenting mainly the minority classes with water-style changes is **not new**: Chen et al. (2101.07959) did it with CycleGAN. They report no detection results [text]. Our honest claim: a simple formula-based version, applied to this dataset, with a measured ablation.

## 2. Plan for the training runs (our choices, not results)

Class balancing is done by repeating training images that hold rare classes. Every arm has the **same images and the same number of copies**; only how the copies look changes. Photometric changes only, so boxes stay valid. Train split only.

| Arm | Copies of rare-class images | Seeds |
|---|---|---|
| A (baseline, balanced) | unchanged copies | 3 |
| B | + bluish / greenish water cast | 1 |
| C | B + blur and low contrast | 1 |
| D (full) | C + light noise | 3 |

Ultralytics defaults (mosaic, HSV jitter, flip, scale) stay identical in all arms. Report mAP50-95, mAP50, recall, and **per-class AP** (shows whether rare classes gained).
Rule P3 also asks that overall mAP not drop by 1 point or more.

Parameters, with I and J in [0,1], per channel R, G, B:
- Water cast: I = J*exp(-beta*d) + A*(1 - exp(-beta*d)), d drawn from [0.5, 2.0]
  - bluish: beta = (0.12, 0.07, 0.03), A = (0.05, 0.10, 0.25)
  - greenish: beta = (0.12, 0.04, 0.08), A = (0.05, 0.20, 0.10)
- Low contrast: brightness x0.6, then contrast x0.6 around 128 (paper's fixed value; we draw a factor in [0.75, 1.0], because 0.6 hid faint objects in our images)
- Blur: Gaussian; the paper tests a 19x19 kernel (we draw 3 to 9, our choice: 19 is very strong)
- Noise: the paper uses two settings: test set Gaussian sigma 10 (0-255) plus salt-and-pepper p = 0.005 [text]; training sigma 0.05 over 3 steps [summary], salt-and-pepper p = 0.01 [summary]. We take the training setting

**Check before using GPU time**
- The published casts are mild: with beta <= 0.12 and d <= 2, a channel keeps at least about 79% of its signal, and our images are already underwater. On about 20 real images, measure the mean change per channel and look at them. If arm B is hardly different from A, widen d and say in the report that this is our choice, not the paper's.
- Repeating images with rare classes also repeats the common objects in them, so count **instances** per class before and after. Rule used: repeat-factor sampling, LVIS (arXiv 1908.03195, Appendix B.2, checked in the text): f = fraction of training images containing the class, r = max(1, sqrt(t / f)), an image takes its largest r. The paper used t = 0.001 on 1,230 classes and does not say how to handle fractions. Ours: t = the largest class frequency, cap 6, random rounding. The paper resamples each epoch; we write the copies to disk.
- A robustness test on degraded validation images must use distortions **different** from the training ones (other beta/A, another blur type, JPEG). Otherwise arm D wins by construction. Report it separately from the normal val/test scores.

## 3. Papers

### 3.1 Nabahirwa et al., YOLO robustness underwater (arXiv 2509.17561)
- 10,000 images (DUO + RF100), split 7,000/2,000/1,000; YOLOv8 to v12 [text]. 800 input, up to 60 epochs [summary]
- Distortion formulas above [text]. The greenish values break the ordering the paper says its model requires
- YOLOv12m, mAP50 / mAP50-95 [summary]:
  - trained on original: original test 0.770 / 0.504; noisy test 0.292 / 0.151
  - 5% + 5% noisy images in training: original 0.770 / 0.505; noisy 0.512 / 0.298
  - 66% noisy: original drops to 0.697 / 0.415
  - fine-tuned on enhanced images: original drops 0.770 -> 0.672
- Injection models were trained from scratch [summary]; seeds not stated; its class percentages do not match its own count table [text]
- **Use:** formulas; light noise only; never fine-tune on enhanced images only; test robustness on degraded copies of our val set

### 3.2 Nguyen, YOLOv12 + physics-informed augmentation (arXiv 2506.23505)
- Turbulence blur, random-erasing occlusion, spectral HSV; AdamW, cosine 1e-3 to 1e-5, 640, up to 100 epochs, patience 10, COCO init not confirmed [text]
- No numeric augmentation parameters given [text]
- Ablation mAP50 / mAP50-95 [summary]: none 89.3/65.2; +flip 91.7/68.5; +blur 93.2/70.8; +HSV 95.1/72.9; +erasing 98.3/74.1
- **Weak evidence:** the same 22.4 figure is used for three different claims; points and percent are mixed [text]
- **Use:** related work only. Do not rely on its numbers

### 3.3 Enhancement and detection
- Awad et al. (2411.14626): nine enhancement methods; the abstract reports an adverse effect at dataset level [text]. RUOD mAP50-95: original 0.62, enhanced 0.55 to 0.62 [summary]. Some single images improve
- Wang et al. (2311.18814): 7 detectors on enhanced URPC2020; **no enhanced version beat raw images in any detector column** of Table III [text] (e.g. TOOD raw 45.4, best enhanced 44.44). The paper has internal count errors
- **Use:** justification for not enhancing. Cite both

### 3.4 SeaClear dataset paper (PMC11344804, Scientific Data 2024), probably our data's source (not verified)
- 8,610 ROV images, 5 sites; rare categories merged [text]
- YOLOv6-S, COCO init, 640x360, 400 epochs: 68.3 mAP, 68.9 with fusion enhancement. Faster R-CNN: 61.7 -> 59.0 with it [text]
- Unseen site (train BIS, test LO): YOLOv6-S 20.4, with enhancement 7.2 [text]
- Split described two ways ("stratified" / "random 80/20")
- **Use:** enhancement did not help; report that our score is for known sites, not new ones

### 3.5 Vincent & De Schutter, synthetic underwater litter (arXiv 2611.23037)
- YOLO26n, one "Trash" class, five small SeaClear domains (65 to 193 images), 3 seeds [text]
- DALL-E images + 25% real beat the real-only baseline in 4 of 5 domains (e.g. S2 mAP50 0.140 -> 0.274), lost in one; copy-paste and Stable Diffusion near zero [text]
- No "25% real only" control; near-zero scores are surprising
- **Use:** related work; reason to skip generated data today

### 3.6 Chen et al., class-wise style augmentation (arXiv 2101.07959)
- CycleGAN restyles images rich in minority classes (URPC2018) [text]. **No detector results**
- **Use:** cite as prior work for our idea; not evidence that it works

### 3.7 UnitModule (arXiv 2309.04708)
- YOLOX-S on DUO, AP [text]: baseline 61.3; module 62.4; colour random transfer 62.0; both 63.7
- Colour transfer: hue shift up to 5 (OpenCV units), S and V shift up to 30, each with probability 0.5 [text]
- Baseline used only horizontal flip, so gains over Ultralytics' stronger defaults are likely smaller (our inference)
- **Use:** cite; shows colour augmentation can add a little

### Seen in search only, not read
AquaYOLO26 (MDPI Symmetry 18:1442, site refused the fetch); class imbalance review (arXiv 2410.05577, warns that heavy oversampling can overfit).

## 4. Links
- https://arxiv.org/abs/2509.17561
- https://arxiv.org/abs/2506.23505
- https://arxiv.org/abs/2411.14626
- https://arxiv.org/abs/2311.18814
- https://pmc.ncbi.nlm.nih.gov/articles/PMC11344804/
- https://arxiv.org/abs/2611.23037
- https://arxiv.org/abs/2101.07959
- https://arxiv.org/abs/2309.04708

## 5. What the dataset inspection found (2026-12-05, our measurements)
- 5,323 images, all 1920x1080: train 3,726, val 1,065, test 532; 15,286 polygon labels, 12 classes; no unreadable image, no identical image across splits
- About 45% of boxes are under 32 px once the long side is 640
- Video frames leak: 448 of 1,065 val and 235 of 532 test images have a train image with 64x36 grey-thumbnail correlation > 0.98 (checked by eye: same scene, seconds apart)
- Decision in the notebook: keep the split, report full AND clean (no look-alike) scores; choose the model on clean val. Deleting the look-alikes from train instead would cut bag_plastic from 376 to 64-92 images
- Clean subsets keep all 12 classes, but few boxes of some (test: bag_plastic 9, animal_fish 14 in 3 images), so those per-class scores are noisy
- Balancing: images per class 29-993 before, 166-1,323 after; box counts stay uneven; train grows 3,726 -> 5,112
