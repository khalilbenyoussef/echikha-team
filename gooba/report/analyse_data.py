"""Data exploration and underwater image quality (rulebook P1). Writes data_stats.json and two figures.
   python analyse_data.py
"""
import collections, json, math, random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data_local" / "underwater"
NAMES = yaml.safe_load((DATA / "data.yaml").read_text(encoding="utf-8"))["names"]
BLUE, ORANGE, INK = "#2a78d6", "#eb6834", "#333333"


def boxes(label):
    out = []
    for line in label.read_text().splitlines():
        v = line.split()
        c, xy = int(v[0]), np.array(v[1:], float)
        if len(xy) == 4:
            out.append((c, xy[2], xy[3]))
        else:
            out.append((c, xy[0::2].max() - xy[0::2].min(), xy[1::2].max() - xy[1::2].min()))
    return out


def repeat_extra(items, cap=6, seed=0):          # same code as the training notebook
    n = len(items)
    f = collections.Counter(c for x in items for c in {b[0] for b in x})
    t = max(v / n for v in f.values())
    r = {c: max(1.0, math.sqrt(t / (v / n))) for c, v in f.items()}
    rng, out = random.Random(seed), []
    for x in items:
        ri = min(cap, max([r[b[0]] for b in x], default=1.0))
        out.append(int(ri) - 1 + (rng.random() < ri - int(ri)))
    return out


def main():
    stats, quality, sides = {"splits": {}}, [], []
    train = []
    for split in ("train", "valid", "val", "test"):
        folder = DATA / split / "images"
        if not folder.exists():
            continue
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        count = collections.Counter()
        for p in paths:
            b = boxes(DATA / split / "labels" / (p.stem + ".txt")) if (DATA / split / "labels" / (p.stem + ".txt")).exists() else []
            count.update(c for c, _, _ in b)
            small = cv2.imread(str(p), cv2.IMREAD_REDUCED_COLOR_4)
            H, W = small.shape[0] * 4, small.shape[1] * 4
            sides += [math.sqrt(w * W * h * H) * 640 / max(W, H) for _, w, h in b]
            if split == "train":
                train.append(b)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            blue, green, red = small.reshape(-1, 3).mean(0)
            quality.append((float(red), float(green), float(blue), float(gray.std()), float(cv2.Laplacian(gray, cv2.CV_64F).var())))
        name = "val" if split == "valid" else split
        stats["splits"][name] = {"images": len(paths), "boxes": sum(count.values()), "per_class": {NAMES[i]: count.get(i, 0) for i in range(len(NAMES))}}
        print(name, len(paths), "images", sum(count.values()), "boxes", flush=True)
    q, s = np.array(quality), np.array(sides)
    extra = repeat_extra(train)
    before, after = collections.Counter(), collections.Counter()
    for x, k in zip(train, extra):
        for c, _, _ in x:
            before[c] += 1
            after[c] += 1 + k
    stats["balance"] = {"train_images_before": len(train), "train_images_after": len(train) + sum(extra),
                        "boxes_before": {NAMES[i]: before[i] for i in range(len(NAMES))}, "boxes_after": {NAMES[i]: after[i] for i in range(len(NAMES))}}
    stats["quality"] = {"images": len(q), "mean_red": float(q[:, 0].mean()), "mean_green": float(q[:, 1].mean()), "mean_blue": float(q[:, 2].mean()),
                        "share_red_weakest_pct": float(100 * np.mean((q[:, 0] < q[:, 1]) & (q[:, 0] < q[:, 2]))),
                        "contrast_median": float(np.median(q[:, 3])), "contrast_p10": float(np.percentile(q[:, 3], 10)),
                        "sharpness_median": float(np.median(q[:, 4])), "sharpness_p10": float(np.percentile(q[:, 4], 10)),
                        "measured_on": "each image decoded at one quarter size"}
    stats["box_side_at_640"] = {"median_px": float(np.median(s)), "under_32px_pct": float(100 * np.mean(s < 32)), "under_16px_pct": float(100 * np.mean(s < 16))}
    (HERE / "data_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK})
    order = sorted(range(len(NAMES)), key=lambda i: -before[i])
    x = np.arange(len(NAMES))
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.bar(x - 0.2, [before[i] for i in order], 0.38, color=BLUE, label="avant")
    ax.bar(x + 0.2, [after[i] for i in order], 0.38, color=ORANGE, label="après équilibrage")
    ax.set_xticks(x, [NAMES[i] for i in order], rotation=40, ha="right"); ax.set_ylabel("objets (entraînement)")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(HERE / "fig_classes.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    axes[0].bar(["rouge", "vert", "bleu"], q[:, :3].mean(0), color=["#c0392b", "#2e8b57", BLUE], width=0.6)
    axes[0].set_title("Intensité moyenne par canal (0-255)", fontsize=9)
    axes[1].hist(np.clip(s, 0, 200), bins=40, color=BLUE)
    axes[1].axvline(32, color=INK, linewidth=0.8, linestyle="--")
    axes[1].set_title("Côté des objets à 640 px (200 = 200 et plus)", fontsize=9)
    fig.tight_layout(); fig.savefig(HERE / "fig_quality.png", dpi=170); plt.close(fig)
    print(json.dumps({k: stats[k] for k in ("quality", "box_side_at_640")}, indent=1))
    print("train", stats["balance"]["train_images_before"], "->", stats["balance"]["train_images_after"])


if __name__ == "__main__":
    main()
