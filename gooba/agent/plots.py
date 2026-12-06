"""Charts. `plots.py pareto OUT` (called by both agents) and `plots.py compare compare.json OUT`."""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY, INK, INK2 = "#2a78d6", "#eb6834", "#b5b5b5", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.grid": True, "grid.color": "#e8e8e8", "axes.axisbelow": True})


def pareto(out):
    def load(name):
        return json.loads((out / name).read_text()) if (out / name).exists() else []
    gpu, cpu = load("pareto.json"), load("pareto_cpu.json")
    panels = [(cpu, "ms", "CPU latency, ms (one image at a time)"),
              (gpu, "ms", "GPU model time, ms/image (batched)"),
              (gpu, "joules", "GPU energy, J/image (batched)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, (pts, key, label) in zip(axes, panels):
        for i, p in enumerate(sorted(pts, key=lambda p: (p["map"], p[key]))):
            ax.scatter(p[key], p["map"], s=70, marker="o" if p.get("trusted", True) else "X",
                       color=BLUE if p["pareto"] else GREY, edgecolor="white", linewidth=1, zorder=3)
            name = f"{p['model']} {p['imgsz']}" + (f" {p['precision']}" if "precision" in p else "")
            # label the front only; models of the same size sit at almost the same place, so one goes above and one below
            if p["pareto"]:
                above = p["model"] == max(q["model"] for q in pts)
                ax.annotate(name, (p[key], p["map"]), xytext=(4, 6 if above else -12), textcoords="offset points", fontsize=7, color=INK2)
        ax.set_xlabel(label)
        ax.set_xlim(0, max((p[key] for p in pts), default=1) * 1.35)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("mAP50-95, % (clean validation)")
    fig.suptitle("Precision against latency and energy on the laptop (not the Jetson)\n"
                 "blue = on the Pareto front (left: accuracy and latency; middle and right: accuracy, time and energy), "
                 "grey = dominated, X = timing not trusted", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "pareto.png", dpi=160)
    plt.close(fig)


def workflow(out):
    from matplotlib.patches import FancyBboxPatch
    recs = {}
    for line in (out / "runs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        recs[r["id"]] = r
    n = {s: sum(r["kind"] == s and r["status"] == "ok" for r in recs.values()) for s in ("export", "accuracy", "gpu", "cpu")}
    retried = sum(r["kind"] == "gpu" and r["params"].get("warmup_s", 3) > 3 for r in recs.values())
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, text, color=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), 1.8, 0.9, boxstyle="round,pad=0.04,rounding_size=0.12", fc="white", ec=color, lw=1.8))
        ax.text(x + 0.9, y + 0.45, text, ha="center", va="center", fontsize=9)

    def arrow(a, b, label="", curve=0.0):
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "color": INK2, "lw": 1.3,
                                                    "connectionstyle": f"arc3,rad={curve}"})
        if label:
            ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12, label, ha="center", fontsize=8, color=INK2)

    top, low = 3.1, 1.0
    box(0.1, top, "plan.json\nmodels, sizes,\nprecisions")
    box(2.3, top, f"export to ONNX\n{n['export']} runs")
    box(4.5, top, f"accuracy\n{n['accuracy']} runs")
    box(6.7, top, f"GPU time + energy\n{n['gpu']} runs\nCPU latency: {n['cpu']}")
    box(8.9, top, "believable?\n(rule R7)", ORANGE)
    box(8.9, low, "tables, Pareto,\ndecisions\nreport.md")
    box(6.7, low, "proposes next\nexperiments\n(rule R8)")
    box(4.5, low, "PERSON\napproves and\nlaunches", ORANGE)
    box(2.3, low, "training notebook\n(Kaggle)\nresults.json")
    for x in (1.95, 4.15, 6.35, 8.55):
        arrow((x, top + 0.45), (x + 0.3, top + 0.45))
    arrow((9.3, top + 0.98), (7.9, top + 0.98), "", 0.45)
    ax.text(8.6, top + 1.33, f"no: measure again ({retried} re-runs this time)", ha="center", fontsize=8, color=INK2)
    arrow((9.8, top - 0.05), (9.8, low + 0.95))
    ax.text(9.9, 2.45, "yes, or mark untrusted", fontsize=8, color=INK2)
    for x in (8.85, 6.65, 4.45):
        arrow((x, low + 0.45), (x - 0.3, low + 0.45))
    arrow((3.2, low - 0.05), (8.9, low - 0.02), "", 0.12)
    ax.text(6.0, 0.15, "results feed the next report", ha="center", fontsize=8, color=INK2)
    ax.set_title("Experiment agent workflow (counts come from this run's log)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "workflow.png", dpi=170)
    plt.close(fig)


def pair(ax, labels, data, title, unit, fmt="{:.1f}"):
    """Grouped bars, Python and Rust, median with min-max whiskers, from zero."""
    top = 0
    for j, (impl, color) in enumerate((("python", BLUE), ("rust", ORANGE))):
        med = [d[impl]["median"] for d in data]
        err = [[d[impl]["median"] - d[impl]["min"] for d in data], [d[impl]["max"] - d[impl]["median"] for d in data]]
        x = [i + (j - 0.5) * 0.38 for i in range(len(data))]
        ax.bar(x, med, 0.36, yerr=err, color=color, label=impl.title(), capsize=3, error_kw={"ecolor": INK2, "lw": 1})
        for xi, m, d in zip(x, med, data):
            ax.annotate(fmt.format(m), (xi, d[impl]["max"]), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8, color=INK)
        top = max(top, max(d[impl]["max"] for d in data))
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, top * 1.18)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(unit)
    ax.grid(axis="x", visible=False)


def compare(src, out):
    c = json.loads(src.read_text())
    cases = list(c["loop"])
    fig, axes = plt.subplots(1, len(cases), figsize=(5.2 * len(cases), 4.4), sharey=False)
    for ax, case in zip(axes, cases):
        stages = ["decode", "pre", "infer", "post", "total"]
        pair(ax, ["decode", "pre-\nprocess", "model\n(ONNX)", "post-\nprocess", "TOTAL"], [c["loop"][case][s] for s in stages],
             case, "ms per image")
    axes[0].legend(frameon=False)
    fig.suptitle(f"One image through the detector, laptop CPU: median of {c['rounds']} alternating rounds, whiskers = min to max", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "compare_latency.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    pair(axes[0], ["start to first\nresult"], [c["startup_ms"]], "Cold start", "ms", "{:.0f}")
    pair(axes[1], ["peak memory"], [c["memory_mb"]], "Memory while detecting", "MB", "{:.0f}")
    pair(axes[2], ["build report"], [c["analyze_ms"]], "Agent analysis step", "ms", "{:.0f}")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "compare_overhead.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "pareto":
        pareto(Path(sys.argv[2]))
        if (Path(sys.argv[2]) / "runs.jsonl").exists():
            workflow(Path(sys.argv[2]))
    else:
        compare(Path(sys.argv[2]), Path(sys.argv[3]))
