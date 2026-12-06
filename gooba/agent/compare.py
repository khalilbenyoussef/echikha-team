"""Python vs Rust: the same detector loop, the same ONNX Runtime library, the same images.

Rounds alternate which language goes first, so heat and background load hit both alike.
Usage: compare.py --run out --out out/compare [--rounds 9] [--n 60]
"""
import argparse, json, os, platform, statistics, subprocess, sys, tempfile, time, shutil
from pathlib import Path

import onnxruntime
import psutil

HERE = Path(__file__).resolve().parent
DLL = str(Path(onnxruntime.__file__).parent / "capi" / "onnxruntime.dll")
RUST = HERE / "rs" / "target" / "release" / ("agent-rs.exe" if os.name == "nt" else "agent-rs")
# the venv's python.exe is only a launcher; start the real interpreter so it is not charged for that
PYTHON = getattr(sys, "_base_executable", sys.executable)
ENV = dict(os.environ, __PYVENV_LAUNCHER__=sys.executable, ORT_DYLIB_PATH=DLL, AGENT_DIR=str(HERE), AGENT_PYTHON=sys.executable)
CMD = {"python": [PYTHON, str(HERE / "agent.py")], "rust": [str(RUST)]}


def launch(impl, args, memory=False):
    t = time.perf_counter()
    p = subprocess.Popen(CMD[impl] + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=ENV, text=True)
    peak = 0
    if memory:
        proc = psutil.Process(p.pid)
        while p.poll() is None:
            try:
                m = proc.memory_info()
                peak = max(peak, getattr(m, "peak_wset", m.rss))
            except psutil.Error:
                break
            time.sleep(0.02)
    out, err = p.communicate()
    seconds = time.perf_counter() - t
    if p.returncode:
        raise RuntimeError(f"{impl} {args[0]} failed: {err[-600:]}")
    line = next((l for l in reversed(out.splitlines()) if l.startswith("RESULT ")), None)
    return (json.loads(line[7:]) if line else None), seconds * 1000, peak / 1e6


def spread(v):
    return {"median": statistics.median(v), "min": min(v), "max": max(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="out", help="folder of an agent run (has models/ and runs.jsonl)")
    ap.add_argument("--out", default="out/compare")
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--report-only", action="store_true", help="rebuild comparison.md and charts from compare.json")
    a = ap.parse_args()
    if a.report_only:
        out = Path(a.out).resolve()
        return report(json.loads((out / "compare.json").read_text()), out)
    plan = json.loads((HERE / "plan.json").read_text())
    images = str((HERE / plan["images"]).resolve())
    models = sorted((Path(a.run) / "models").glob("*.onnx"), key=lambda p: -int(p.stem.rsplit("_", 1)[1]))
    big, small = str(models[0].resolve()), str(models[-1].resolve())
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    if os.name == "nt" and psutil.cpu_count() >= 8:      # children inherit: 4 threads on 4 separate fast cores
        psutil.Process().cpu_affinity([0, 2, 4, 6])

    cases = {f"{models[0].stem.rsplit('_', 1)[1]} px": (big, "0.25"),
             f"{models[-1].stem.rsplit('_', 1)[1]} px": (small, "0.25"),
             f"{models[0].stem.rsplit('_', 1)[1]} px, crowded (conf 0.001)": (big, "0.001")}
    raw = {c: {i: [] for i in CMD} for c in cases}
    memory, startup, analyse = ({i: [] for i in CMD} for _ in range(3))
    for r in range(a.rounds):
        order = ["python", "rust"] if r % 2 == 0 else ["rust", "python"]
        for case, (model, conf) in cases.items():
            for impl in order:
                res, _, mb = launch(impl, ["bench", "--model", model, "--images", images, "--n", str(a.n),
                                           "--threads", str(plan["threads"]), "--conf", conf, "--iou", str(plan["iou"])],
                                    memory=case == next(iter(cases)))
                raw[case][impl].append(res)
                if mb:
                    memory[impl].append(mb)
        print(f"round {r + 1}/{a.rounds} done", flush=True)

    for r in range(15):
        for impl in (["python", "rust"] if r % 2 == 0 else ["rust", "python"]):
            startup[impl].append(launch(impl, ["bench", "--model", big, "--images", images, "--n", "1", "--warmup", "0"])[1])
            with tempfile.TemporaryDirectory() as tmp:
                shutil.copy(Path(a.run) / "runs.jsonl", tmp)
                # no gpu rows, so neither side draws the Pareto chart while it is being timed
                p = Path(tmp) / "runs.jsonl"
                p.write_text("".join(l + "\n" for l in p.read_text().splitlines() if json.loads(l)["kind"] not in ("gpu", "cpu")))
                analyse[impl].append(launch(impl, ["analyze", "--out", tmp])[1])

    result = {"rounds": a.rounds, "images_per_round": a.n, "machine": platform.processor(), "onnxruntime": onnxruntime.__version__,
              "threads": plan["threads"],
              "loop": {c: {s: {i: spread([x["ms"][s]["mean"] for x in raw[c][i]]) for i in CMD}
                           for s in ("decode", "pre", "infer", "post", "total")} for c in cases},
              "p95_total": {c: {i: spread([x["ms"]["total"]["p95"] for x in raw[c][i]]) for i in CMD} for c in cases},
              "detections": {c: {i: raw[c][i][0]["detections"] for i in CMD} for c in cases},
              "startup_ms": {i: spread(startup[i]) for i in CMD},
              "memory_mb": {i: spread(memory[i]) for i in CMD},
              "analyze_ms": {i: spread(analyse[i]) for i in CMD}}
    # paired: Rust minus Python within the same round, per case
    result["paired_total_ms"] = {c: spread([r_["ms"]["total"]["mean"] - p["ms"]["total"]["mean"]
                                            for p, r_ in zip(raw[c]["python"], raw[c]["rust"])]) for c in cases}
    result["rust_faster_rounds"] = {c: sum(r_["ms"]["total"]["mean"] < p["ms"]["total"]["mean"]
                                           for p, r_ in zip(raw[c]["python"], raw[c]["rust"])) for c in cases}
    (out / "compare.json").write_text(json.dumps(result, indent=1))

    report(result, out)


def report(result, out):
    cases = list(result["loop"])
    L = ["# Python vs Rust", "", f"Laptop CPU ({result['machine']}), {result['threads']} threads, ONNX Runtime {result['onnxruntime']} "
         f"(the same library file for both), {result['rounds']} alternating rounds of {result['images_per_round']} images. Median over rounds. NOT measured on the Jetson.", "",
         "| measure | Python | Rust | Python / Rust | verdict (rule R1) |", "|---|---|---|---|---|"]
    def row(name, d, unit):
        p, r = d["python"], d["rust"]
        # a difference counts only when the two ranges over the rounds do not overlap
        verdict = "Rust lower" if r["max"] < p["min"] else "Python lower" if p["max"] < r["min"] else "no clear difference"
        L.append(f"| {name} | {p['median']:.1f} {unit} | {r['median']:.1f} {unit} | {p['median'] / r['median']:.2f}x | {verdict} |")
    for c in cases:
        for s in ("decode", "pre", "infer", "post", "total"):
            row(f"{c}: {s}", result["loop"][c][s], "ms")
        row(f"{c}: total p95", result["p95_total"][c], "ms")
    row("cold start to first result", result["startup_ms"], "ms")
    row("peak memory", result["memory_mb"], "MB")
    row("agent analysis step", result["analyze_ms"], "ms")
    L += ["", "## Rounds in which Rust's total was lower", ""]
    L += [f"- {c}: {result['rust_faster_rounds'][c]} of {result['rounds']} (Rust minus Python, median {result['paired_total_ms'][c]['median']:+.1f} ms, "
          f"range {result['paired_total_ms'][c]['min']:+.1f} to {result['paired_total_ms'][c]['max']:+.1f})" for c in cases]
    (out / "comparison.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    subprocess.run([sys.executable, str(HERE / "plots.py"), "compare", str(out / "compare.json"), str(out)], check=True)
    print("\n".join(L))


if __name__ == "__main__":
    main()
