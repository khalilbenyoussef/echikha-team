"""Experiment agent (Python). Same behaviour as rs/src/main.rs.

  agent.py run     --plan plan.json --out DIR     run every experiment in the plan, then analyse
  agent.py analyze --out DIR [--results f.json..] tables, Pareto front, decisions, report.md
  agent.py bench   --model m.onnx --images DIR    CPU latency of the deployment loop
  agent.py worker  KIND JSON                      model work (export / accuracy / gpu), used by both agents
Heavy imports stay inside the functions so that start-up cost is only what a command needs.
"""
import argparse, hashlib, json, math, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = ["export", "accuracy", "gpu", "cpu"]


# ---------------------------------------------------------------- deployment loop (CPU, ONNX Runtime)
def percentile(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def stats(v):
    return {"mean": sum(v) / len(v), "p50": percentile(v, 0.5), "p95": percentile(v, 0.95)}


def bench(a):
    import cv2
    import numpy as np
    import onnxruntime as ort
    cv2.setNumThreads(1)                      # the Rust pre/post-processing is single threaded too
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = a.threads, 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    size = int(inp.shape[2])
    files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:a.n]
    assert files, f"no images in {a.images}"
    times = {k: [] for k in ("decode", "pre", "infer", "post", "total")}
    dets, count = [], 0
    for i, f in enumerate([files[0]] * a.warmup + files):
        t0 = time.perf_counter()
        img = cv2.imread(str(f))
        t1 = time.perf_counter()
        h, w = img.shape[:2]
        r = min(size / h, size / w)
        nw, nh = int(w * r + 0.5), int(h * r + 0.5)
        top, left = int((size - nh) / 2 - 0.1 + 0.5), int((size - nw) / 2 - 0.1 + 0.5)
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        img = cv2.copyMakeBorder(img, top, size - nh - top, left, size - nw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)
        t2 = time.perf_counter()
        out = sess.run(None, {inp.name: x})[0][0]          # (4 + classes, anchors)
        t3 = time.perf_counter()
        scores = out[4:]
        conf = scores.max(0)
        keep = np.nonzero(conf > a.conf)[0]
        found = []
        if keep.size:
            keep = keep[np.argsort(-conf[keep], kind="stable")][:3000]
            cls = scores[:, keep].argmax(0)
            cx, cy, bw, bh = out[0:4, keep]
            x1 = np.clip((cx - bw / 2 - left) / r, 0, w)
            y1 = np.clip((cy - bh / 2 - top) / r, 0, h)
            x2 = np.clip((cx + bw / 2 - left) / r, 0, w)
            y2 = np.clip((cy + bh / 2 - top) / r, 0, h)
            xywh = np.stack([x1, y1, x2 - x1, y2 - y1], 1)
            idx = cv2.dnn.NMSBoxesBatched(xywh.tolist(), conf[keep].tolist(), cls.tolist(), a.conf, a.iou)
            for j in sorted(np.array(idx).reshape(-1).tolist())[:300]:
                found.append([int(cls[j]), float(conf[keep[j]]), float(x1[j]), float(y1[j]), float(x2[j]), float(y2[j])])
        t4 = time.perf_counter()
        if i < a.warmup:
            continue
        for k, v in zip(times, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
            times[k].append(v * 1000)
        count += len(found)
        if a.dets:
            dets.extend([f.name] + d for d in found)
    if a.dets:
        Path(a.dets).write_text(json.dumps(dets))
    print("RESULT " + json.dumps({"impl": "python", "n": len(files), "imgsz": size, "detections": count,
                                  "ms": {k: stats(v) for k, v in times.items()}}))


# ---------------------------------------------------------------- model work
def sample_power(stop, readings):
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=power.draw,clocks_event_reasons.active", "--format=csv,noheader,nounits", "-lms", "100"],
                         stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        try:
            watts, reasons = line.split(",")
            bits = int(reasons.strip(), 16)      # 0x1 idle; 0x8 hardware, 0x20 / 0x40 thermal slowdown
            readings.append((time.perf_counter(), float(watts), bool(bits & 0x68), bool(bits & 0x1)))
        except ValueError:
            pass
        if stop.is_set():
            break
    p.kill()


def worker(kind, p):
    import shutil
    import threading
    from ultralytics import YOLO
    if kind == "export":
        dst = Path(p["dst"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".pt")
        shutil.copy(p["weights"], tmp)
        made = YOLO(str(tmp)).export(format="onnx", imgsz=p["imgsz"], opset=12, simplify=True, verbose=False)
        os.replace(made, dst)
        tmp.unlink()
        res = {"mb": dst.stat().st_size / 1e6}
    elif kind == "accuracy":
        m = YOLO(p["weights"])
        r = m.val(data=p["data"], split="val", imgsz=p["imgsz"], half=p["precision"] == "fp16", device=0,
                  workers=0, batch=8, plots=False, verbose=False, project=p["scratch"], name="val", exist_ok=True)
        res = {"map5095": float(r.box.map), "map50": float(r.box.map50), "recall": float(r.box.mr)}
    elif kind == "gpu":
        import cv2
        import torch
        import psutil
        if os.name == "nt" and psutil.cpu_count() >= 16:   # keep Windows from parking the worker on efficiency cores
            psutil.Process().cpu_affinity(list(range(8)))
        files = sorted(Path(p["images"]).iterdir())[:p["n"]]
        imgs = [cv2.imread(str(f)) for f in files]
        # downscale once, so the CPU letterbox does not starve the GPU
        imgs = [cv2.resize(i, None, fx=min(1, 640 / max(i.shape[:2])), fy=min(1, 640 / max(i.shape[:2]))) for i in imgs]
        batch = p["batch"]
        chunks = [imgs[i:i + batch] for i in range(0, len(imgs) - batch + 1, batch)]
        assert chunks, "fewer images than one batch"
        m = YOLO(p["weights"])
        kw = dict(imgsz=p["imgsz"], half=p["precision"] == "fp16", device=0, verbose=False, conf=p["conf"], iou=p["iou"], batch=batch)
        warm_end = time.perf_counter() + p.get("warmup_s", 3)
        while time.perf_counter() < warm_end:                # warm up by time so the GPU reaches its working clocks
            m.predict(chunks[0], **kw)
        stop, readings, ms, infer = threading.Event(), [], [], []
        th = threading.Thread(target=sample_power, args=(stop, readings), daemon=True)
        th.start()
        while not readings:                                  # wait for the power sampler, keeping the GPU busy
            m.predict(chunks[0], **kw)
        t_start, done = time.perf_counter(), 0
        while time.perf_counter() < t_start + p.get("seconds", 6):
            for c in chunks:
                t = time.perf_counter()
                r = m.predict(c, **kw)
                torch.cuda.synchronize()
                ms.append((time.perf_counter() - t) * 1000 / len(c))
                infer.append(r[0].speed["inference"])        # Ultralytics reports this per image
                done += len(c)
        t_end = time.perf_counter()
        stop.set()
        th.join(timeout=3)
        during = [(w, hot, idle) for t, w, hot, idle in readings if t_start <= t <= t_end]
        watts = [w for w, _, _ in during]
        assert watts, "no power readings during the measurement"
        power = sum(watts) / len(watts)
        res = {"ms": stats(ms), "infer_ms": stats(infer), "watts": power,
               "joules_per_image": power * (t_end - t_start) / done, "images": done, "batch": batch,
               "power_samples": len(watts), "throttled_share": sum(h for _, h, _ in during) / len(during),
               "idle_share": sum(d for _, _, d in during) / len(during), "gpu": torch.cuda.get_device_name(0)}
    else:
        raise SystemExit(f"unknown worker {kind}")
    print("RESULT " + json.dumps(res))


def untrusted_groups(records):
    """(model, precision) pairs whose GPU timings cannot be believed (rule R7)."""
    groups = {}
    for r in records:
        if r["kind"] == "gpu" and r["status"] == "ok":
            m = r["metrics"]
            groups.setdefault((r["params"]["model"], r["params"]["precision"]), {})[r["params"]["imgsz"]] = (
                m["infer_ms"]["p50"], m["throttled_share"])
    bad = set()
    for key, sizes in groups.items():
        if len(sizes) > 1 and (sizes[max(sizes)][0] <= 1.1 * sizes[min(sizes)][0] or any(t > 0.1 for _, t in sizes.values())):
            bad.add(key)
    return bad


# ---------------------------------------------------------------- run
def call(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
    if r.returncode or not lines:
        return None, (r.stderr or r.stdout)[-800:]
    return json.loads(lines[-1][7:]), ""


def run(a):
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    out = Path(a.out).resolve()
    (out / "models").mkdir(parents=True, exist_ok=True)
    log = out / "runs.jsonl"
    done = set()
    if log.exists():
        done = {r["id"] for r in map(json.loads, log.read_text(encoding="utf-8").splitlines()) if r.get("status") == "ok"}
    from importlib.metadata import version
    versions = {"python": sys.version.split()[0], **{k: version(k) for k in ("torch", "ultralytics", "onnxruntime", "numpy")}}
    me = [sys.executable, str(Path(__file__).resolve())]

    def experiment(kind, params, needs=None, force=False):
        key = f"{kind}|{params['model']}|{params['imgsz']}|{params.get('precision', '-')}"
        if key in done and not force:
            return True
        rec = {"id": key, "kind": kind, "params": params, "versions": versions, "agent": "python",
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        t = time.time()
        if needs and not Path(needs).exists():
            rec["status"] = f"skipped: missing {Path(needs).name}"          # rule R3
        else:
            if kind == "cpu":
                cmd = me + ["bench", "--model", params["onnx"], "--images", plan["images"], "--n", str(plan["cpu_images"]),
                            "--threads", str(plan["threads"]), "--conf", str(plan["conf"]), "--iou", str(plan["iou"])]
            else:
                cmd = me + ["worker", kind, json.dumps(params)]
            res, err = call(cmd)
            rec["status"], rec["metrics"] = ("ok", res) if res else ("error: " + err, None)
        rec["seconds"] = round(time.time() - t, 2)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{rec['status'][:60]:60s} {rec['seconds']:7.1f}s  {key}", flush=True)
        return rec["status"] == "ok"

    for stage in STAGES:                                                    # rule R3: fixed order
        if stage == "cpu" and os.name == "nt" and (os.cpu_count() or 0) >= 8:
            import psutil
            psutil.Process().cpu_affinity([0, 2, 4, 6])                     # the benchmark processes inherit this
        for name, weights in sorted(plan["models"].items()):
            for size in plan["imgsz"]:
                onnx = str(out / "models" / f"{name}_{size}.onnx")
                base = {"model": name, "imgsz": size, "weights": weights}
                if stage == "export":
                    experiment("export", {**base, "dst": onnx}, needs=weights)
                elif stage == "cpu":
                    experiment("cpu", {**base, "onnx": onnx}, needs=onnx)
                else:
                    for prec in plan["precision"]:
                        extra = ({"data": plan["data"], "scratch": str(out / "scratch")} if stage == "accuracy" else
                                 {"images": plan["images"], "n": plan["gpu_images"], "conf": plan["conf"], "iou": plan["iou"], "warmup_s": 3, "batch": plan["gpu_batch"]})
                        experiment(stage, {**base, "precision": prec, **extra}, needs=weights)
        if stage == "gpu" and log.exists():
            latest = {r["id"]: r for r in map(json.loads, log.read_text(encoding="utf-8").splitlines())}
            retried = {(r["params"]["model"], r["params"]["precision"]) for r in latest.values()
                       if r["kind"] == "gpu" and r["params"].get("warmup_s", 3) > 3}
            for name, prec in sorted(untrusted_groups(latest.values()) - retried):          # rule R7
                print(f"[R7] timings of {name} {prec} are not believable: measuring again with a longer warm-up", flush=True)
                for size in plan["imgsz"]:
                    experiment("gpu", {"model": name, "imgsz": size, "weights": plan["models"].get(name, ""), "precision": prec,
                                       "images": plan["images"], "n": plan["gpu_images"], "conf": plan["conf"],
                                       "iou": plan["iou"], "warmup_s": 10, "batch": plan["gpu_batch"]}, needs=plan["models"].get(name), force=True)
    a.results = plan.get("results", [])
    analyze(a)


# ---------------------------------------------------------------- analyse
def mean_std(v):
    m = sum(v) / len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0


def analyze(a):
    out = Path(a.out)
    rules = json.loads((HERE / "rules.json").read_text(encoding="utf-8"))
    recs = {}
    if (out / "runs.jsonl").exists():
        for line in (out / "runs.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["id"]] = r                      # the latest attempt wins
    ok = {k: r for k, r in recs.items() if r["status"] == "ok"}
    L, decisions = ["# Experiment agent report", ""], []

    # ablation from the training notebook's results.json files
    groups, screening = {}, []
    for path in a.results or []:
        if not Path(path).exists():
            decisions.append(f"[R3] {Path(path).name} is missing, so its ablation is not built.")
            continue
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        model = Path(d["model"]).stem
        if d["epochs"] < 30:
            screening.append(model)
        for r in d["runs"]:
            if r.get("status") == "ok" and not r.get("cut_by_time"):
                groups.setdefault((model, r["arm"], r["optim"]), []).append(r)
    if groups:
        L += ["## Ablation (mAP50-95 in %, mean +/- std over seeds)", "",
              "| model | arm | optimiser | seeds | clean val | test | test recall |", "|---|---|---|---|---|---|---|"]
        for key in sorted(groups):
            rr = groups[key]
            cells = []
            for split, metric in (("val_clean", "mAP50-95"), ("test", "mAP50-95"), ("test", "recall")):
                m, s = mean_std([100 * r[split][metric] for r in rr])
                cells.append(f"{m:.2f} +/- {s:.2f}" if len(rr) > 1 else f"{m:.2f}")
            L.append(f"| {key[0]} | {key[1]} | {key[2]} | {len(rr)} | " + " | ".join(cells) + " |")
        L.append("")
        for model, arm, optim in sorted(groups):
            if (arm, optim) == ("A", "default"):
                continue
            base = groups.get((model, "A", "default"))
            if model in screening:
                decisions.append(f"[R6] {model} arm {arm} ({optim}): screening only, too few epochs to judge.")
                continue
            if not base:
                decisions.append(f"[R3] {model} arm {arm} ({optim}): no baseline run, no comparison.")
                continue
            m1, s1 = mean_std([100 * r["val_clean"]["mAP50-95"] for r in groups[(model, arm, optim)]])
            m0, s0 = mean_std([100 * r["val_clean"]["mAP50-95"] for r in base])
            delta, spread = m1 - m0, max(s0, s1)
            if min(len(base), len(groups[(model, arm, optim)])) < 2:
                verdict = "inconclusive, run another seed"
            elif delta > spread:
                verdict = "gain"
            elif delta < -spread:
                verdict = "loss"
            else:
                verdict = "no clear difference"
            decisions.append(f"[R1] {model} arm {arm} ({optim}) vs baseline: {delta:+.2f} points, seed spread {spread:.2f}: {verdict}.")
        usable = [k for k in sorted(groups) if k[0] not in screening]
        if usable:
            best = max(usable, key=lambda k: mean_std([r["val_clean"]["mAP50-95"] for r in groups[k]])[0])
            decisions.append(f"[R2] Chosen on clean validation: {best[0]} arm {best[1]} ({best[2]}).")

    # what to run next: the baseline and the best other arm of each model need 3 seeds (rule R8)
    proposals = []
    for model in sorted({k[0] for k in groups} - set(screening)):
        others = [k for k in sorted(groups) if k[0] == model and k[1:] != ("A", "default")]
        best_other = max(others, key=lambda k: mean_std([r["val_clean"]["mAP50-95"] for r in groups[k]])[0], default=None)
        todo = []
        for key in [(model, "A", "default")] + ([best_other] if best_other else []):
            have = {r["seed"] for r in groups.get(key, [])}
            seed = 0
            while len(have) < 3:
                if seed not in have:
                    have.add(seed)
                    todo.append(f'["{key[1]}",{seed},"{key[2]}"]')
                seed += 1
        if todo:
            proposals.append((model, "[" + ",".join(todo) + "]"))
    if groups:
        L += ["## Next experiments proposed by the agent (a person approves and launches them)", ""]
        if proposals:
            for model, runs in proposals:
                L += [f"In the training notebook set MODEL to `{model}.pt` and RUNS to:", "", "```", runs, "```", ""]
            decisions.append(f"[R8] Proposed more seeds for: {', '.join(m for m, _ in proposals)}.")
        else:
            L += ["None: every judged model has 3 seeds for its baseline and best arm.", ""]

    # Pareto front on accuracy, latency and energy (laptop GPU)
    bad = untrusted_groups(ok.values())
    points = []
    for key in sorted(ok):
        r = ok[key]
        if r["kind"] != "gpu":
            continue
        acc = ok.get("accuracy" + key[3:])
        if acc:
            points.append({"model": r["params"]["model"], "imgsz": r["params"]["imgsz"], "precision": r["params"]["precision"],
                           "map": 100 * acc["metrics"]["map5095"], "ms": r["metrics"]["infer_ms"]["p50"],
                           "total_ms": r["metrics"]["ms"]["p50"],
                           "joules": r["metrics"]["joules_per_image"],
                           "trusted": (r["params"]["model"], r["params"]["precision"]) not in bad})
    for p in points:
        p["pareto"] = p["trusted"] and not any(q["trusted"] and q["map"] >= p["map"] and q["ms"] <= p["ms"] and q["joules"] <= p["joules"]
                              and (q["map"] > p["map"] or q["ms"] < p["ms"] or q["joules"] < p["joules"]) for q in points)
    if points:
        L += ["## Accuracy, time, energy (laptop GPU working in batches, so these are throughput figures; NOT the Jetson)", "",
              "| model | size | precision | mAP50-95 % | model ms/image | whole call ms/image | J/image | on Pareto front | timing trusted |", "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {p['model']} | {p['imgsz']} | {p['precision']} | {p['map']:.2f} | {p['ms']:.2f} | {p['total_ms']:.2f} | {p['joules']:.3f} | {'yes' if p['pareto'] else 'no'} | {'yes' if p['trusted'] else 'NO'} |"
              for p in points]
        L.append("")
        decisions.append(f"[R5] Accuracy, batched GPU time and energy: {sum(p['pareto'] for p in points)} of {len(points)} configurations are on the Pareto front.")
        retried = sorted({f"{r['params']['model']} {r['params']['precision']}" for r in ok.values()
                          if r["kind"] == "gpu" and r["params"].get("warmup_s", 3) > 3})
        if retried:
            decisions.append(f"[R7] Measured again with a longer warm-up because the first timings were not believable: {', '.join(retried)}.")
        for model, prec in sorted(bad):
            decisions.append(f"[R7] {model} {prec}: latency still does not behave like a real measurement; left off the Pareto front.")

    curve = []
    for key in sorted(ok):
        r = ok[key]
        if r["kind"] != "cpu":
            continue
        acc = ok.get(f"accuracy|{r['params']['model']}|{r['params']['imgsz']}|fp32")
        if acc:
            curve.append({"model": r["params"]["model"], "imgsz": r["params"]["imgsz"], "map": 100 * acc["metrics"]["map5095"],
                          "ms": r["metrics"]["ms"]["total"]["p50"]})
    for p in curve:                                            # rule R7, CPU: the largest size must be slower
        sizes = {q["imgsz"]: q["ms"] for q in curve if q["model"] == p["model"]}
        p["trusted"] = len(sizes) < 2 or sizes[max(sizes)] > 1.1 * sizes[min(sizes)]
    for p in curve:
        p["pareto"] = p["trusted"] and not any(q["trusted"] and q["map"] >= p["map"] and q["ms"] <= p["ms"]
                                               and (q["map"] > p["map"] or q["ms"] < p["ms"]) for q in curve)
    if curve:
        L += ["## Accuracy against CPU latency (one image at a time, laptop CPU, NOT the Jetson)", "",
              "| model | size | mAP50-95 % | ms/image (median) | on Pareto front | timing trusted |", "|---|---|---|---|---|---|"]
        L += [f"| {p['model']} | {p['imgsz']} | {p['map']:.2f} | {p['ms']:.2f} | {'yes' if p['pareto'] else 'no'} | {'yes' if p['trusted'] else 'NO'} |"
              for p in curve]
        L.append("")
        decisions.append(f"[R5] Accuracy against CPU latency: {sum(p['pareto'] for p in curve)} of {len(curve)} configurations are on the Pareto front.")

    cpu = [ok[k] for k in sorted(ok) if ok[k]["kind"] == "cpu"]
    if cpu:
        L += ["## CPU latency of the deployment loop (laptop CPU)", "",
              "| model | size | ms mean | ms p95 |", "|---|---|---|---|"]
        L += [f"| {r['params']['model']} | {r['params']['imgsz']} | {r['metrics']['ms']['total']['mean']:.2f} | {r['metrics']['ms']['total']['p95']:.2f} |"
              for r in cpu]
        L.append("")

    failed = [k for k in sorted(recs) if recs[k]["status"] != "ok"]
    decisions.append(f"[R4] {len(ok)} experiments succeeded and {len(failed)} failed or were skipped; all are in runs.jsonl.")
    L += ["## Decisions", ""] + [f"- {d}" for d in decisions] + [""]
    L += ["## Workflow (from the stages actually run)", "", "```mermaid", "flowchart LR", "  plan[plan.json]"]
    prev = "plan"
    for stage in STAGES:
        n = sum(1 for r in ok.values() if r["kind"] == stage)
        if n:
            L.append(f"  {prev} --> {stage}[{stage}: {n} runs]")
            prev = stage
    L += [f"  {prev} --> analyse[analyse]", "  analyse --> report[report.md]", "```", "", "## Rules and their sources", ""]
    L += [f"- **{k}** {rules[k]['rule']} _{rules[k]['source']}_" for k in sorted(rules)]
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_bytes(("\n".join(L) + "\n").encode("utf-8"))
    (out / "pareto_cpu.json").write_text(json.dumps(curve, indent=1), encoding="utf-8")
    (out / "pareto.json").write_text(json.dumps(points, indent=1), encoding="utf-8")
    plots = HERE / "plots.py"
    if (points or curve) and plots.exists():
        subprocess.run([sys.executable, str(plots), "pareto", str(out)])
    print(f"report: {out / 'report.md'}")


def replay(a):
    """Show a finished run step by step, for a live demo. Nothing is measured again."""
    out = Path(a.out)
    recs = [json.loads(l) for l in (out / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    report = (out / "report.md").read_text(encoding="utf-8")
    decisions = report.split("## Decisions", 1)[1].split("## Workflow", 1)[0].strip().splitlines()
    rules = json.loads((HERE / "rules.json").read_text(encoding="utf-8"))
    step = a.seconds * 0.6 / max(len(recs), 1)
    print(f"REPLAY of a finished run: {len(recs)} experiments logged, nothing is being measured now\n")
    for i, r in enumerate(recs, 1):
        kind, model, size, precision = r["id"].split("|")
        print(f"[{i:2d}/{len(recs)}] {kind:8s} {model} {size}px {precision:5s} {r['status'][:30]:6s} took {r['seconds']:.0f}s", flush=True)
        time.sleep(step)
    print("\nDECISIONS")
    for d in decisions:
        print(" " + d)
        rid = d[d.find("[") + 1:d.find("]")]
        if rid in rules:
            print(f"      why: {rules[rid]['source']}")
        time.sleep(a.seconds * 0.4 / max(len(decisions), 1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run"); s.add_argument("--plan", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("analyze"); s.add_argument("--out", required=True); s.add_argument("--results", nargs="*")
    s = sub.add_parser("bench")
    s.add_argument("--model", required=True); s.add_argument("--images", required=True)
    s.add_argument("--n", type=int, default=100); s.add_argument("--warmup", type=int, default=5)
    s.add_argument("--threads", type=int, default=4); s.add_argument("--conf", type=float, default=0.25)
    s.add_argument("--iou", type=float, default=0.7); s.add_argument("--dets")
    s = sub.add_parser("replay"); s.add_argument("--out", required=True); s.add_argument("--seconds", type=float, default=30)
    s = sub.add_parser("worker"); s.add_argument("kind"); s.add_argument("params")
    a = ap.parse_args()
    if a.cmd == "worker":
        worker(a.kind, json.loads(a.params))
    else:
        {"run": run, "analyze": analyze, "bench": bench, "replay": replay}[a.cmd](a)


if __name__ == "__main__":
    main()
