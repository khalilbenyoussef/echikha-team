//! Experiment agent (Rust). Same behaviour as ../agent.py.
//! `run`, `analyze` and `bench` are native; model work (export / accuracy / gpu) is delegated to the
//! Python worker because it needs Ultralytics. Environment: ORT_DYLIB_PATH, AGENT_PYTHON, AGENT_DIR.
use fast_image_resize as fr;
use ndarray::Array4;
use ort::session::{builder::GraphOptimizationLevel, Session};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error>>;
const STAGES: [&str; 4] = ["export", "accuracy", "gpu", "cpu"];

fn args_map(args: &[String]) -> BTreeMap<String, Vec<String>> {
    let mut m: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut key = String::new();
    for a in args {
        if let Some(k) = a.strip_prefix("--") {
            key = k.to_string();
            m.entry(key.clone()).or_default();
        } else {
            m.entry(key.clone()).or_default().push(a.clone());
        }
    }
    m
}

fn one(m: &BTreeMap<String, Vec<String>>, k: &str, default: &str) -> String {
    m.get(k).and_then(|v| v.first()).cloned().unwrap_or_else(|| default.to_string())
}

// ---------------------------------------------------------------- deployment loop
fn percentile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let k = (s.len() - 1) as f64 * q;
    let (lo, hi) = (k.floor() as usize, k.ceil() as usize);
    s[lo] + (s[hi] - s[lo]) * (k - lo as f64)
}

fn stats(v: &[f64]) -> Value {
    json!({"mean": v.iter().sum::<f64>() / v.len() as f64, "p50": percentile(v, 0.5), "p95": percentile(v, 0.95)})
}

struct Det { cls: usize, conf: f32, b: [f32; 4] }

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = w * h;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

fn bench(m: &BTreeMap<String, Vec<String>>) -> Res<()> {
    let model = one(m, "model", "");
    let images = one(m, "images", "");
    let n: usize = one(m, "n", "100").parse()?;
    let warmup: usize = one(m, "warmup", "5").parse()?;
    let threads: usize = one(m, "threads", "4").parse()?;
    let conf_thr: f32 = one(m, "conf", "0.25").parse()?;
    let iou_thr: f32 = one(m, "iou", "0.7").parse()?;
    let dets_path = one(m, "dets", "");
    ort::init().commit()?;
    let session = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(threads)?
        .with_inter_threads(1)?
        .commit_from_file(&model)?;
    let size = session.inputs[0].input_type.tensor_dimensions().ok_or("input is not a tensor")?[2] as usize;
    let name = session.inputs[0].name.clone();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&images)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| matches!(p.extension().and_then(|x| x.to_str()).map(str::to_lowercase).as_deref(), Some("jpg" | "jpeg" | "png")))
        .collect();
    files.sort();
    files.truncate(n);
    if files.is_empty() {
        return Err(format!("no images in {images}").into());
    }
    let mut resizer = fr::Resizer::new();
    let resize_options = fr::ResizeOptions::new().resize_alg(fr::ResizeAlg::Interpolation(fr::FilterType::Bilinear));
    let labels = ["decode", "pre", "infer", "post", "total"];
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); 5];
    let (mut count, mut dump) = (0usize, Vec::<Value>::new());
    let mut order: Vec<&PathBuf> = vec![&files[0]; warmup];
    order.extend(files.iter());
    for (i, f) in order.into_iter().enumerate() {
        let t0 = Instant::now();
        let rgb = image::open(f)?.into_rgb8();
        let t1 = Instant::now();
        let (w, h) = (rgb.width(), rgb.height());
        let r = (size as f64 / h as f64).min(size as f64 / w as f64);
        let (nw, nh) = ((w as f64 * r + 0.5) as u32, (h as f64 * r + 0.5) as u32);
        let top = ((size as f64 - nh as f64) / 2.0 - 0.1 + 0.5) as usize;
        let left = ((size as f64 - nw as f64) / 2.0 - 0.1 + 0.5) as usize;
        let src = fr::images::ImageRef::new(w, h, rgb.as_raw(), fr::PixelType::U8x3)?;
        let mut dst = fr::images::Image::new(nw, nh, fr::PixelType::U8x3);
        resizer.resize(&src, &mut dst, &resize_options)?;
        let mut x = Array4::<f32>::from_elem((1, 3, size, size), 114.0 / 255.0);
        {
            let plane = size * size;
            let data = x.as_slice_mut().ok_or("tensor not contiguous")?;
            let (red, rest) = data.split_at_mut(plane);
            let (green, blue) = rest.split_at_mut(plane);
            for (row, pixels) in dst.buffer().chunks_exact(nw as usize * 3).enumerate() {
                let start = (row + top) * size + left;
                for (col, p) in pixels.chunks_exact(3).enumerate() {
                    red[start + col] = p[0] as f32 * (1.0 / 255.0);
                    green[start + col] = p[1] as f32 * (1.0 / 255.0);
                    blue[start + col] = p[2] as f32 * (1.0 / 255.0);
                }
            }
        }
        let t2 = Instant::now();
        let outputs = session.run(ort::inputs![name.as_str() => x.view()]?)?;
        let t3 = Instant::now();
        let out = outputs[0].try_extract_tensor::<f32>()?;
        let (rows, anchors) = (out.shape()[1], out.shape()[2]);
        let data = out.as_slice().ok_or("output not contiguous")?;
        // best class per anchor, walking one class row at a time (contiguous memory)
        let mut best = data[4 * anchors..5 * anchors].to_vec();
        let mut best_cls = vec![0usize; anchors];
        for c in 5..rows {
            for (j, &v) in data[c * anchors..(c + 1) * anchors].iter().enumerate() {
                if v > best[j] {
                    best[j] = v;
                    best_cls[j] = c - 4;
                }
            }
        }
        let mut keep: Vec<usize> = (0..anchors).filter(|&j| best[j] > conf_thr).collect();
        keep.sort_by(|&a, &b| best[b].total_cmp(&best[a]));
        keep.truncate(3000);
        let (rf, wf, hf) = (r as f32, w as f32, h as f32);
        let mut found: Vec<Det> = Vec::new();
        for j in keep {
            if found.len() == 300 {
                break;
            }
            let (cx, cy, bw, bh) = (data[j], data[anchors + j], data[2 * anchors + j], data[3 * anchors + j]);
            let b = [
                ((cx - bw / 2.0 - left as f32) / rf).clamp(0.0, wf),
                ((cy - bh / 2.0 - top as f32) / rf).clamp(0.0, hf),
                ((cx + bw / 2.0 - left as f32) / rf).clamp(0.0, wf),
                ((cy + bh / 2.0 - top as f32) / rf).clamp(0.0, hf),
            ];
            let cls = best_cls[j];
            if !found.iter().any(|d| d.cls == cls && iou(&d.b, &b) > iou_thr) {
                found.push(Det { cls, conf: best[j], b });
            }
        }
        let t4 = Instant::now();
        if i < warmup {
            continue;
        }
        for (k, d) in [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0].iter().enumerate() {
            times[k].push(d.as_secs_f64() * 1000.0);
        }
        count += found.len();
        if !dets_path.is_empty() {
            let file = f.file_name().unwrap_or_default().to_string_lossy().to_string();
            for d in &found {
                dump.push(json!([file, d.cls, d.conf, d.b[0], d.b[1], d.b[2], d.b[3]]));
            }
        }
    }
    if !dets_path.is_empty() {
        std::fs::write(&dets_path, serde_json::to_string(&dump)?)?;
    }
    let mut ms = Map::new();
    for (k, label) in labels.iter().enumerate() {
        ms.insert(label.to_string(), stats(&times[k]));
    }
    println!("RESULT {}", json!({"impl": "rust", "n": files.len(), "imgsz": size, "detections": count, "ms": ms}));
    Ok(())
}

/// (model, precision) pairs whose GPU timings cannot be believed (rule R7).
fn untrusted_groups<'a>(records: impl Iterator<Item = &'a Value>) -> BTreeSet<(String, String)> {
    let mut groups: BTreeMap<(String, String), BTreeMap<u64, (f64, f64)>> = BTreeMap::new();
    for r in records.filter(|r| r["kind"] == "gpu" && r["status"] == "ok") {
        groups.entry((txt(&r["params"]["model"]), txt(&r["params"]["precision"]))).or_default().insert(
            r["params"]["imgsz"].as_u64().unwrap_or(0),
            (num(&r["metrics"]["infer_ms"]["p50"]), num(&r["metrics"]["throttled_share"])));
    }
    groups.into_iter().filter(|(_, s)| {
        let (Some(first), Some(last)) = (s.values().next(), s.values().last()) else { return false };
        s.len() > 1 && (last.0 <= 1.1 * first.0 || s.values().any(|v| v.1 > 0.1))
    }).map(|(k, _)| k).collect()
}

fn retried_groups<'a>(records: impl Iterator<Item = &'a Value>) -> BTreeSet<(String, String)> {
    records.filter(|r| r["kind"] == "gpu" && r["status"] == "ok" && r["params"]["warmup_s"].as_u64().unwrap_or(3) > 3)
        .map(|r| (txt(&r["params"]["model"]), txt(&r["params"]["precision"]))).collect()
}

/// Keep the CPU benchmark on four fast cores (child processes inherit the mask), like the Python agent.
#[cfg(windows)]
fn pin_to_fast_cores() {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn SetProcessAffinityMask(process: isize, mask: usize) -> i32;
    }
    if std::thread::available_parallelism().map_or(0, |n| n.get()) >= 8 {
        // SAFETY: plain Win32 calls on our own process with a constant mask; failure only leaves the mask unchanged
        unsafe { SetProcessAffinityMask(GetCurrentProcess(), 0b0101_0101) };
    }
}
#[cfg(not(windows))]
fn pin_to_fast_cores() {}

// ---------------------------------------------------------------- run
fn call(cmd: &mut Command) -> (Option<Value>, String) {
    match cmd.output() {
        Err(e) => (None, e.to_string()),
        Ok(o) => {
            let stdout = String::from_utf8_lossy(&o.stdout).to_string();
            let found = stdout.lines().rev().find_map(|l| l.strip_prefix("RESULT ")).and_then(|j| serde_json::from_str(j).ok());
            match found {
                Some(v) if o.status.success() => (Some(v), String::new()),
                _ => {
                    let err = String::from_utf8_lossy(&o.stderr).to_string();
                    let tail: String = err.chars().rev().take(800).collect::<Vec<_>>().into_iter().rev().collect();
                    (None, tail)
                }
            }
        }
    }
}

fn read_records(out: &Path) -> Res<BTreeMap<String, Value>> {
    let mut recs = BTreeMap::new();
    if let Ok(text) = std::fs::read_to_string(out.join("runs.jsonl")) {
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let r: Value = serde_json::from_str(line)?;
            recs.insert(r["id"].as_str().unwrap_or_default().to_string(), r); // the latest attempt wins
        }
    }
    Ok(recs)
}

fn env_dir() -> PathBuf {
    std::env::var("AGENT_DIR").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("."))
}

fn run(m: &BTreeMap<String, Vec<String>>) -> Res<()> {
    let plan: Value = serde_json::from_str(&std::fs::read_to_string(one(m, "plan", "plan.json"))?)?;
    let out = std::path::absolute(one(m, "out", "out"))?;
    std::fs::create_dir_all(out.join("models"))?;
    let done: Vec<String> = read_records(&out)?.into_iter().filter(|(_, r)| r["status"] == "ok").map(|(k, _)| k).collect();
    let python = std::env::var("AGENT_PYTHON").unwrap_or_else(|_| "python".into());
    let script = env_dir().join("agent.py");
    let probe = "import json,sys\nfrom importlib.metadata import version as v\nprint('RESULT '+json.dumps({'python':sys.version.split()[0],**{k:v(k) for k in ('torch','ultralytics','onnxruntime','numpy')}}))";
    let versions = call(Command::new(&python).args(["-c", probe])).0.ok_or("cannot read the Python versions")?;
    let me = std::env::current_exe()?;
    let text = |v: &Value| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string());

    let experiment = |kind: &str, params: Value, needs: Option<&str>, force: bool| -> Res<()> {
        let key = format!("{kind}|{}|{}|{}", text(&params["model"]), params["imgsz"], params["precision"].as_str().unwrap_or("-"));
        if done.contains(&key) && !force {
            return Ok(());
        }
        let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
        let t = Instant::now();
        let (status, metrics) = match needs {
            Some(p) if !Path::new(p).exists() => {
                let name = Path::new(p).file_name().unwrap_or_default().to_string_lossy().to_string();
                (format!("skipped: missing {name}"), Value::Null) // rule R3
            }
            _ => {
                let mut cmd = if kind == "cpu" {
                    let mut c = Command::new(&me);
                    c.args(["bench", "--model", &text(&params["onnx"]), "--images", &text(&plan["images"]),
                            "--n", &text(&plan["cpu_images"]), "--threads", &text(&plan["threads"]),
                            "--conf", &text(&plan["conf"]), "--iou", &text(&plan["iou"])]);
                    c
                } else {
                    let mut c = Command::new(&python);
                    c.arg(&script).args(["worker", kind, &params.to_string()]);
                    c
                };
                match call(&mut cmd) {
                    (Some(v), _) => ("ok".to_string(), v),
                    (None, e) => (format!("error: {e}"), Value::Null),
                }
            }
        };
        let seconds = (t.elapsed().as_secs_f64() * 100.0).round() / 100.0;
        let rec = json!({"id": key, "kind": kind, "params": params, "versions": versions, "agent": "rust",
                         "started": started, "status": status, "metrics": metrics, "seconds": seconds});
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(out.join("runs.jsonl"))?;
        writeln!(f, "{rec}")?;
        println!("{:60} {seconds:7.1}s  {key}", status.chars().take(60).collect::<String>());
        Ok(())
    };

    let models = plan["models"].as_object().ok_or("plan.models missing")?;
    let sizes = plan["imgsz"].as_array().ok_or("plan.imgsz missing")?;
    let precisions = plan["precision"].as_array().ok_or("plan.precision missing")?;
    for stage in STAGES {
        if stage == "cpu" {
            pin_to_fast_cores();
        }
        for (name, weights) in models {
            let weights = text(weights);
            for size in sizes {
                let onnx = out.join("models").join(format!("{name}_{size}.onnx")).to_string_lossy().to_string();
                let base = json!({"model": name, "imgsz": size, "weights": weights});
                let with = |extra: Value| -> Value {
                    let mut o = base.as_object().cloned().unwrap_or_default();
                    o.extend(extra.as_object().cloned().unwrap_or_default());
                    Value::Object(o)
                };
                match stage {
                    "export" => experiment("export", with(json!({"dst": onnx})), Some(&weights), false)?,
                    "cpu" => experiment("cpu", with(json!({"onnx": onnx})), Some(&onnx), false)?,
                    _ => {
                        for prec in precisions {
                            let extra = if stage == "accuracy" {
                                json!({"precision": prec, "data": plan["data"], "scratch": out.join("scratch").to_string_lossy()})
                            } else {
                                json!({"precision": prec, "images": plan["images"], "n": plan["gpu_images"], "conf": plan["conf"], "iou": plan["iou"], "warmup_s": 3, "batch": plan["gpu_batch"]})
                            };
                            experiment(stage, with(extra), Some(&weights), false)?;
                        }
                    }
                }
            }
        }
        if stage == "gpu" {
            let latest = read_records(&out)?;
            let retried = retried_groups(latest.values());
            for (name, prec) in untrusted_groups(latest.values()).difference(&retried) { // rule R7
                println!("[R7] timings of {name} {prec} are not believable: measuring again with a longer warm-up");
                let weights = models.get(name).map(text).unwrap_or_default();
                for size in sizes {
                    experiment("gpu", json!({"model": name, "imgsz": size, "weights": weights, "precision": prec,
                        "images": plan["images"], "n": plan["gpu_images"], "conf": plan["conf"], "iou": plan["iou"],
                        "warmup_s": 10, "batch": plan["gpu_batch"]}), Some(&weights), true)?;
                }
            }
        }
    }
    let results: Vec<String> = plan["results"].as_array().map(|a| a.iter().map(text).collect()).unwrap_or_default();
    analyze(&out, &results)
}

// ---------------------------------------------------------------- analyse
fn mean_std(v: &[f64]) -> (f64, f64) {
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let s = if v.len() > 1 { (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt() } else { 0.0 };
    (m, s)
}

fn num(v: &Value) -> f64 { v.as_f64().unwrap_or(f64::NAN) }
fn txt(v: &Value) -> String { v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()) }

fn analyze(out: &Path, results: &[String]) -> Res<()> {
    let rules: BTreeMap<String, Value> = serde_json::from_str(&std::fs::read_to_string(env_dir().join("rules.json"))?)?;
    let recs = read_records(out)?;
    let ok: BTreeMap<&String, &Value> = recs.iter().filter(|(_, r)| r["status"] == "ok").collect();
    let mut l: Vec<String> = vec!["# Experiment agent report".into(), String::new()];
    let mut decisions: Vec<String> = Vec::new();

    let mut groups: BTreeMap<(String, String, String), Vec<Value>> = BTreeMap::new();
    let mut screening: Vec<String> = Vec::new();
    for path in results {
        let Ok(text) = std::fs::read_to_string(path) else {
            let name = Path::new(path).file_name().unwrap_or_default().to_string_lossy().to_string();
            decisions.push(format!("[R3] {name} is missing, so its ablation is not built."));
            continue;
        };
        let d: Value = serde_json::from_str(&text)?;
        let model = Path::new(&txt(&d["model"])).file_stem().unwrap_or_default().to_string_lossy().to_string();
        if num(&d["epochs"]) < 30.0 {
            screening.push(model.clone());
        }
        for r in d["runs"].as_array().into_iter().flatten() {
            if r["status"] == "ok" && r["cut_by_time"] != true {
                groups.entry((model.clone(), txt(&r["arm"]), txt(&r["optim"]))).or_default().push(r.clone());
            }
        }
    }
    let column = |rr: &[Value], split: &str, metric: &str, scale: f64| -> Vec<f64> {
        rr.iter().map(|r| scale * num(&r[split][metric])).collect()
    };
    if !groups.is_empty() {
        l.extend(["## Ablation (mAP50-95 in %, mean +/- std over seeds)".to_string(), String::new(),
                  "| model | arm | optimiser | seeds | clean val | test | test recall |".to_string(), "|---|---|---|---|---|---|---|".to_string()]);
        for (key, rr) in &groups {
            let cells: Vec<String> = [("val_clean", "mAP50-95"), ("test", "mAP50-95"), ("test", "recall")].iter().map(|(s, m)| {
                let (mean, std) = mean_std(&column(rr, s, m, 100.0));
                if rr.len() > 1 { format!("{mean:.2} +/- {std:.2}") } else { format!("{mean:.2}") }
            }).collect();
            l.push(format!("| {} | {} | {} | {} | {} |", key.0, key.1, key.2, rr.len(), cells.join(" | ")));
        }
        l.push(String::new());
        for ((model, arm, optim), rr) in &groups {
            if arm == "A" && optim == "default" {
                continue;
            }
            if screening.contains(model) {
                decisions.push(format!("[R6] {model} arm {arm} ({optim}): screening only, too few epochs to judge."));
                continue;
            }
            let Some(base) = groups.get(&(model.clone(), "A".into(), "default".into())) else {
                decisions.push(format!("[R3] {model} arm {arm} ({optim}): no baseline run, no comparison."));
                continue;
            };
            let (m1, s1) = mean_std(&column(rr, "val_clean", "mAP50-95", 100.0));
            let (m0, s0) = mean_std(&column(base, "val_clean", "mAP50-95", 100.0));
            let (delta, spread) = (m1 - m0, s0.max(s1));
            let verdict = if base.len().min(rr.len()) < 2 { "inconclusive, run another seed" }
                else if delta > spread { "gain" }
                else if delta < -spread { "loss" }
                else { "no clear difference" };
            decisions.push(format!("[R1] {model} arm {arm} ({optim}) vs baseline: {delta:+.2} points, seed spread {spread:.2}: {verdict}."));
        }
        let mut best: Option<(&(String, String, String), f64)> = None;
        for (key, rr) in groups.iter().filter(|(k, _)| !screening.contains(&k.0)) {
            let mean = mean_std(&column(rr, "val_clean", "mAP50-95", 1.0)).0;
            if best.map_or(true, |(_, b)| mean > b) {
                best = Some((key, mean));
            }
        }
        if let Some((k, _)) = best {
            decisions.push(format!("[R2] Chosen on clean validation: {} arm {} ({}).", k.0, k.1, k.2));
        }
    }

    // what to run next: the baseline and the best other arm of each model need 3 seeds (rule R8)
    let mut proposals: Vec<(String, String)> = Vec::new();
    let judged: BTreeSet<String> = groups.keys().map(|k| k.0.clone()).filter(|m| !screening.contains(m)).collect();
    for model in judged {
        let base = (model.clone(), "A".to_string(), "default".to_string());
        let mut best_other: Option<(&(String, String, String), f64)> = None;
        for (key, rr) in groups.iter().filter(|(k, _)| k.0 == model && !(k.1 == "A" && k.2 == "default")) {
            let mean = mean_std(&column(rr, "val_clean", "mAP50-95", 1.0)).0;
            if best_other.map_or(true, |(_, b)| mean > b) {
                best_other = Some((key, mean));
            }
        }
        let mut wanted = vec![base];
        if let Some((key, _)) = best_other {
            wanted.push(key.clone());
        }
        let mut todo: Vec<String> = Vec::new();
        for key in wanted {
            let mut have: BTreeSet<u64> = groups.get(&key).into_iter().flatten().filter_map(|r| r["seed"].as_u64()).collect();
            let mut seed = 0u64;
            while have.len() < 3 {
                if have.insert(seed) {
                    todo.push(format!("[\"{}\",{seed},\"{}\"]", key.1, key.2));
                }
                seed += 1;
            }
        }
        if !todo.is_empty() {
            proposals.push((model, format!("[{}]", todo.join(","))));
        }
    }
    if !groups.is_empty() {
        l.extend(["## Next experiments proposed by the agent (a person approves and launches them)".to_string(), String::new()]);
        if proposals.is_empty() {
            l.extend(["None: every judged model has 3 seeds for its baseline and best arm.".to_string(), String::new()]);
        } else {
            for (model, runs) in &proposals {
                l.extend([format!("In the training notebook set MODEL to `{model}.pt` and RUNS to:"), String::new(),
                          "```".to_string(), runs.clone(), "```".to_string(), String::new()]);
            }
            let names: Vec<&str> = proposals.iter().map(|(m, _)| m.as_str()).collect();
            decisions.push(format!("[R8] Proposed more seeds for: {}.", names.join(", ")));
        }
    }

    struct Point { model: String, imgsz: String, precision: String, map: f64, ms: f64, total_ms: f64, joules: f64, trusted: bool }
    let bad = untrusted_groups(ok.values().copied());
    let mut points: Vec<Point> = Vec::new();
    for (key, r) in &ok {
        if r["kind"] != "gpu" {
            continue;
        }
        let acc_key = format!("accuracy{}", &key[3..]);
        if let Some(acc) = ok.get(&acc_key) {
            points.push(Point {
                model: txt(&r["params"]["model"]), imgsz: txt(&r["params"]["imgsz"]), precision: txt(&r["params"]["precision"]),
                map: 100.0 * num(&acc["metrics"]["map5095"]), ms: num(&r["metrics"]["infer_ms"]["p50"]),
                total_ms: num(&r["metrics"]["ms"]["p50"]),
                joules: num(&r["metrics"]["joules_per_image"]),
                trusted: !bad.contains(&(txt(&r["params"]["model"]), txt(&r["params"]["precision"]))),
            });
        }
    }
    let front: Vec<bool> = points.iter().map(|p| p.trusted && !points.iter().any(|q| {
        q.trusted && q.map >= p.map && q.ms <= p.ms && q.joules <= p.joules && (q.map > p.map || q.ms < p.ms || q.joules < p.joules)
    })).collect();
    if !points.is_empty() {
        l.extend(["## Accuracy, time, energy (laptop GPU working in batches, so these are throughput figures; NOT the Jetson)".to_string(), String::new(),
                  "| model | size | precision | mAP50-95 % | model ms/image | whole call ms/image | J/image | on Pareto front | timing trusted |".to_string(), "|---|---|---|---|---|---|---|---|---|".to_string()]);
        for (p, f) in points.iter().zip(&front) {
            l.push(format!("| {} | {} | {} | {:.2} | {:.2} | {:.2} | {:.3} | {} | {} |", p.model, p.imgsz, p.precision, p.map, p.ms, p.total_ms, p.joules,
                           if *f { "yes" } else { "no" }, if p.trusted { "yes" } else { "NO" }));
        }
        l.push(String::new());
        decisions.push(format!("[R5] Accuracy, batched GPU time and energy: {} of {} configurations are on the Pareto front.", front.iter().filter(|f| **f).count(), points.len()));
        let retried: Vec<String> = retried_groups(ok.values().copied()).iter().map(|(m, p)| format!("{m} {p}")).collect();
        if !retried.is_empty() {
            decisions.push(format!("[R7] Measured again with a longer warm-up because the first timings were not believable: {}.", retried.join(", ")));
        }
        for (model, prec) in &bad {
            decisions.push(format!("[R7] {model} {prec}: latency still does not behave like a real measurement; left off the Pareto front."));
        }
    }

    struct Curve { model: String, imgsz: u64, map: f64, ms: f64, trusted: bool }
    let mut curve: Vec<Curve> = Vec::new();
    for r in ok.values().filter(|r| r["kind"] == "cpu") {
        let key = format!("accuracy|{}|{}|fp32", txt(&r["params"]["model"]), r["params"]["imgsz"]);
        if let Some(acc) = ok.get(&key) {
            curve.push(Curve { model: txt(&r["params"]["model"]), imgsz: r["params"]["imgsz"].as_u64().unwrap_or(0),
                map: 100.0 * num(&acc["metrics"]["map5095"]), ms: num(&r["metrics"]["ms"]["total"]["p50"]), trusted: true });
        }
    }
    let verdicts: Vec<bool> = curve.iter().map(|p| { // rule R7, CPU: the largest size must be slower
        let sizes: BTreeMap<u64, f64> = curve.iter().filter(|q| q.model == p.model).map(|q| (q.imgsz, q.ms)).collect();
        sizes.len() < 2 || sizes.values().last().copied().unwrap_or(0.0) > 1.1 * sizes.values().next().copied().unwrap_or(0.0)
    }).collect();
    for (p, v) in curve.iter_mut().zip(verdicts) {
        p.trusted = v;
    }
    let curve_front: Vec<bool> = curve.iter().map(|p| p.trusted && !curve.iter().any(|q| {
        q.trusted && q.map >= p.map && q.ms <= p.ms && (q.map > p.map || q.ms < p.ms)
    })).collect();
    if !curve.is_empty() {
        l.extend(["## Accuracy against CPU latency (one image at a time, laptop CPU, NOT the Jetson)".to_string(), String::new(),
                  "| model | size | mAP50-95 % | ms/image (median) | on Pareto front | timing trusted |".to_string(), "|---|---|---|---|---|---|".to_string()]);
        for (p, f) in curve.iter().zip(&curve_front) {
            l.push(format!("| {} | {} | {:.2} | {:.2} | {} | {} |", p.model, p.imgsz, p.map, p.ms,
                           if *f { "yes" } else { "no" }, if p.trusted { "yes" } else { "NO" }));
        }
        l.push(String::new());
        decisions.push(format!("[R5] Accuracy against CPU latency: {} of {} configurations are on the Pareto front.",
                               curve_front.iter().filter(|f| **f).count(), curve.len()));
    }

    let cpu: Vec<&&Value> = ok.values().filter(|r| r["kind"] == "cpu").collect();
    if !cpu.is_empty() {
        l.extend(["## CPU latency of the deployment loop (laptop CPU)".to_string(), String::new(),
                  "| model | size | ms mean | ms p95 |".to_string(), "|---|---|---|---|".to_string()]);
        for r in cpu {
            l.push(format!("| {} | {} | {:.2} | {:.2} |", txt(&r["params"]["model"]), txt(&r["params"]["imgsz"]),
                           num(&r["metrics"]["ms"]["total"]["mean"]), num(&r["metrics"]["ms"]["total"]["p95"])));
        }
        l.push(String::new());
    }

    let failed = recs.values().filter(|r| r["status"] != "ok").count();
    decisions.push(format!("[R4] {} experiments succeeded and {failed} failed or were skipped; all are in runs.jsonl.", ok.len()));
    l.extend(["## Decisions".to_string(), String::new()]);
    l.extend(decisions.iter().map(|d| format!("- {d}")));
    l.push(String::new());
    l.extend(["## Workflow (from the stages actually run)", "", "```mermaid", "flowchart LR", "  plan[plan.json]"].map(String::from));
    let mut prev = "plan";
    for stage in STAGES {
        let n = ok.values().filter(|r| r["kind"] == stage).count();
        if n > 0 {
            l.push(format!("  {prev} --> {stage}[{stage}: {n} runs]"));
            prev = stage;
        }
    }
    l.push(format!("  {prev} --> analyse[analyse]"));
    l.extend(["  analyse --> report[report.md]", "```", "", "## Rules and their sources", ""].map(String::from));
    for (k, v) in &rules {
        l.push(format!("- **{k}** {} _{}_", txt(&v["rule"]), txt(&v["source"])));
    }
    std::fs::create_dir_all(out)?;
    std::fs::write(out.join("report.md"), l.join("\n") + "\n")?;
    let pareto: Vec<Value> = points.iter().zip(&front).map(|(p, f)| json!({
        "model": p.model, "imgsz": p.imgsz.parse::<u32>().unwrap_or(0), "precision": p.precision,
        "map": p.map, "ms": p.ms, "total_ms": p.total_ms, "joules": p.joules, "trusted": p.trusted, "pareto": f})).collect();
    let cpu_points: Vec<Value> = curve.iter().zip(&curve_front).map(|(p, f)| json!({
        "model": p.model, "imgsz": p.imgsz, "map": p.map, "ms": p.ms, "trusted": p.trusted, "pareto": f})).collect();
    std::fs::write(out.join("pareto_cpu.json"), serde_json::to_string_pretty(&cpu_points)?)?;
    std::fs::write(out.join("pareto.json"), serde_json::to_string_pretty(&pareto)?)?;
    let plots = env_dir().join("plots.py");
    if (!points.is_empty() || !curve.is_empty()) && plots.exists() {
        let python = std::env::var("AGENT_PYTHON").unwrap_or_else(|_| "python".into());
        Command::new(python).arg(plots).arg("pareto").arg(out).status()?;
    }
    println!("report: {}", out.join("report.md").display());
    Ok(())
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().cloned().unwrap_or_default();
    let m = args_map(args.get(1..).unwrap_or(&[]));
    match cmd.as_str() {
        "bench" => bench(&m),
        "run" => run(&m),
        "analyze" => analyze(Path::new(&one(&m, "out", "out")), m.get("results").map(Vec::as_slice).unwrap_or(&[])),
        _ => Err("usage: agent-rs run|analyze|bench".into()),
    }
}
