# Experiment agent (P6)

The same agent in Python (`agent.py`) and Rust (`rs/`): runs the experiments in `plan.json`, logs each one to
`runs.jsonl`, builds ablation tables and a 3-way Pareto front, applies the rules in `rules.json` and writes `report.md`.
Model work (export, accuracy, GPU energy) is a Python worker used by both, because it needs Ultralytics.

    set PY=..\data_local\venv\Scripts\python.exe
    %PY% agent.py run --plan plan.json --out out          # resumes: finished experiments are not repeated
    %PY% agent.py replay --out out                          # 30-second demo of a finished run, for the pitch
    %PY% compare.py --run out --out out\compare           # Python vs Rust speed, memory, start-up, charts
    cd rs && cargo build --release

Rust `run` needs ORT_DYLIB_PATH (onnxruntime.dll of the Python package), AGENT_DIR (this folder), AGENT_PYTHON.

Real models: add them to `models` in plan.json (name -> .pt), copy the notebook's `results.json` to `results/`,
use a new `--out` folder.

## Limits
- Latency and energy are from a laptop (i5-12500H, RTX 4060 Laptop), NOT the Jetson Nano.
- The laptop GPU throttles under load; throttled measurements are flagged in the report. Run on mains power.
- GPU time and energy are measured in **batches of 64**, so they are throughput figures, not single-frame latency.
  One image at a time left the card idle and the numbers did not change with image size (rule R7 rejected them).
- Single-frame latency comes from the CPU curve. Energy counts GPU power only; at 320 px FP16 the card is still
  partly idle, so that energy figure includes idle draw.
- The Rust detector has not been built or run on the Jetson.
- `standin-y12n` is a 1-epoch model: its accuracy numbers are meaningless, only the pipeline is real.
- The language comparison covers the CPU deployment loop; training and accuracy are Python either way.
