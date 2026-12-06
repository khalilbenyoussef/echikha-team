# Jetson Nano: check and re-run the experiment

Files: `nano_1_check.sh`, `nano_2_run.sh` (put them in the unzipped `board_bundle_FINAL_yolo12nC` folder, next to `board_bench.py` and `model.onnx`).

## Step 0: what to tell me
Before anything: how was the 7 FPS measured? (`board_bench.py` from the bundle, `yolo predict`, PyTorch with the `.pt` file, a notebook?) Paste the exact command or screenshot.

## Step 1: check (read-only, 1 minute)
    bash nano_1_check.sh
Send `check_log.txt`. What I look for:
- power mode: `MAXN`/mode 0 (if it says 5W, that alone halves the speed)
- onnxruntime providers: must list `TensorrtExecutionProvider` or `CUDAExecutionProvider`. Only `CPUExecutionProvider` = the GPU was never used (that explains ~7 FPS).
- TensorRT installed, `trtexec` present
- `model.onnx` is 10634778 bytes, md5 `0c949811131c0a61b6cc50b05cf418c3` (our model, not another file)
- temperature, memory and swap, and nothing else heavy running

## Step 2: if the providers line has no GPU
Install the `onnxruntime-gpu` wheel for JetPack 4.6 / Python 3.6 from NVIDIA's Jetson Zoo page (search: "Jetson Zoo onnxruntime"), then repeat step 1. Do not use a PyTorch or Ultralytics path for the jury numbers.

## Step 3: re-run the experiment (about 25-30 min the first time)
    bash nano_2_run.sh
It does, in order: MAXN + jetson_clocks, deletes the old engine cache, FP32 runs, FP16 first start (engine build), FP16 second start (**the number to report**), a 10-minute FP16 stress test with `tegrastats` logging, then packs `nano_results.tgz`.
- During the 10-minute test, read the USB wattmeter and write the watts down.
- Afterwards: `python3 board_bench.py --watts <W> --result <the result_*fp16*.json from the stress run>`
- Send me `nano_results.tgz` and the watts.

## If the engine build fails or FP16 stays low
    bash nano_2_run.sh trt
It adds the `trtexec` fallback (model only; the report must say "model only"). Send `run_log.txt`, especially the error line. If the error is about an unsupported layer, YOLO12's attention does not convert on this TensorRT; then we decide about a teammate's YOLO11n.

## Rules for a valid number
- Input 640 x 640 (the default in the script).
- The engine line must not say `CPUExecutionProvider`.
- Quote the second FP16 start, not the first (the first includes the engine build).
- Say in the report: MAXN, `jetson_clocks`, FP16, TensorRT.
- If the board gets hot: note the temperature and whether `run_log.txt` shows the FPS dropping over the 10 minutes (throttling).

## What the points are (Jetson category)
FPS: >=30 -> 6 pts, 15-30 -> 4, 5-15 -> 2, <5 -> 1. p95 latency: <40 ms -> 4, 40-100 -> 2, >100 -> 1.
