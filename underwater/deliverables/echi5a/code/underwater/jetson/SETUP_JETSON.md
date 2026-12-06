# Jetson Nano B01: setup and jury measurement

Board: Jetson Nano B01 4 GB, JetPack 4.6 (L4T R32.6/R32.7), TensorRT 8.2, Maxwell GPU. Only FP16 helps here:
INT8 gives no speed-up on Maxwell, so it is not tested. Jury scale at 640x640: **FPS >= 30 and latency p95 < 40 ms**
for full points (end-to-end).

Only the YOLO models (YOLO11n / YOLO26n / YOLOv12n) run on the board. RF-DETR and D-FINE use `GridSample`
(deformable attention), and TensorRT 8.2 has no native support for it. They are compared on the Kaggle GPU only.

## 1. Power, cooling, performance mode

Power chain: **5 V >= 3 A charger -> USB wattmeter -> USB-to-barrel cable (5.5 x 2.1 mm) -> barrel jack J25**.
Put the **J48 jumper ON**, otherwise the board ignores the barrel jack.
- The wattmeter shows the whole board input (cable losses included). `bench_jetson.py` also logs `POM_5V_IN`
  (the board's INA3221 at the 5 V input) as a cross-check.
- If the voltage on the wattmeter drops under ~4.8 V under load, the Nano throttles or reboots. Use a shorter or
  thicker cable, or a better charger.

```bash
sudo nvpmodel -m 0          # MAXN (10 W). -m 1 is the 5 W mode
sudo jetson_clocks          # lock CPU/GPU/EMC clocks at max (also sets the fan to max)
sudo jetson_clocks --show   # check: GPU MinFreq = MaxFreq = 921600000
sudo sh -c 'echo 255 > /sys/devices/pwm-fan/target_pwm'   # 4-pin PWM fan at full speed
```
`run_all.sh` does all of this itself. A heatsink fan is required: without one, the GPU throttles after a few
minutes of benchmarking, and the json then reports `throttling.gpu_clock_drop: true`.

Swap (needed to build engines on 4 GB): do this once.
```bash
sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

## 2. Docker image (pull it BEFORE the hackathon day, it is several GB)

```bash
t=ultralytics/ultralytics:latest-jetson-jetpack4
sudo docker pull $t
# interactive shell with the project folder mounted at /work:
sudo docker run -it --rm --ipc=host --runtime=nvidia -v ~/smalltrash:/work -w /work $t
```
The image contains Python 3.8, PyTorch with CUDA, TensorRT 8.2 Python bindings, Ultralytics and the `yolo` CLI.

## 3. Copy the models and data to the Nano

Folder on the Nano: `~/smalltrash/` = this `jetson/` folder + `models/` + `data/`.
```
~/smalltrash/
  bench_jetson.py  quant_eval_jetson.py  build_engines.sh  run_all.sh
  underwater.py                (copy of benchmark/src/common/underwater.py: uw colour correction)
  models/yolo11n_seed0_best.pt  yolo26n_seed0_best.pt  yolo12n_seed0_best.pt   (from the Kaggle result zips)
  models/yolo26n_A1_seed0_best.pt ...  (ablation runs trained on uw-corrected images, if any)
  data/test/images/            (test images, for the speed benchmark)
  data/valid/images/  data/valid/labels/   (for the FP32 vs FP16 mAP check)
  data/data.yaml
```
From the laptop (replace `<ip>`):
```bash
ssh jetson@<ip> mkdir -p smalltrash/models smalltrash/data
scp underwater/jetson/*.py underwater/jetson/*.sh underwater/benchmark/src/common/underwater.py jetson@<ip>:smalltrash/
scp yolo11n/yolo11n_seed0_best.pt yolo26n/yolo26n_seed0_best.pt yolo12n/yolo12n_seed0_best.pt jetson@<ip>:smalltrash/models/
scp -r <dataset>/test <dataset>/valid jetson@<ip>:smalltrash/data/
```
`data/data.yaml`: use the same class order as the training `data.yaml`:
```yaml
path: /work/data
train: valid/images
val: valid/images
names: [class0, class1, ...]
```

## 4. Build the TensorRT engines (once, before the jury slot)

Inside the container (step 2):
```bash
bash build_engines.sh models models/yolo11n_seed0_best.pt   # FP16 for every .pt + FP32 of the final model
```
This runs `yolo export format=engine half=True imgsz=640 opset=12 batch=1` for each `.pt`, which takes about
5-10 min per model on the Nano. The FP32 engine is `models/<final>_fp32.engine`. Engines are tied to this board
and this TensorRT version: build them on the Nano, never copy them from another machine.

## 5. Jury measurement (< 10 min)

On the **host** (not in the container):
```bash
cd ~/smalltrash
FINAL=yolo11n_seed0_best bash run_all.sh
```
1. Sets MAXN + jetson_clocks + fan, then starts `tegrastats --logfile out/tegrastats.log`.
2. `bench_jetson.py` runs for each engine (FP16 engines + the FP32 one): 30 warm-up + 300 runs at 640x640,
   batch 1, test images preloaded in RAM.
   - (a) TensorRT inference only and (b) end-to-end (pre-process + inference + NMS): FPS, p50, p95.
   - RAM, temperatures and clocks before/after (throttling check), `POM_5V_IN` power, size, params, GFLOPs.
   - While the model keeps running, it asks for the **USB wattmeter reading (W)**. It then computes J/image
     and FPS/W.
   - Engines trained on uw-corrected images (`*_A1_*`, `*_A3_*`) get `--preproc uw` automatically: the colour
     correction (`underwater.py`) runs on every raw frame inside the end-to-end time, and is also reported
     alone (`uw_correction` p50/p95). To measure the cost of uw on any engine:
     `python3 bench_jetson.py --engines models/yolo26n_seed0_best.engine --images data/test/images --preproc uw`
     (writes `bench_jetson_<engine>_uw.json`).
3. `quant_eval_jetson.py`: mAP50-95 / mAP50 of the FP32 vs FP16 engine on 200 val images (Ultralytics val).

Output: `out/bench_jetson_<model>[_uw].json`, `out/quant_eval_<model>.json`. Copy them to
`underwater/benchmark/results/board/` on the laptop and run `python underwater/benchmark/aggregate.py`. It adds the
Nano columns and the jury FPS level, then picks the embedded model: the best test mAP50-95 among models with
end-to-end FPS >= 30 and p95 < 40 ms.

Timing: about 30-60 s per engine (plus your wattmeter reading) and about 1-2 min for the FP32/FP16 check, so 4 engines
take about 5-7 min. Non-interactive: `WATTS=6.4 NO_PROMPT=1 bash run_all.sh`. Fewer runs if short on time: `RUNS=200`.

## Troubleshooting
- `tegrastats` log empty: the script falls back to sysfs (thermal zones, INA3221, GPU devfreq). The json
  field `power.source` says which source it used.
- Engine build killed (out of memory): enable swap (section 1), close the desktop (`sudo systemctl isolate
  multi-user.target`), or lower the workspace: `WORKSPACE=0.5 bash build_engines.sh ...`.
- `yolo export` tries to pip-install `onnxslim` or `onnx` and there is no internet: export with `simplify=False`
  (edit `build_engines.sh`), or connect the Nano once before the event.
- End-to-end FPS well below the inference-only FPS: the 4-core A57 CPU (letterbox + NMS) is the bottleneck.
  `--conf 0.25` (the default) keeps NMS cheap. Report both numbers.
- `--preproc uw: underwater.py not found`: copy `underwater/benchmark/src/common/underwater.py` next to
  `bench_jetson.py`. The uw correction runs on the CPU (laptop: about 4-7 ms per 640x640 frame). On the A57 it
  costs several times more and may push p95 above 40 ms: `uw_correction` in the json shows exactly how much.
