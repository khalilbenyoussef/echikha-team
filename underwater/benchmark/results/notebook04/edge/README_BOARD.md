# SmallTrash-Net - edge package (GREENATHON 1.0, P5) - 2019 Jetson Nano or Raspberry Pi 5

- `board_nano.pt`: yolo26n + aug, val mAP50-95 0.619, UW-Enh on the board: False
- `board_pi5.pt`: yolo26n + aug, val mAP50-95 0.619, UW-Enh on the board: False

The scripts detect the board themselves (Jetson -> TensorRT FP16 engine, Raspberry Pi -> NCNN). Input is always 640x640.
Run every command from inside this folder.

## A. 2019 Jetson Nano (JetPack 4.6)
1. `sudo docker run -it --rm --ipc=host --runtime=nvidia -v $PWD:/w -w /w ultralytics/ultralytics:latest-jetson-jetpack4`
   (power, temperature: add `-v /usr/bin/tegrastats:/usr/bin/tegrastats`, or run outside docker if ultralytics is installed there)
2. Outside docker, max performance: `sudo nvpmodel -m 0 && sudo jetson_clocks`. Use the 5 V 4 A barrel jack, with the fan on.
3. Run `python3 board_bench.py --map` once before your slot. The first run builds the FP16 TensorRT engine (several minutes).
4. Measured run: `python3 board_bench.py --watts <USB meter W> --map`. INT8 is not used on this board, because FP16 is faster on Maxwell.

## B. Raspberry Pi 5 (64-bit Raspberry Pi OS)
1. `python3 -m venv ~/yolo && source ~/yolo/bin/activate && pip install ultralytics ncnn`
2. Use the official 27 W USB-C supply, with the active cooler fitted. Put the USB-C power meter between the supply and the Pi.
3. `python3 board_bench.py --map` runs NCNN FP32. Add `--fp16` for the FP16 model, which gives the quantisation accuracy check.
4. Measured run: `python3 board_bench.py --watts <USB meter W> --map`.
   Power is also read from the Pi's PMIC (vcgencmd); the USB meter is the reference.
   Temperature, ARM clock and `get_throttled` flags are logged.
   If the NCNN folders are missing: `yolo export model=board_pi5.pt format=ncnn imgsz=640`, then rename `board_pi5_ncnn_model` to `board_pi5_fp32_ncnn_model`.

## Output (both boards)
- FPS and latency p50 / p95
- RAM: process and board
- Model size
- Power: board sensor and/or USB meter, J/image, FPS/W
- Temperatures, throttling
- GFLOPs / params
- On-board mAP50-95 / recall

Then `python3 pareto_board.py` draws the precision-latency-energy curve from every `bench_*.json`.

## Demo
`python3 board_run.py --source 0 --show` (camera), or `--source video.mp4 --save`. UW-Enh is applied automatically when the model was trained with it.
