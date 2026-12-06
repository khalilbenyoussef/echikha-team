# Board benchmark: Jetson Nano B01 and Raspberry Pi 5

Copy `bundle.zip` to the board, unzip it, and work inside that folder.

## Raspberry Pi 5 (Raspberry Pi OS 64-bit, needs internet once)
Step 1, the safe path (ONNX Runtime on the CPU, small install):

    python3 -m venv venv && . venv/bin/activate
    pip install numpy opencv-python-headless onnxruntime
    python3 board_bench.py --model model.onnx --minutes 10

Step 2, only after step 1 has given numbers (NCNN, usually faster; large download):

    pip install ultralytics ncnn
    yolo export model=model.pt format=ncnn imgsz=640 half=True       # makes model_ncnn_model/
    python3 board_bench.py --model model_ncnn_model --minutes 10

## Jetson Nano B01 (JetPack 4.6.1, Python 3.6)
Install the `onnxruntime-gpu` wheel for JetPack 4.6 / Python 3.6 from NVIDIA's Jetson Zoo page, then:

    sudo nvpmodel -m 0 && sudo jetson_clocks                         # maximum performance; say so in the report
    python3 board_bench.py --model model.onnx                        # FP32
    python3 board_bench.py --model model.onnx --fp16 --minutes 10    # TensorRT FP16

The first start of each precision builds the engine (several minutes) and stores it in `trt_cache/`; the second start
must be quick: check this before the jury slot, and delete `trt_cache/` whenever the model file changes.
If the engine line says CPUExecutionProvider, the numbers are not valid for the GPU category.

Fallback without any Python package (model only: no image preparation, no NMS, so say "model only" in the report):

    /usr/src/tensorrt/bin/trtexec --onnx=model.onnx --fp16 --saveEngine=model_fp16.engine --percentile=95 --avgRuns=100

If YOLO12 does not build on this TensorRT (its attention layers may not), use a teammate's YOLO11n `.onnx` here.

## Energy (USB wattmeter)
Read the watts while the stress test runs (the energy is computed with the stress-test FPS), then:

    python3 board_bench.py --watts 7.2 --result result_model_fp16_HHMMSS.json

## Accuracy kept after FP16 (needs the test images copied to the board)
    python3 board_bench.py --model model.onnx --predict test_images
    python3 board_bench.py --model model.onnx --fp16 --predict test_images
    # on the PC:
    python score.py predictions_model.json predictions_model_fp16.json --labels test/labels --images test/images

## Status
Tested only on the PC (ONNX Runtime, CPU). The Jetson TensorRT path and the Pi NCNN path have NOT been run yet.
