#!/bin/bash
# STEP 2 - sets maximum performance, builds the engine, runs the measurements. Run inside the unzipped bundle folder:
#     bash nano_2_run.sh          (about 25-30 minutes the first time, because TensorRT builds the engine)
#     bash nano_2_run.sh trt      (also runs the trtexec model-only fallback at the end)
# Everything is saved in run_log.txt, result_*.json, tegrastats.log. The last line packs them into nano_results.tgz.
# Needs: nano_1_check.sh was run and showed a GPU provider (TensorrtExecutionProvider or CUDAExecutionProvider).
exec > >(tee run_log.txt) 2>&1
set -u

echo "== settings (say 'MAXN, jetson_clocks' in the report)"
sudo nvpmodel -m 0
sudo jetson_clocks
sudo nvpmodel -q

echo "== model check"
ls -l model.onnx; md5sum model.onnx          # must be 0c949811131c0a61b6cc50b05cf418c3

echo "== fresh engine cache (the model file may have changed since the last start)"
rm -rf trt_cache

echo "== A. FP32, 200 timed runs (the first line printed names the provider: it must NOT be CPUExecutionProvider)"
python3 board_bench.py --model model.onnx --runs 200

echo "== B. FP16, FIRST start: TensorRT builds the engine, this takes several minutes and is not the number to report"
python3 board_bench.py --model model.onnx --fp16 --runs 200

echo "== C. FP16, SECOND start: the engine is cached, this must start quickly. THIS is the number to report"
python3 board_bench.py --model model.onnx --fp16 --runs 200

echo "== D. FP16 stress test, 10 minutes. Read the USB wattmeter DURING this test and write the watts down."
sudo tegrastats --interval 1000 > tegrastats.log &
TEGRA=$!
python3 board_bench.py --model model.onnx --fp16 --minutes 10
sudo kill $TEGRA 2>/dev/null
sudo pkill tegrastats 2>/dev/null

if [ "${1:-}" = "trt" ]; then
  echo "== E. trtexec fallback (model only: no image preparation, no NMS; say so in the report)"
  /usr/src/tensorrt/bin/trtexec --onnx=model.onnx --fp16 --saveEngine=model_fp16.engine --percentile=95 --avgRuns=100
fi

echo "== pack"
tar czf nano_results.tgz check_log.txt run_log.txt result_*.json tegrastats.log 2>/dev/null
ls -l nano_results.tgz
echo "== done. Send nano_results.tgz and the wattmeter reading (watts) you wrote down."
echo "   Then:  python3 board_bench.py --watts <W> --result <the result_*fp16*.json of step D>"
