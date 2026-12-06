#!/bin/bash
# STEP 1 - read-only. Changes nothing on the board. Run inside the unzipped bundle folder:
#     bash nano_1_check.sh
# Everything is also saved in check_log.txt. Send that file back.
exec > >(tee check_log.txt) 2>&1

echo "== date";            date
echo "== board";           cat /proc/device-tree/model 2>/dev/null; echo; cat /etc/nv_tegra_release 2>/dev/null
echo "== python";          python3 --version
echo "== power mode (want: MAXN / mode 0)"; sudo nvpmodel -q
echo "== clocks";          sudo jetson_clocks --show 2>/dev/null | head -12
echo "== memory and swap"; free -m; swapon -s
echo "== temperature (millidegrees C)"; cat /sys/devices/virtual/thermal/thermal_zone*/temp 2>/dev/null
echo "== fan / throttling"; cat /sys/devices/pwm-fan/target_pwm 2>/dev/null

echo "== onnxruntime (want a GPU provider in the list, not only CPU)"
python3 -c "import onnxruntime as o; print(o.__version__); print(o.get_available_providers())" || echo "onnxruntime NOT installed or broken"
echo "== numpy / opencv"
python3 -c "import numpy, cv2; print(numpy.__version__, cv2.__version__)" || echo "numpy or cv2 missing"

echo "== TensorRT"
dpkg -l 2>/dev/null | grep -i -E "tensorrt|nvinfer" | head -5
ls -l /usr/src/tensorrt/bin/trtexec 2>/dev/null || echo "trtexec not found"

echo "== files in this folder (model.onnx must be 10634778 bytes, md5 0c949811131c0a61b6cc50b05cf418c3)"
ls -l model.onnx board_bench.py 2>/dev/null
md5sum model.onnx 2>/dev/null
ls images 2>/dev/null | wc -l | sed 's/^/images in images\/: /'
echo "== old engine cache"; ls -l trt_cache 2>/dev/null || echo "no trt_cache yet"

echo "== what else is using the board"
top -b -n1 | head -12
echo "== done. Send check_log.txt"
