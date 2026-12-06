#!/usr/bin/env bash
# Build TensorRT engines ON the Jetson Nano, inside the Ultralytics JetPack 4 container (TensorRT 8.2).
# Do this BEFORE the jury slot: each FP16 engine takes about 5-10 min to build on a Nano.
#
#   bash build_engines.sh                         # every models/*.pt -> models/<name>.engine (FP16)
#   bash build_engines.sh models models/yolo11n_seed0_best.pt   # + FP32 engine of the final model
#
# Engines: imgsz 640, batch 1, static shape, ONNX opset 12, classic head with NMS after inference (nms default
# = None; for YOLO26 Ultralytics also disables the NMS-free branch on TensorRT < 8.5).
# FP32 engine: built from a copy named <name>_fp32.pt so it does not overwrite the FP16 engine.
set -euo pipefail
MODELS=${1:-models}
FINAL=${2:-}
WS=${WORKSPACE:-1}   # TensorRT builder workspace in GiB (the Nano shares 4 GB between CPU and GPU)

export_engine() {    # $1 = .pt, $2 = half True|False
  local pt=$1 half=$2 eng="${1%.pt}.engine"
  if [ -f "$eng" ]; then echo "skip $eng (exists)"; return; fi
  echo "=== $pt -> $eng (half=$half)"
  local t0=$SECONDS
  yolo export model="$pt" format=engine half="$half" imgsz=640 batch=1 opset=12 device=0 workspace="$WS" simplify=True
  echo "    built in $((SECONDS - t0)) s"
}

shopt -s nullglob
for pt in "$MODELS"/*.pt; do
  case "$pt" in *_fp32.pt) continue ;; esac
  export_engine "$pt" True
done
if [ -n "$FINAL" ]; then
  fp32="${FINAL%.pt}_fp32.pt"
  [ -f "$fp32" ] || cp "$FINAL" "$fp32"
  export_engine "$fp32" False
fi
ls -lh "$MODELS"/*.engine
