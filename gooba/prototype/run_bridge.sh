#!/usr/bin/env bash
# Jetson Nano: webcam + YOLO26n TensorRT engine + ESP32 telemetry -> the platform on the laptop.
#   export DEVICE_KEY='<the key the laptop server was started with>'
#   export SERVER='http://<laptop LAN IP>:8090'
#   bash run_bridge.sh                  # extra options go to jetson_bridge.py, e.g. --no-serial or --seconds 30
# Finds the ESP32 (/dev/ttyACM* or /dev/ttyUSB*) and the webcam (/dev/video0) itself; without the ESP32 it runs with
# simulated GPS/IMU (SIM badge), without the webcam with frames from ~/smalltrash/data/test/images.
set -eu
: "${DEVICE_KEY:?export DEVICE_KEY=<the key the laptop server uses>}"
: "${SERVER:?export SERVER=http://<laptop LAN IP>:8090}"
IMAGE="${IMAGE:-ultralytics/ultralytics:latest-jetson-jetpack4}"
WORK="${WORK:-$HOME/smalltrash}"                         # mounted at /work (models/, data/)
ENGINE="${ENGINE:-/work/models/yolo26n_seed0_best.engine}"
HERE="$(cd "$(dirname "$0")" && pwd)"                   # this folder, mounted read-only at /proto

DEV=(); ARGS=()
SERIAL="${SERIAL:-$(ls /dev/ttyACM* /dev/ttyUSB* 2>/dev/null | head -n1 || true)}"
if [ -n "$SERIAL" ]; then
  DEV+=(--device "$SERIAL"); ARGS+=(--serial "$SERIAL"); echo "ESP32: $SERIAL"
else
  ARGS+=(--no-serial); echo "ESP32: not found -> simulated GPS/IMU (map badge SIM)"
fi
if [ -e /dev/video0 ]; then
  DEV+=(--device /dev/video0); echo "webcam: /dev/video0"
else
  ARGS+=(--no-camera); echo "webcam: not found -> frames from $WORK/data/test/images"
fi
[ -e "$WORK/models/$(basename "$ENGINE")" ] || echo "WARNING: $WORK/models/$(basename "$ENGINE") not found"

ENVF="$(mktemp)"; chmod 600 "$ENVF"; trap 'rm -f "$ENVF"' EXIT
printf 'DEVICE_KEY=%s\n' "$DEVICE_KEY" > "$ENVF"            # the key never appears on a command line
TTY=""; [ -t 0 ] && TTY="-it"
sudo docker run --rm $TTY --runtime nvidia --ipc=host --network host ${DEV[@]+"${DEV[@]}"} \
  -v "$WORK":/work -v "$HERE":/proto:ro --env-file "$ENVF" "$IMAGE" \
  bash -c 'python3 -c "import serial" 2>/dev/null || pip3 install -q pyserial 2>/dev/null || echo "(pyserial not installed: built-in serial reader)"; exec python3 /proto/jetson_bridge.py "$@"' \
  bridge --server "$SERVER" --model "$ENGINE" ${ARGS[@]+"${ARGS[@]}"} "$@"
