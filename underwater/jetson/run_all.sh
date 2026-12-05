#!/usr/bin/env bash
# Full jury measurement on the Jetson Nano in < 10 minutes (run on the HOST, not inside Docker).
# Needs the engines already built (build_engines.sh) and the folder layout from SETUP_JETSON.md:
#   models/*.engine (+ the .pt next to them for params/GFLOPs)   data/test/images/   data/valid/   data/data.yaml
#
#   bash run_all.sh                                  # benchmark every engine, prompts for the USB wattmeter
#   FINAL=yolo11n_seed0_best bash run_all.sh         # + FP32 vs FP16 mAP of the final model (needs <FINAL>_fp32.engine)
#   WATTS=6.5 NO_PROMPT=1 bash run_all.sh            # non-interactive
set -uo pipefail
cd "$(dirname "$0")"
IMAGE=${IMAGE:-ultralytics/ultralytics:latest-jetson-jetpack4}
FINAL=${FINAL:-}
RUNS=${RUNS:-300}
mkdir -p out
T0=$SECONDS

ls models/*.engine >/dev/null 2>&1 || { echo "no models/*.engine: run build_engines.sh first (inside the container)"; exit 1; }

echo "=== performance mode: MAXN + locked clocks + fan"
sudo nvpmodel -m 0
sudo jetson_clocks
sudo sh -c 'echo 255 > /sys/devices/pwm-fan/target_pwm' 2>/dev/null || echo "(no PWM fan node)"
sudo nvpmodel -q | head -2
sleep 5   # let the clocks settle

echo "=== tegrastats on the host -> out/tegrastats.log"
sudo tegrastats --stop >/dev/null 2>&1 || true
rm -f out/tegrastats.log
sudo tegrastats --interval 500 --logfile out/tegrastats.log --start

TTY=""; [ -t 0 ] && TTY="-it"
PROMPT=""; [ -n "${NO_PROMPT:-}" ] && PROMPT="--no-prompt"
W=""; [ -n "${WATTS:-}" ] && W="--watts $WATTS"
QUANT=""
if [ -n "$FINAL" ]; then
  QUANT="python3 quant_eval_jetson.py --fp32 models/${FINAL}_fp32.engine --fp16 models/${FINAL}.engine --data data/data.yaml --max-images 200 --out out"
fi

sudo docker run --rm $TTY --runtime nvidia --ipc=host -v "$PWD":/work -w /work "$IMAGE" bash -c "
  set -e
  python3 bench_jetson.py --engines 'models/*.engine' --images data/test/images --runs $RUNS \
      --tegrastats-log out/tegrastats.log --out out $W $PROMPT
  $QUANT
"
RC=$?
sudo tegrastats --stop || true
echo "=== done in $(( (SECONDS - T0) / 60 )) min $(( (SECONDS - T0) % 60 )) s (exit $RC)"
echo "copy out/bench_jetson_*.json and out/quant_eval_*.json to underwater/benchmark/results/board/ and run aggregate.py"
exit $RC
