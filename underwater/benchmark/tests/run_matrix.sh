#!/bin/bash
# Step-4 laptop matrix: nb_ultralytics PLAN presets x JOB 1 / 2 / both in SMOKE mode on one GPU, each zip checked by
# check_zip.py, bulky outputs pruned after each run (zip + executed notebook kept; C: is nearly full).
#   bash underwater/benchmark/tests/run_matrix.sh underwater/data/standin_abl standin abl-1:1 abl-1:both ...
cd "$(dirname "$0")/../../.."  # repo root
P=.venv/Scripts/python; S=underwater/benchmark/run_local_smoke.py; SM=underwater/data/smoke; W=$SM/nb_ultralytics
DATA=$1; DTAG=$2; shift 2
for spec in "$@"; do
  plan=${spec%:*}; job=${spec#*:}
  tag=s4-$DTAG-$plan-$job; dir=$SM/nb_ultralytics_$tag
  mkdir -p $dir; cp -n $W/yolo26n.pt $W/yolo11n.pt $W/yolo12n.pt $dir/ 2>/dev/null
  t0=$(date +%s)
  $P $S nb_ultralytics --plan $plan --job $job --data $DATA --tag $tag > $SM/$tag.log 2>&1; rc=$?
  n=1; [ "$job" = both ] && n=2
  z=$(ls $dir/*_results.zip 2>/dev/null | head -1)
  if [ -z "$z" ]; then echo "$tag: exit $rc, NO ZIP"; else
    chk=$($P underwater/benchmark/tests/check_zip.py "$z" $tag $n | tail -1); echo "$tag: exit $rc in $(( $(date +%s) - t0 ))s, $chk"; fi
  rm -rf $dir/runs $dir/preds $dir/data_work $dir/bench_src $dir/jobs $dir/*.pt
  find $dir -mindepth 1 -maxdepth 1 -type d ! -name logs -exec rm -rf {} +
done
