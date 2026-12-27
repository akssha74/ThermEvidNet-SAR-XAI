#!/usr/bin/env bash
# Waits for the master suite, resumes it if it stopped early, then runs the fair XAI comparison and latency benchmark.
set -e
S="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"
cd $S
while pgrep -f "code/run_master_suite.py" >/dev/null; do sleep 30; done
$PY -u code/run_master_suite.py   # skips completed runs

# Baseline checkpoints were deleted after the first XAI pass; retrain them in a separate folder.
CK=$S/experiments/xai_ckpts
for ds in hituav airesq; do
  for m in centerdet_bb monoproto; do
    $PY -u code/train.py --dataset $ds --model $m --seed 42 --epochs 12 --batch_size 12 --lr 5e-4 --save_ckpt --out_dir $CK/${ds}_$m
  done
  $PY -u code/xai_fair.py --dataset $ds --te experiments/${ds}_thermevid_s42/best_fp16.pt \
    --bb $CK/${ds}_centerdet_bb/best_fp16.pt --mp $CK/${ds}_monoproto/best_fp16.pt
done
$PY -u code/bench_latency.py
$PY -u code/aggregate_results.py
echo POST_SUITE_COMPLETE
