#!/bin/sh
set -eu
seed="$1"
cd "$(dirname "$0")"
for recipe in lr1-w10 lr2-w00 lr2-w10 lr4-w10; do
  case "$recipe" in
    lr1-w10) lr=0.00001; warmup=0.1 ;;
    lr2-w00) lr=0.00002; warmup=0 ;;
    lr2-w10) lr=0.00002; warmup=0.1 ;;
    lr4-w10) lr=0.00004; warmup=0.1 ;;
  esac
  out="results/tuning/seed-$seed/$recipe"
  mkdir -p "$out"
  uv run --locked model.py train --architecture modernbert --seed "$seed" --epochs 4 --learning-rate "$lr" --warmup "$warmup" --run-dir "$out" > "$out/train.log" 2>&1
  rm -rf "$out/checkpoints"
done
touch "results/tuning/seed-$seed/complete"
