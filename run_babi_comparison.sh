#!/usr/bin/env bash
set -euo pipefail

configs=(
  configs/babi_qa1_resonant.yml
  configs/babi_qa1_transformer.yml
  configs/babi_qa1_lstm.yml
)

for cfg in "${configs[@]}"; do
  echo "== ${cfg} =="
  python train_babi.py --config "${cfg}"
done
