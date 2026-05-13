#!/usr/bin/env bash
set -euo pipefail

configs=(
  configs/babi_qa1_resonant_10k.yml
  configs/babi_qa1_transformer_10k.yml
  configs/babi_qa1_lstm_10k.yml
  configs/babi_qa1_gru_10k.yml
)

for cfg in "${configs[@]}"; do
  echo "== ${cfg} =="
  python train_babi.py --config "${cfg}"
done
