#!/usr/bin/env bash
# Launch unfrozen-SigLIP pi0.5 fine-tuning on lab_zu7_bimanual_relay_20261201
# warm-started from our 88.9%-dev / 83.3%-blind single-arm flagship checkpoint.
set -euo pipefail
cd /data/jaka-vla-adaptive
source /data/jaka-vla-adaptive/scripts/pi05_env.sh
export PYTHONPATH=/data/jaka-vla-adaptive:${PYTHONPATH:-}

STEPS="${1:-1800}"
NAME="${2:-lab_pi05_bimanual29_siglip_eff16_${STEPS}}"

/data/pi05-env/bin/python -u scripts/train_pi05_zu7.py \
  --dataset lab_zu7_bimanual_relay_20261201 \
  --name "$NAME" \
  --initial-checkpoint /data/jaka-vla/checkpoints/openpi/pi05_zu7_lora_h50/lab_pi05_all156_siglip_eff16_1350_20261201/1350 \
  --allow-dataset-transfer \
  --unfreeze-vision \
  --batch-size 4 \
  --grad-accum 4 \
  --steps "$STEPS" \
  --peak-lr 2e-5 \
  --decay-lr 2e-6 \
  --warmup-steps 50 \
  --num-workers 2
