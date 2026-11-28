#!/usr/bin/env bash
# Everything in the README comes out of this script + scripts/report.py.
# Training took ~4.4h in total on a 2-core CPU (no GPU).
set -e

MODELS="keras_baseline small_cnn resnet18_lp resnet18_lpft resnet18_lpft_bnfrozen resnet18_ft mobilenetv3_ft efficientnet_b0_ft"

# 1) main comparison, 3 seeds
for seed in 0 1 2; do
  for m in $MODELS; do
    out=runs/main/$m/seed$seed
    [ -f $out/logits.npz ] && continue
    python -m dogcat.train --config configs/$m.yaml --seed $seed --out $out
  done
done

# 2) data efficiency. Smaller subsets get more epochs (up to 2x) so the
#    number of optimizer steps doesn't collapse.
for m in small_cnn resnet18_lp resnet18_ft; do
  base_ep=$(grep '^epochs:' configs/$m.yaml | awk '{print $2}')
  for frac in 0.1 0.25 0.5; do
    out=runs/data_eff/$m/frac$frac
    [ -f $out/logits.npz ] && continue
    ep=$(python -c "import math; print(math.ceil($base_ep * min(1/$frac, 2)))")
    python -m dogcat.train --config configs/$m.yaml --seed 0 --fraction $frac --epochs $ep --out $out
  done
done

# 3) evaluation: calibration + bootstrap CIs for every run, corruptions for seed 0
for d in runs/main/*/seed*; do python -m dogcat.evaluate --run $d; done
for m in $MODELS; do python -m dogcat.robustness --run runs/main/$m/seed0; done
for d in runs/data_eff/*/frac*; do python -m dogcat.evaluate --run $d; done

python scripts/report.py
