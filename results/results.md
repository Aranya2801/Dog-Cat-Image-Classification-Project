## Main comparison (test = 1000 held-out images)

| Model | Params | Input | Test acc % (mean ± sd, 3 seeds) | 95% CI (seed 0) | ROC-AUC | ECE % (raw → temp. scaled) | Train time (min, 2-core CPU) |
|---|---|---|---|---|---|---|---|
| v1 Keras CNN (64px, scratch) | 0.81M | 64 | **74.6** ± 1.0 | 72.8–78.0 | 0.821 | 4.8 → 3.0 | 1 |
| Small CNN + BN (128px, scratch) | 1.16M | 128 | **79.5** ± 0.7 | 76.5–81.5 | 0.880 | 3.8 → 4.6 | 25 |
| ResNet-18 linear probe | 11.18M | 160 | **98.3** ± 0.0 | 97.5–99.1 | 0.999 | 1.8 → 0.9 | 6 |
| ResNet-18 LP-FT | 11.18M | 160 | **97.3** ± 0.2 | 96.3–98.3 | 0.998 | 3.8 → 1.7 | 13 |
| ResNet-18 LP-FT, BN frozen | 11.18M | 160 | **98.2** ± 0.3 | 97.6–99.1 | 0.999 | 0.9 → 0.9 | 13 |
| ResNet-18 fine-tune | 11.18M | 160 | **97.6** ± 0.3 | 96.3–98.2 | 0.998 | 2.3 → 0.9 | 5 |
| MobileNetV3-L fine-tune | 4.20M | 160 | **96.4** ± 0.1 | 95.3–97.6 | 0.994 | 2.9 → 1.3 | 3 |
| EfficientNet-B0 fine-tune | 4.01M | 160 | **95.5** ± 0.4 | 93.8–96.5 | 0.993 | 3.3 → 1.8 | 6 |

## McNemar tests (seed 0, paired on the same test images)

- resnet18_lp vs resnet18_ft: b=20, c=10, p=0.1
- resnet18_lpft vs resnet18_ft: b=8, c=8, p=0.803
- resnet18_lp vs resnet18_lpft: b=21, c=11, p=0.112
- resnet18_lpft vs resnet18_lpft_bnfrozen: b=6, c=17, p=0.0371
- resnet18_lp vs resnet18_lpft_bnfrozen: b=10, c=11, p=1
- resnet18_ft vs efficientnet_b0_ft: b=38, c=17, p=0.007
- keras_baseline vs small_cnn: b=109, c=145, p=0.0281
- small_cnn vs resnet18_lp: b=9, c=202, p=6.92e-40

## Data efficiency (seed 0)

| Train images | Small CNN + BN (128px, scratch) | ResNet-18 linear probe | ResNet-18 fine-tune |
|---|---|---|---|
| 170 | 68.6 | 97.0 | 93.2 |
| 424 | 75.5 | 97.2 | 96.1 |
| 850 | 77.6 | 97.9 | 96.4 |
| 1700 | 79.0 | 98.3 | 97.3 |

## Robustness (seed 0, mean over 3 severities)

| Model | Clean | Noise | Blur | Dark | JPEG | Low-res | Mean corrupted | Drop |
|---|---|---|---|---|---|---|---|---|
| v1 Keras CNN (64px, scratch) | 75.6 | 74.7 | 73.4 | 58.2 | 74.7 | 74.2 | 71.0 | 4.6 |
| Small CNN + BN (128px, scratch) | 79.1 | 69.9 | 70.9 | 63.0 | 77.1 | 73.7 | 70.9 | 8.2 |
| ResNet-18 linear probe | 98.3 | 94.6 | 92.6 | 98.0 | 92.4 | 93.7 | 94.3 | 4.0 |
| ResNet-18 LP-FT | 97.3 | 84.6 | 86.7 | 94.0 | 87.8 | 88.4 | 88.3 | 9.0 |
| ResNet-18 LP-FT, BN frozen | 98.4 | 93.8 | 92.7 | 97.5 | 92.4 | 94.0 | 94.1 | 4.3 |
| ResNet-18 fine-tune | 97.3 | 87.4 | 81.7 | 94.5 | 89.2 | 86.4 | 87.8 | 9.5 |
| MobileNetV3-L fine-tune | 96.5 | 61.3 | 76.2 | 90.6 | 82.1 | 80.5 | 78.2 | 18.3 |
| EfficientNet-B0 fine-tune | 95.2 | 62.2 | 73.4 | 90.0 | 85.0 | 77.4 | 77.6 | 17.6 |
