# Cats vs Dogs with 2,000 images: what actually helps?

This started as my first deep learning project: a small Keras CNN that told cats
from dogs at about 80% accuracy (it's still in [`legacy/`](legacy/)). Coming back
to it later, I wanted to answer questions the first version couldn't:

1. How much of the gap between a from-scratch CNN and a "real" model is just ImageNet pretraining?
2. Is full fine-tuning actually better than training a linear layer on frozen features when data is small?
3. Are the models' confidences trustworthy, and how do they hold up on blurry, dark or compressed photos?
4. What are they looking at when they decide?

Everything below was run on 2 CPU cores, no GPU, so the setup is deliberately small.
All numbers come from `scripts/run_experiments.sh` + `scripts/report.py`; the raw metrics for every
run are committed under `runs/`.

## Main findings

- **Pretraining is almost the whole story.** The best from-scratch CNN gets 79.5 ± 0.7% test accuracy.
  A frozen ImageNet ResNet-18 with only the final linear layer trained (1,026 trainable parameters) gets 98.3%.
  With just 170 training images the linear probe still gets 97.0%.
- **Plain fine-tuning did slightly worse than the linear probe** (97.6 ± 0.3% vs 98.3%, lower on all 3 seeds)
  and was clearly less robust: 87.8% vs 94.3% mean accuracy on corrupted test images.
- **In this setup the culprit was BatchNorm.** LP-FT (Kumar et al., 2022), the usual fix, didn't help
  (97.3%, 88.3% corrupted). Val accuracy dropped from 98% to 94% in the first epoch after unfreezing, even with a
  trained head and a small learning rate. Keeping the BN layers in eval mode during LP-FT recovered everything:
  98.2 ± 0.3% clean, 94.1% corrupted, and it barely needs temperature scaling (T ≈ 0.96).
- **Lightweight fine-tuned models break under noise.** MobileNetV3 and EfficientNet-B0 drop below 50% at the
  strongest Gaussian noise level, which is worse than the 64×64 v1 CNN (72%) on the same images.
- **Temperature scaling helped most models, not all.** It lowered ECE for 6 of the 8. The fine-tuned
  EfficientNet/MobileNet were over-confident (T = 3.0–5.0) and the ResNet fine-tune/linear probe under-confident
  (T = 0.5–0.7). For the scratch CNN it made ECE slightly worse.

## Setup

**Data.** [`cats_and_dogs_filtered`](https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip),
the 2k/1k subset of the Kaggle *Dogs vs. Cats* data that the TensorFlow tutorials use.

| split | where from | images |
|---|---|---|
| train | `train/` minus val | 1,700 (850 / 850) |
| val | stratified sample of `train/`, fixed seed, saved in `data/splits.json` | 300 |
| test | `validation/` folder, used once at the end | 1,000 |

v1 used the test images as `validation_data` and reported the best of those numbers, which leaks. Here
epoch selection and the temperature for calibration only ever see the val split.

**Models.**

| name | what it is |
|---|---|
| `keras_baseline` | the v1 Keras model ported 1:1 (2 conv layers, 64×64, 813k params, same augmentation) |
| `small_cnn` | from-scratch CNN I'd write today: 7 conv layers with BN, global avg pool, 128×128, 1.2M params |
| `resnet18_lp` | ImageNet ResNet-18, backbone frozen, BN in eval mode, only the fc layer trains |
| `resnet18_ft` | same network, everything trains (head lr 1e-3, backbone lr 2e-4) |
| `resnet18_lpft` | start from the `resnet18_lp` checkpoint of the same seed, then fine-tune everything at lr 1e-4 |
| `resnet18_lpft_bnfrozen` | as above but BN layers stay in eval mode (running stats frozen, affine weights still train) |
| `mobilenetv3_ft`, `efficientnet_b0_ft` | ImageNet MobileNetV3-Large / EfficientNet-B0, full fine-tune |

Pretrained weights are timm's default ImageNet-1k checkpoints. Pretrained models use 160×160 input,
AdamW, cosine schedule with 1 warm-up epoch, 6–8 epochs. Scratch models get 25 epochs. Batch size 32
everywhere. All configs are in [`configs/`](configs/).

**Evaluation.** Test accuracy over 3 seeds (seed changes init, data order and augmentation; the split is
fixed), a 95% bootstrap CI on seed 0, ROC-AUC, expected calibration error (15 bins) before and after
temperature scaling, McNemar tests between models on the same test images, and accuracy on 5 corruption
types × 3 severities (Gaussian noise, blur, darkening, JPEG, downsampling), loosely following ImageNet-C.

## Results

| Model | Params | Input | Test acc % (mean ± sd, 3 seeds) | 95% CI (seed 0) | ROC-AUC | ECE % (raw → temp. scaled) | Train time (min, 2-core CPU) |
|---|---|---|---|---|---|---|---|
| v1 Keras CNN (64px, scratch) | 0.81M | 64 | 74.6 ± 1.0 | 72.8–78.0 | 0.821 | 4.8 → 3.0 | 1 |
| Small CNN + BN (128px, scratch) | 1.16M | 128 | 79.5 ± 0.7 | 76.5–81.5 | 0.880 | 3.8 → 4.6 | 25 |
| ResNet-18 linear probe | 11.18M | 160 | 98.3 ± 0.0 | 97.5–99.1 | 0.999 | 1.8 → 0.9 | 6 |
| ResNet-18 LP-FT | 11.18M | 160 | 97.3 ± 0.2 | 96.3–98.3 | 0.998 | 3.8 → 1.7 | 13 |
| ResNet-18 LP-FT, BN frozen | 11.18M | 160 | 98.2 ± 0.3 | 97.6–99.1 | 0.999 | 0.9 → 0.9 | 13 |
| ResNet-18 fine-tune | 11.18M | 160 | 97.6 ± 0.3 | 96.3–98.2 | 0.998 | 2.3 → 0.9 | 5 |
| MobileNetV3-L fine-tune | 4.20M | 160 | 96.4 ± 0.1 | 95.3–97.6 | 0.994 | 2.9 → 1.3 | 3 |
| EfficientNet-B0 fine-tune | 4.01M | 160 | 95.5 ± 0.4 | 93.8–96.5 | 0.993 | 3.3 → 1.8 | 6 |

Test accuracy per seed is in `results/summary.json`. The linear probe gets exactly 98.3% on all three
seeds; that's a coincidence (its predictions differ on 6–8 images between seeds), not a bug.

v1 reached ~78–80% in the notebook, but it trained on 8,000 images and picked its epoch on the test set.
The same architecture trained on 1,700 images, with the epoch chosen on a separate val split, gets 74.6%.

Pairwise McNemar tests (seed 0; b = only the first model right, c = only the second right):

- resnet18_lp vs resnet18_ft: b=20, c=10, p=0.1
- resnet18_lpft vs resnet18_ft: b=8, c=8, p=0.803
- resnet18_lp vs resnet18_lpft: b=21, c=11, p=0.112
- resnet18_lpft vs resnet18_lpft_bnfrozen: b=6, c=17, p=0.0371
- resnet18_lp vs resnet18_lpft_bnfrozen: b=10, c=11, p=1
- resnet18_ft vs efficientnet_b0_ft: b=38, c=17, p=0.007
- keras_baseline vs small_cnn: b=109, c=145, p=0.0281
- small_cnn vs resnet18_lp: b=9, c=202, p=6.92e-40

![training curves](docs/figures/training_curves.png)

Single-seed McNemar tests only separate the big gaps. The LP vs fine-tune difference isn't significant on
one seed (p = 0.10), so the "fine-tuning is worse" claim rests on it holding across all 3 seeds plus the
robustness gap. LP-FT vs LP-FT with frozen BN is significant (p = 0.037). LP and BN-frozen LP-FT are
indistinguishable (p = 1.0).

### Fine-tuning vs linear probe, and the BatchNorm thing

The result I didn't expect: with 1,700 images, training only the last layer beat training everything.
The usual explanation is "feature distortion" (Kumar et al., 2022): with a randomly initialised head,
early gradients push the backbone features around. Their fix, LP-FT, is to train the head first and
fine-tune after. I tried that and it changed nothing.

Looking at the LP-FT run epoch by epoch, the damage happened right away: the linear probe checkpoint was at
98.3% val, and after one epoch of fine-tuning at a small learning rate it was at 94%. A head that is already
trained shouldn't send large gradients, but BN changes behaviour the moment the model goes into `train()`
mode: it normalises with statistics from the current batch of 32 heavily augmented images instead of the
ImageNet running averages, and it starts overwriting those averages. Freezing the BN statistics during LP-FT
(`bn_eval: true`) kept it at 97–99% val from the first epoch on, and the final model matches the linear probe on
clean and corrupted test images while being better calibrated. It didn't beat the linear probe, which
suggests that on this little data, the backbone mostly just needs to be left alone.

This is one dataset, one architecture and a small budget, so I wouldn't generalise much. Larger batches or
GroupNorm-style backbones may not show it. Still, it's a cheap thing to check before fine-tuning a BN network
on a small dataset.

### Robustness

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

![robustness](docs/figures/robustness.png)

Darkening barely touches the pretrained models but costs the scratch CNNs 16–17 points on average (down to ~50%
at the darkest level). Every model whose BN statistics were updated on this data (fine-tune, LP-FT, MobileNet,
EfficientNet) loses a lot more than the frozen-BN models under noise, blur and downsampling. MobileNetV3 and
EfficientNet-B0 are the worst: the 64×64 v1 CNN beats them under heavy noise. I didn't expect that.
Clean accuracy here can differ from the main table by ±0.1% because images are cached at a fixed size for
this eval.

### Calibration

![reliability diagrams](docs/figures/reliability.png)

Bins with fewer than 10 test images are dropped. With 95–98% accuracy, most images land in the top bin, so
ECE mostly measures that one bin and the low-confidence points are noisy. Still, the direction is clear and
differs by model, so one fixed temperature wouldn't suit them all: EfficientNet/MobileNet need T > 1 (too
sure of themselves), the ResNet fine-tune needs T < 1. The BN-frozen LP-FT model needs almost none.
`predict.py` and the API use the temperature fitted for the run they load.

### How much data do you need?

| Train images | Small CNN + BN (128px, scratch) | ResNet-18 linear probe | ResNet-18 fine-tune |
|---|---|---|---|
| 170 | 68.6 | 97.0 | 93.2 |
| 424 | 75.5 | 97.2 | 96.1 |
| 850 | 77.6 | 97.9 | 96.4 |
| 1700 | 79.0 | 98.3 | 97.3 |

![data efficiency](docs/figures/data_efficiency.png)

Smaller subsets got up to 2× the epochs so the scratch model still sees a reasonable number of updates.
Both pretrained models trained on 170 images beat the scratch CNN trained on all 1,700. The gap between
linear probe and fine-tuning grows as data shrinks (3.8 points at 170 images vs 1.0 at 1,700), which fits
the picture above: the less data, the more fine-tuning has to lose.

### What the models look at

Grad-CAM on the same test images for a from-scratch model and the pretrained ones (randomly picked,
top 3 rows cats, bottom 3 dogs):

![grad-cam](docs/figures/gradcam_grid.png)

The scratch CNN's maps are patchy and often sit on grass or the cage. The ResNets mostly land on the head.
EfficientNet's maps are blurrier (its last feature map is only 5×5 at this input size) and sometimes miss
the animal completely while still being right. The most confident mistakes of the EfficientNet model (seed 0):

![worst errors](docs/figures/worst_errors.png)

All eight are cats called dogs with ~100% confidence (raw softmax, before temperature scaling). Most are black
or dark cats, one photo has two kittens, one is mostly two people holding a small cat. In most of them
the CAM is on the floor, hands or people rather than the cat. A few of these photos would be hard for
anyone, but "dark fur means dog" looks like a real shortcut worth checking on more data.

## Limitations

- One small dataset and a CPU budget: few epochs, no hyperparameter search, 160 px inputs. Numbers for the
  fine-tuned models would likely go up with tuning; I kept the same recipe for all of them on purpose.
- The val split is only 300 images, so epoch selection is noisy (1 image = 0.33%).
- The corruptions are my own simplified versions, not the official ImageNet-C code.
- 3 seeds is enough to see the large gaps, not to rank models that are within ~0.5% of each other.

## Reproducing

```bash
pip install -r requirements.txt
bash scripts/get_data.sh                # ~65 MB
bash scripts/run_experiments.sh         # ~4.4 h of training on a 2-core CPU, much faster on a GPU
python scripts/report.py                # tables -> results/, figures -> docs/figures/
```

Single runs:

```bash
python -m dogcat.train --config configs/resnet18_lp.yaml --seed 0
python -m dogcat.evaluate --run runs/main/resnet18_lp/seed0
python -m dogcat.robustness --run runs/main/resnet18_lp/seed0
python -m dogcat.predict --run runs/main/resnet18_lp/seed0 my_cat.jpg --cam cams/
```

If the Hugging Face hub isn't reachable, download the three `.pth` files listed in `WEIGHT_FILES` in
`dogcat/models.py` from the timm GitHub releases and point `DOGCAT_WEIGHTS` at that folder.

Checkpoints (`best.pt`) aren't committed (45 MB each); the logits, metrics and histories are, so
`scripts/report.py` and `dogcat.evaluate` work without retraining. Grad-CAM figures and the robustness
eval need the checkpoints.

There's also a small HTTP API:

```bash
DOGCAT_RUN=runs/main/resnet18_lpft_bnfrozen/seed0 uvicorn dogcat.api:app --port 8000
curl -F file=@my_cat.jpg localhost:8000/predict
# {"label":"cat","confidence":0.99,"p_cat":0.99,"p_dog":0.01}
```

Tests (`pytest`) use a tiny generated dataset and don't need the real data or any downloads.

## Layout

```
dogcat/          data.py  models.py  train.py  evaluate.py  robustness.py  gradcam.py  metrics.py  predict.py  api.py
configs/         one yaml per model, all inherit base.yaml
scripts/         get_data.sh  run_experiments.sh  report.py
runs/            per-run config, history, metrics, test logits (checkpoints git-ignored)
results/         results.md + summary.json written by report.py
docs/figures/    plots used in this README
legacy/          the original Keras notebook (v1)
tests/
```

## References

- Kumar et al., *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution*, ICLR 2022
- Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017
- Hendrycks & Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR 2019
- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017
- Elson et al., *Asirra: A CAPTCHA that Exploits Interest-Aligned Manual Image Categorization*, CCS 2007 (the original cats/dogs images)
- Wightman, *PyTorch Image Models (timm)*

## License

MIT
