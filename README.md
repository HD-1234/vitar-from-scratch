# ViTAR (Vision Transformer with Any Resolution)

## General

This repository is a from-scratch implementation for Pre-Training on ImageNet of **ViTAR**
(*Vision Transformer with Any Resolution*) ([Fan et al., 2024](https://arxiv.org/abs/2403.18361)): a Vision 
Transformer that accepts images of any resolution by merging tokens adaptively instead of using a fixed token grid. 
On top of the sizes reported in the paper, this repository adds a tiny variant - bringing the any-resolution idea to 
resource-constrained environments. Alongside ViTAR, the framework also supports standard **ViTs**, **ResNet** and 
**ResNeXt**, all sharing the same training, augmentation and checkpointing pipeline.

## Features

- **Model support**: ViTAR, ViT, ResNet and ResNeXt of various sizes.
- **Any-resolution training**: ViTAR models can be trained on several resolutions at once
  (`--image-sizes-training 224 448 672`) and evaluated at supported resolutions (`--image-sizes-val 224 448`).
- **Regularization**: RandAugment, CutMix, MixUp, drop path, label smoothing and weight-decay.
- **Mixed precision**: Mixed precision support.
- **torch.compile**: Optional speedup via `--compile-model`.
- **Restarts**: Checkpoints store model, optimizer, LR schedule and scaler, so training resumes where it stopped.
- **Hyperparameter saving**: Every run writes its arguments to `hyperparameters.yaml`.
- **TensorBoard logging**: train/validation loss, accuracy and learning rate are logged.

## Requirements

- Python 3.11+
- see `requirements.txt`

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Prepare the dataset

The dataset is an ImageNet folder tree with one subdirectory per class:

```
data/
├── train/
│   ├── class_a/  img1.jpg ...
│   └── class_b/  img1.jpg ...
└── val/
    ├── class_a/  ...
    └── class_b/  ...
```

Training and evaluation also need a `classes.json` that maps every class directory name to a class index:

```json
{
  "class_a": 0,
  "class_b": 1
}
```

The same mapping must be used for training and evaluation, so the class order stays consistent across runs.

### 2. Train the model

The reference training commands - the configuration behind the results below:

Step 1 - 600 epochs for `ViTAR_T_16`:

```bash
python train.py \
    --train-set path/to/train \
    --val-set path/to/val \
    --classes-json path/to/classes.json \
    --model-name ViTAR_T_16 \
    --epochs 600 \
    --batch-size 224 \
    --image-sizes-training 224 448 672 896 1120 \
    --image-sizes-val 224 \
    --learning-rate 3e-4 \
    --target-lr 1e-6 \
    --warmup-epochs 10 \
    --lr-schedule cosine \
    --weight-decay 0.05 \
    --label-smoothing 0.1 \
    --augment \
    --rand-augment-probabilities 0.5 0.25 \
    --rand-augment-values 27 27 \
    --cutmix-alpha 0.5 \
    --mixup-alpha 0.2 \
    --drop-path 0.05
```

Step 2 - On top of the training, a fine-tuning from the weights at a much smaller learning rate with
`--pretrained-weights` and the default image sizes:

```bash
python train.py \
    --train-set path/to/train \
    --val-set path/to/val \
    --classes-json path/to/classes.json \
    --model-name ViTAR_T_16 \
    --epochs 80 \
    --batch-size 224 \
    --learning-rate 1e-6 \
    --target-lr 1e-7 \
    --warmup-epochs 10 \
    --lr-schedule cosine \
    --weight-decay 0.05 \
    --label-smoothing 0.1 \
    --augment \
    --rand-augment-probabilities 0.5 0.25 \
    --rand-augment-values 27 27 \
    --cutmix-alpha 0.5 \
    --mixup-alpha 0.2 \
    --drop-path 0.05 \
    --pretrained-weights runs/<run_name>/weights/best.pt
```

Resume an interrupted run from its checkpoint folder:

```bash
python train.py ... --checkpoint-folder runs/<run_name>
```

### Reproducibility

Pre-trained weights are not distributed due to legal constraints. Instead, this repository focuses on transparent 
reproducibility: Every run writes its exact arguments to `hyperparameters.yaml` and the recipe above is the one 
that produced the results below.

## Key training arguments

- `--epochs`: Number of epochs to train.
- `--train-set`, `--val-set`: Dataset directories.
- `--classes-json`: The classes file mapping class directory names to indices.
- `--batch-size`: The batch size.
- `--num-workers`: The number of DataLoader worker processes.
- `--image-size`: The single training and validation resolution for non-ViTAR models.
- `--image-sizes-training` / `--image-sizes-val`: ViTAR multi-resolution training: A resolution is sampled per batch.
- `--learning-rate`, `--target-lr`, `--warmup-epochs`, `--lr-steps`, `--lr-schedule`:
  Optimizer schedule; choose from `cosine`, `linear`, `steps`, `exponential` or `fixed`.
- `--weight-decay`, `--max-norm`: Regularization; `--max-norm` clips gradients when > 0.
- `--augment`: Enables the data augmentation strategies.
- `--random-erasing-probability`: The probability of random erasing during augmented training.
- `--rand-augment-probabilities`, `--rand-augment-values`: Per-branch RandAugment probabilities and magnitudes.
- `--cutmix-alpha`, `--mixup-alpha`: Mixing strengths.
- `--drop-path`: Maximum stochastic depth probability.
- `--label-smoothing`: Label smoothing for the cross-entropy loss.
- `--use-amp`: Mixed precision training.
- `--compile-model`: Compiles the model with `torch.compile` to speed up training. For ViTAR only the encoder 
  is compiled.
- `--pretrained-weights`: Start from already existing weights.
- `--checkpoint-folder`, `--checkpoint-frequency`: Resume from and save checkpoints.
- `--early-stopping`: Epochs without improvement before stopping: -1 disables.
- `--seed`: The random seed for reproducibility.
- `--model-name`: `ResNet50`, `ResNet101`, `ResNet152`, `ResNeXt50`, `ResNeXt101`,
  `ViT_T_16`, `ViT_S_16`, `ViT_B_16`, `ViT_B_32`, `ViT_L_16`, `ViT_L_32`,
  `ViTAR_T_16`, `ViTAR_B_16`, `ViTAR_B_32`, `ViTAR_L_16`, `ViTAR_L_32`.

## Experimental results

ViTAR_T_16 trained for 680 epochs with the two-stage recipe above and evaluated `best.pt` on ImageNet (50k val images):

![Top-1 and top-5 accuracy](assets/resolution-accuracy.svg)

| Resolution (224–656 px) | Top-1 (%) | Top-5 (%) | Resolution (672–4032 px) | Top-1 (%) | Top-5 (%) |
|------------:|------------:|------------:|------------:|------------:|------------:|
| **224 px** | **72.2120** | **90.6740** | **672 px** | **73.1380** | **91.2300** |
| 240 px | 69.0300 | 88.5640 | 688 px | 72.9260 | 91.1760 |
| 272 px | 69.6100 | 89.0280 | 704 px | 73.0420 | 91.3640 |
| 304 px | 69.9780 | 89.3440 | 720 px | 73.2060 | 91.2560 |
| 336 px | 70.3060 | 89.5180 | 736 px | 73.1400 | 91.4360 |
| 368 px | 70.8280 | 89.8120 | 752 px | 73.2460 | 91.4080 |
| 400 px | 71.7240 | 90.3060 | 768 px | 73.4340 | 91.5940 |
| 432 px | 72.3740 | 90.7600 | 784 px | 73.6620 | 91.5560 |
| **448 px** | **72.6420** | **90.8340** | 800 px | 73.7860 | 91.6500 |
| 464 px | 72.5300 | 90.7560 | 816 px | 73.8760 | 91.7080 |
| 480 px | 72.6520 | 90.8560 | 832 px | 73.8520 | 91.7520 |
| 496 px | 72.7240 | 90.8460 | 848 px | 73.9860 | 91.7120 |
| 512 px | 73.0240 | 91.0420 | 864 px | 74.1680 | 91.8820 |
| 528 px | 72.9640 | 90.8860 | 880 px | 74.0680 | 91.8400 |
| 544 px | 72.9320 | 91.0860 | **896 px** | **74.3560** | **92.0140** |
| 560 px | 72.8040 | 90.8840 | 1008 px | 74.1560 | 91.7540 |
| 576 px | 73.1780 | 91.1700 | **1120 px** | **73.8840** | **91.7100** |
| 592 px | 72.8360 | 90.9520 | 1792 px | 73.3440 | 91.4360 |
| 608 px | 73.0080 | 91.1560 | 2240 px | 71.2600 | 90.0360 |
| 624 px | 72.8220 | 90.9920 | 2800 px | 68.5760 | 88.4500 |
| 640 px | 73.0180 | 91.1460 | 3360 px | 67.1800 | 87.7380 |
| 656 px | 72.9220 | 91.0460 | 4032 px | 65.0520 | 85.9540 |

The accuracy curve is not flat. At exactly 224 pixels the patch projection produces a 14×14 token grid that already 
matches the model's expected final grid size, so the Adaptive Token Merger (ATM) will be skipped. At 240 pixels, 
GridPadding has to add padding tokens, and with a single ATM iteration the tiny model most likely lacks the capacity 
to fully filter this noise (hence the drop to 69.03%).

Above that, accuracy generally recovers and peaks at 896 pixels (74.356%), which may be related to:

1. **Automatic ATM scaling**: The number of merge iterations grows with the resolution. The ATM probably turned 
   into a multi-stage filter that separates real features from padding artifacts.
2. **Higher signal-to-noise ratio**: At high resolution the same content is spread over many more tokens, so the
   patch embeddings presumably extract more robust features and the relative share of padding noise becomes less 
   present.

Beyond ~1008 pixels the trend reverses and accuracy decreases again (65.052% at 4032 pixels).

## Implementation

This section describes the current implementation and the interpretation of the paper. The model combines a 
standard Vision Transformer architecture with an adaptive token merging (ATM). The main idea is to reduce larger 
token grids until a target grid size has been reached while allowing the input image resolution to vary. 
To achieve this the authors introduce Fuzzy Positional Encoding (FPE), Grid Attention and Grid Padding.

### Adaptive Token Merging (ATM)

The projection layer produces the initial token grid. The target grid size is controlled by `num_tokens`
(14×14 by default). The provided models use `grid_size=2`. When the token grid is larger than the target grid size, 
ATM repeatedly groups non-overlapping 2×2 cells and merges cells into one token. Before merging, `GridPadding` 
is applied under the conditions mentioned below.

![ATM iterative token-merging loop](assets/atm.svg)

After merging, the class token is appended.

### Grid Padding

A merge requires complete 2×2 cells. If the current width is odd, or if a grid is between the target grid size and 
twice the target grid size, `GridPadding` inserts padding tokens before the merge as shown in the graph. Padded 
positions will be filled with the nearest real token in the same grid.

With the current strategy one-real-token cells contain 3 copies of the real token, and two-real-token cells contain 
2 adjacent real tokens replicated each. Consequently, replication preserves the real-token average and 
attention distribution.

![Grid Padding](assets/grid-padding.svg)

### Grid Attention

ATM uses cross attention within each 2×2 cell. The query is the cell average, and the keys and values are the tokens 
from that same cell. The attention output is added to the query. Layer normalization is applied before grid attention. 
At the end a normalized feed-forward branch is added with a final residual connection.

### Fuzzy Positional Encoding (FPE)

The model learns a positional embedding grid of size `num_tokens` × `num_tokens` (14×14 by default). The optional 
fuzzy path maps token coordinates to the reference grid and adds a uniform jitter. The fuzziness is only applied 
during training.

![Positional Encoding](assets/fpe.svg)

## Training pipeline

ViTAR training uses a `BatchSampler` around a `RandomSampler`. The sampler yields lists of sample indices and the 
DataLoader passes each list to `ClassifierDataset` as one batch. The dataset then draws a single size from 
`--image-sizes-training`, transforms every image to that size and stacks them into a batch. All images in a batch 
share a resolution, while the resolution can change from batch to batch. Non-ViTAR models use the regular shuffled 
loader and the fixed `--image-size`. The data loader itself is configured and especially for ViTAR heavily optimized 
to reduce CPU preprocessing stalls.

The augmentation stack is DeiT-inspired and is enabled with `--augment`. Training uses random resized cropping, 
random horizontal flipping and configurable RandAugment. The scheduler converts and normalizes the batch, applies 
random erasing and then optionally applies CutMix or MixUp when enabled. If both are enabled, one is selected randomly. 
Validation uses resize and center crop followed by normalization.

## Citation

If you find this implementation helpful, please consider citing the original paper:

```bibtex
@article{fan2024vitar,
  title={ViTAR: Vision Transformer with Any Resolution},
  author={Fan, Qihang and You, Quanzeng and Han, Xiaotian and Liu, Yongfei and Tao, Yunzhe and Huang, Huaibo and He, Ran and Yang, Hongxia},
  journal={arXiv preprint arXiv:2403.18361},
  year={2024}
}
```
