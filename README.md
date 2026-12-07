# Task-State-Free Class-Incremental Learning via Structured Core Evolution

[![Venue](https://img.shields.io/badge/AAAI-2027-blue.svg)](#citation)
[![Paper](https://img.shields.io/badge/Paper-Coming%20Soon-lightgrey.svg)](#citation)

Official PyTorch implementation of the AAAI 2027 paper *"Task-State-Free Class-Incremental Learning via Structured Core Evolution"*.

Most continual learning methods with pretrained models mitigate forgetting by retaining auxiliary task-induced state across sessions—such as prompt pools, subspace memories, or parameter-importance statistics. We instead study **task-state-free class-incremental learning**, where the evolving model checkpoint itself is the *only* sequence-dependent state carried forward.

To sustain continual adaptation under this constraint, we introduce **SPACE** (**S**tructured **P**arameterization for **A**daptive **C**ore **E**volution), which performs structured session updates in fixed pretrained SVD coordinates:

- **Multiplicative diagonal evolution** delivers stable, magnitude-aware adaptation along the core coordinates.
- **Sparse gradient-guided tangent pairs** introduce selective cross-coordinate plasticity without dense drift.
- **Zero auxiliary state** — every session update folds cleanly into the backbone weights, and all session-local variables are discarded.

Across standard CIL benchmarks, SPACE remains competitive with strong state-dependent methods while training substantially fewer parameters.


---

## Method Overview

<p align="center">
  <img src="assets/method.png" width="95%" alt="Overview of SPACE">
</p>

> Overview of **SPACE**. The pretrained SVD initializes a task-independent coordinate frame. At each session, SPACE constructs a compact coefficient update through multiplicative diagonal modulation and sparse gradient-guided tangent pairs, maps the update back to weight space, and merges it into the evolving checkpoint. All session-local variables are then discarded.

## Installation

Set up a clean Python environment (Python 3.9+ recommended) and install the dependencies:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

> If your system requires a specific CUDA build of PyTorch, install the matching `torch` and `torchvision` wheels first (see [PyTorch](https://pytorch.org/get-started/locally/)), then run `pip install -r requirements.txt`.

## Preparation

### Datasets

| Dataset | Source | Notes |
| --- | --- | --- |
| CIFAR-100 | [Official](https://cave.cs.toronto.edu/kriz/cifar.html) | Auto-downloaded on first run. |
| DomainNet | [Official](https://ai.bu.edu/M3SDA/) | 5 domains (`clipart`, `infograph`, `painting`, `real`, `sketch`); uses the bundled [EWC-LoRA splits](https://github.com/yaoyz96/low-rank-cl/tree/d007ef5c13a6d8a7d7db3eedf93f5e796e2ce429/dataloaders/splits) in `dataloaders/splits/`. |
| ImageNet-R | [Archive](https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar) | Extract class folders under `data/imagenet-r/` (auto 80/20 split with seed 42, or use existing `train/` & `test/` dirs). |
| ImageNet-A | [Archive](https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar) | Extract class folders under `data/imagenet-a/` (auto 80/20 split with seed 42, or use existing `train/` & `test/` dirs). |

Expected directory layout:

```text
data/
├── cifar100/
├── domainnet/
│   ├── clipart/
│   ├── infograph/
│   ├── painting/
│   ├── real/
│   └── sketch/
├── imagenet-r/
└── imagenet-a/
```

To point to datasets outside `data/`, set `SPACE_DATA_ROOT`:

```bash
export SPACE_DATA_ROOT=/path/to/data
```

Individual datasets can also be overridden via `CIFAR100_ROOT`, `DOMAINNET_ROOT`, `IMAGENET_R_ROOT`, and `IMAGENET_A_ROOT` (an explicit `data_path` in a config takes precedence).

### Pretrained Backbone

All experiments start from ImageNet-21K pretrained ViT-B/16 (AugReg), which is downloaded automatically via `timm`. For offline environments, download the [weights (`.npz`)](https://storage.googleapis.com/vit_models/augreg/B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0.npz) and pass `--override pretrained_path=/path/to/weights.npz`.

## Usage

### Quick Start

Run 10-task CIFAR-100 on GPU 0 (evaluates on all seen classes after each session):

```bash
python main.py --config configs/space/cifar100_10task.json --device 0 --seed 0
```

Logs (`train.log`) and summary metrics (`metrics.json`) are saved under `outputs/space/`. Append `--debug` for a 1-batch-per-epoch smoke test.

### Configurations

Pass any config under `configs/space/` to `--config`. Omit `--seed` to run all default seeds, or repeat `--seed` to select a subset.

| Dataset | Split | Config | Default Seeds |
| --- | :---: | --- | :---: |
| CIFAR-100 | 10 × 10 | `cifar100_10task.json` | 0–4 |
| DomainNet | 5 × 69 | `domainnet_5task.json` | 0–4 |
| ImageNet-R | 10 × 20 | `imagenet_r_10task.json` | 0–4 |
| ImageNet-A | 10 × 20 | `imagenet_a_10task.json` | 0–4 |
| CIFAR-100 | 20 × 5 | `cifar100_20task.json` | 0–2 |
| ImageNet-R | 20 × 10 | `imagenet_r_20task.json` | 0–2 |

### Ablations

The 10-task CIFAR-100, ImageNet-R, and ImageNet-A configs support the following ablation flags (set `--override output_dir=...` to keep outputs separate):

| Variant | Override |
| --- | --- |
| Diagonal only | `--override space_use_pairs=false` |
| Tangent pairs only | `--override space_use_diagonal=false` |
| Random pair selection | `--override space_pair_selection=random` |
| Pair-budget sensitivity | `--override space_pair_budget=16` |

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{space2027,
  title     = {Task-State-Free Class-Incremental Learning via Structured Core Evolution},
  author    = {Wu, Jialin and Sun, Jian and Yang, Jian and Wen, Jiajun and Yu, Zhiyong}
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments

This codebase builds upon the continual-learning framework and benchmark splits from [EWC-LoRA](https://github.com/yaoyz96/low-rank-cl). We thank the authors for their open-source contribution.