# Self-Supervised Learning

SimCLR, BYOL, and MoCo implementations for self-supervised visual representation learning in PyTorch.

## Methods
| Method | Key Idea | Negatives |
|---|---|---|
| SimCLR | Contrastive learning with NT-Xent loss | Yes (batch) |
| BYOL | Bootstrap Your Own Latent, no negatives | No |
| MoCo | Momentum Contrast with queue | Yes (queue) |

## Quick Start
```bash
pip install -r requirements.txt

# Train SimCLR on CIFAR-10
python -m methods.simclr --dataset cifar10 --epochs 500 --batch-size 256

# Train BYOL
python -m methods.byol --dataset stl10 --epochs 300

# Train MoCo v3
python -m methods.moco --dataset imagenet100 --epochs 200

# Evaluate representations
python -m evaluate.linear_probe --checkpoint checkpoint.pt --dataset cifar10
python -m evaluate.knn_eval --checkpoint checkpoint.pt --dataset cifar10
```

## Features
- Multi-GPU support with DistributedDataParallel
- Mixed precision training
- TensorBoard + WandB logging
- Linear and k-NN evaluation protocols
- Pre-configured augmentations

## GPU Support
NVIDIA CUDA ✅, AMD ROCm ✅ via HIP, CPU ✅

## Project Structure
```
self-supervised-learning/
├── methods/           # SSL algorithms
├── augmentations/     # Data augmentation pipelines
├── data/              # Dataset wrappers
├── evaluate/          # Linear/kNN evaluation
└── requirements.txt
```

## License
MIT
