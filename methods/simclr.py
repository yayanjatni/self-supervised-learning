"""
SimCLR: A Simple Framework for Contrastive Learning of Visual Representations
https://arxiv.org/abs/2002.05709
"""

import os
import sys
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torchvision.transforms as T
import torchvision.datasets as datasets
import torchvision.models as models

import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# NT-Xent loss (Normalized Temperature-Scaled Cross Entropy)
# ---------------------------------------------------------------------------

class NTXentLoss(nn.Module):
    """NT-Xent loss for SimCLR.

    Computes contrastive loss between positive pairs (two augmentations of
    the same image) and negative pairs (all other images in the batch).
    """

    def __init__(self, temperature: float = 0.5, device: str = 'cuda'):
        super().__init__()
        self.temperature = temperature
        self.device = device

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """Compute loss.

        Args:
            z_i: Projected features from view 1, shape (N, D)
            z_j: Projected features from view 2, shape (N, D)

        Returns:
            Scalar loss value.
        """
        batch_size = z_i.size(0)
        device = z_i.device

        # Concatenate: (2N, D)
        z = torch.cat([z_i, z_j], dim=0)

        # L2 normalize
        z = F.normalize(z, dim=1)

        # Compute similarity matrix: (2N, 2N)
        sim = torch.mm(z, z.T) / self.temperature

        # Mask out self-similarity (diagonal)
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=device)
        sim = sim[~mask].view(2 * batch_size, -1)

        # Positive pairs: (i, i+N) and (i+N, i) for i in [0, N)
        labels = torch.arange(batch_size, device=device)
        labels = torch.cat([labels + batch_size, labels])

        loss = F.cross_entropy(sim, labels)
        return loss


# ---------------------------------------------------------------------------
# Projection head (MLP)
# ---------------------------------------------------------------------------

class ProjectionHead(nn.Module):
    """MLP projection head that maps representations to the contrastive space."""

    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
            nn.BatchNorm1d(out_dim, affine=False),  # Standard SimCLR: no affine
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# SimCLR model
# ---------------------------------------------------------------------------

class SimCLR(nn.Module):
    """SimCLR self-supervised model combining backbone encoder + projection head."""

    def __init__(self, backbone: str = 'resnet50', projection_dim: int = 128,
                 pretrained: bool = False):
        super().__init__()
        # Load backbone
        if backbone.startswith('resnet'):
            resnet_cls = getattr(models, backbone)
            self.encoder = resnet_cls(pretrained=pretrained)
            feat_dim = self.encoder.fc.in_features
            self.encoder.fc = nn.Identity()  # remove classifier
        elif backbone.startswith('vit'):
            # Placeholder for ViT support
            raise NotImplementedError('ViT backbone not yet implemented')
        else:
            raise ValueError(f'Unknown backbone: {backbone}')

        self.projection_head = ProjectionHead(feat_dim, out_dim=projection_dim)
        self.criterion = NTXentLoss()

    def forward(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        """Forward pass computing the contrastive loss.

        Args:
            x_i: First augmentation of images
            x_j: Second augmentation of images

        Returns:
            Contrastive loss.
        """
        # Encode
        h_i = self.encoder(x_i)
        h_j = self.encoder(x_j)

        # Project
        z_i = self.projection_head(h_i)
        z_j = self.projection_head(h_j)

        # Compute loss
        loss = self.criterion(z_i, z_j)
        return loss

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Get representations (no projection)."""
        return self.encoder(x)


# ---------------------------------------------------------------------------
# Data augmentation
# ---------------------------------------------------------------------------

class SimCLRAugmentations:
    """SimCLR-style data augmentation pipeline.

    Produces two correlated views of the same image.
    """

    def __init__(self, size: int = 224, s: float = 1.0):
        color_jitter = T.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)

        self.train_transform = T.Compose([
            T.RandomResizedCrop(size, scale=(0.08, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomApply([color_jitter], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.GaussianBlur(kernel_size=int(0.1 * size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.test_transform = T.Compose([
            T.Resize(int(size / 0.875)),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __call__(self, x):
        return self.train_transform(x), self.train_transform(x)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def gather_all_gradients(model: nn.Module):
    """All-reduce gradients across workers."""
    for param in model.parameters():
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad /= dist.get_world_size()


class AverageMeter:
    """Computes and stores the average and current value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train_one_epoch(model, train_loader, optimizer, scaler, epoch, args):
    """Train SimCLR for one epoch."""
    model.train()
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()

    end = time.time()
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}', disable=not args.rank == 0)
    for (x_i, x_j), _ in pbar:
        data_time.update(time.time() - end)

        x_i = x_i.cuda(non_blocking=True)
        x_j = x_j.cuda(non_blocking=True)

        # Mixed precision forward
        with autocast(enabled=args.use_fp16):
            loss = model(x_i, x_j)

        # Gradient accumulation
        loss = loss / args.gradient_accumulation_steps

        # Backward
        scaler.scale(loss).backward()

        if (pbar.n + 1) % args.gradient_accumulation_steps == 0:
            if args.distributed:
                gather_all_gradients(model)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        losses.update(loss.item() * args.gradient_accumulation_steps, x_i.size(0))

        batch_time.update(time.time() - end)
        end = time.time()

        pbar.set_postfix({'loss': losses.avg})

    return losses.avg


def train(args):
    """Main training loop."""
    # Set up distributed training
    if args.distributed:
        if 'RANK' in os.environ:
            args.rank = int(os.environ['RANK'])
            args.world_size = int(os.environ['WORLD_SIZE'])
            args.gpu = int(os.environ['LOCAL_RANK'])
        else:
            args.rank = 0
            args.world_size = 1
            args.gpu = 0
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.set_device(args.gpu)
    else:
        args.rank = 0
        args.world_size = 1
        args.gpu = 0

    # Create model
    model = SimCLR(backbone=args.backbone, projection_dim=args.projection_dim)
    if args.distributed:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = model.cuda(args.gpu)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
    else:
        model = model.cuda()
        if args.multigpu:
            model = torch.nn.DataParallel(model)

    # Optimizer
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr * args.batch_size / 256,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    # Learning rate scheduler (cosine decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=0
    )

    scaler = GradScaler(enabled=args.use_fp16)

    # Data
    aug = SimCLRAugmentations(size=args.image_size, s=args.aug_strength)

    if args.dataset == 'cifar10':
        train_dataset = datasets.CIFAR10(
            args.data_dir, train=True, download=True,
            transform=aug.train_transform
        )
        # For CIFAR, we wrap to produce pairs
        from data.dataset import PairedDataset
        train_dataset = PairedDataset(train_dataset, transform=aug.train_transform)
    elif args.dataset == 'stl10':
        train_dataset = datasets.STL10(
            args.data_dir, split='unlabeled', download=True,
            transform=aug.train_transform
        )
        train_dataset = PairedDataset(train_dataset, transform=aug.train_transform)
    elif args.dataset == 'imagenet':
        train_dataset = datasets.ImageFolder(
            os.path.join(args.data_dir, 'train'),
            transform=aug.train_transform
        )
        train_dataset = PairedDataset(train_dataset, transform=aug.train_transform)
    else:
        raise ValueError(f'Unknown dataset: {args.dataset}')

    if args.distributed:
        sampler = DistributedSampler(train_dataset, shuffle=True)
    else:
        sampler = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    # Training loop
    for epoch in range(1, args.epochs + 1):
        if args.distributed:
            sampler.set_epoch(epoch)

        loss = train_one_epoch(model, train_loader, optimizer, scaler, epoch, args)
        scheduler.step()

        if args.rank == 0:
            print(f'Epoch {epoch:03d} | Loss: {loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}')

            # Save checkpoint
            if epoch % args.save_every == 0 or epoch == args.epochs:
                checkpoint = {
                    'epoch': epoch,
                    'model': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'loss': loss,
                    'args': args,
                }
                os.makedirs(args.output_dir, exist_ok=True)
                torch.save(checkpoint, os.path.join(args.output_dir, f'checkpoint_{epoch:04d}.pt'))
                torch.save(checkpoint, os.path.join(args.output_dir, 'checkpoint_last.pt'))

    if args.distributed:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def get_args():
    parser = argparse.ArgumentParser('SimCLR Self-Supervised Learning')

    # Model
    parser.add_argument('--backbone', type=str, default='resnet50',
                        choices=['resnet18', 'resnet34', 'resnet50', 'resnet101'])
    parser.add_argument('--projection-dim', type=int, default=128)

    # Data
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['cifar10', 'stl10', 'imagenet'])
    parser.add_argument('--data-dir', type=str, default='./data')
    parser.add_argument('--image-size', type=int, default=224)

    # Training
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.3)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--use-fp16', action='store_true', default=True)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=1)
    parser.add_argument('--aug-strength', type=float, default=1.0)

    # Distributed
    parser.add_argument('--distributed', action='store_true')
    parser.add_argument('--multigpu', action='store_true')

    # Checkpointing
    parser.add_argument('--output-dir', type=str, default='./checkpoints/simclr')
    parser.add_argument('--save-every', type=int, default=50)

    # System
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = True
    train(args)
