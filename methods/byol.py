"""
Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning
https://arxiv.org/abs/2006.07733
"""

import os
import argparse
import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torchvision.transforms as T
import torchvision.datasets as datasets
import torchvision.models as models

import numpy as np
from tqdm import tqdm


# ---------------------------------------------------------------------------
# MLP utilities
# ---------------------------------------------------------------------------

def mlp(in_dim: int, hidden_dim: int, out_dim: int, num_layers: int = 2,
        bn: bool = True) -> nn.Sequential:
    """Build an MLP with optional BatchNorm."""
    layers = []
    for i in range(num_layers):
        if i == 0:
            layers.append(nn.Linear(in_dim, hidden_dim))
        elif i == num_layers - 1:
            layers.append(nn.Linear(hidden_dim, out_dim))
        else:
            layers.append(nn.Linear(hidden_dim, hidden_dim))
        if i < num_layers - 1 or (i == num_layers - 1 and bn):
            layers.append(nn.BatchNorm1d(hidden_dim if i < num_layers - 1 else out_dim))
            layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# Projector and Predictor
# ---------------------------------------------------------------------------

class Projector(nn.Module):
    """BYOL projection head (encoder -> projector)."""

    def __init__(self, in_dim: int, hidden_dim: int = 4096, out_dim: int = 256):
        super().__init__()
        self.net = mlp(in_dim, hidden_dim, out_dim, num_layers=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Predictor(nn.Module):
    """BYOL predictor (online side only)."""

    def __init__(self, in_dim: int, hidden_dim: int = 4096, out_dim: int = 256):
        super().__init__()
        self.net = mlp(in_dim, hidden_dim, out_dim, num_layers=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# BYOL Model
# ---------------------------------------------------------------------------

class BYOL(nn.Module):
    """Bootstrap Your Own Latent model.

    Consists of an online network and a target network. The target network
    is updated via exponential moving average (EMA) of the online network.
    """

    def __init__(self, backbone: str = 'resnet50', projection_dim: int = 256,
                 hidden_dim: int = 4096, momentum: float = 0.996,
                 pretrained: bool = False):
        super().__init__()

        # Online network
        if backbone.startswith('resnet'):
            resnet_cls = getattr(models, backbone)
            self.online_encoder = resnet_cls(pretrained=pretrained)
            feat_dim = self.online_encoder.fc.in_features
            self.online_encoder.fc = nn.Identity()
        else:
            raise ValueError(f'Unknown backbone: {backbone}')

        self.online_projector = Projector(feat_dim, hidden_dim, projection_dim)
        self.online_predictor = Predictor(projection_dim, hidden_dim, projection_dim)

        # Target network (same architecture, no predictor)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        self.target_projector = copy.deepcopy(self.online_projector)

        # Initialize target with online weights
        self._init_target()

        # EMA momentum
        self.momentum = momentum

    def _init_target(self):
        """Initialize target network weights to match online."""
        for target_param, online_param in zip(
            self.target_encoder.parameters(), self.online_encoder.parameters()
        ):
            target_param.data.copy_(online_param.data)
            target_param.requires_grad = False
        for target_param, online_param in zip(
            self.target_projector.parameters(), self.online_projector.parameters()
        ):
            target_param.data.copy_(online_param.data)
            target_param.requires_grad = False

    @torch.no_grad()
    def _momentum_update(self):
        """Update target network via EMA."""
        for target_param, online_param in zip(
            self.target_encoder.parameters(), self.online_encoder.parameters()
        ):
            target_param.data = target_param.data * self.momentum + online_param.data * (1. - self.momentum)
        for target_param, online_param in zip(
            self.target_projector.parameters(), self.online_projector.parameters()
        ):
            target_param.data = target_param.data * self.momentum + online_param.data * (1. - self.momentum)

    @torch.no_grad()
    def _batch_shuffle_ddp(self, x: torch.Tensor) -> tuple:
        """Batch shuffle for distributed training (prevents information leakage)."""
        if not dist.is_available() or not dist.is_initialized():
            return x, None

        batch_size = x.size(0)
        shuffle_ids = torch.randperm(batch_size, device=x.device)
        reverse_ids = torch.argsort(shuffle_ids)

        # Gather all shuffle indices
        shuffle_ids_gathered = [torch.zeros_like(shuffle_ids) for _ in range(dist.get_world_size())]
        dist.all_gather(shuffle_ids_gathered, shuffle_ids)
        reverse_ids_gathered = [torch.zeros_like(reverse_ids) for _ in range(dist.get_world_size())]
        dist.all_gather(reverse_ids_gathered, reverse_ids)

        x_gathered = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(x_gathered, x)

        # Shuffle
        x_shuffled = torch.cat(x_gathered)[shuffle_ids]
        return x_shuffled, reverse_ids

    @torch.no_grad()
    def _batch_unshuffle_ddp(self, x: torch.Tensor, reverse_ids: torch.Tensor) -> torch.Tensor:
        """Reverse the batch shuffle."""
        if reverse_ids is None:
            return x
        return x[reverse_ids]

    def forward(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        """Forward pass computing BYOL loss.

        Args:
            x_i: First augmentation of images
            x_j: Second augmentation of images

        Returns:
            BYOL loss (negative cosine similarity between predicted target projections).
        """
        # Online: view 1 -> encoder -> projector -> predictor
        online_h = self.online_encoder(x_i)
        online_z = self.online_projector(online_h)
        online_p = self.online_predictor(online_z)

        # Target: view 2 -> target encoder -> target projector (no grad + shuffle)
        with torch.no_grad():
            self._momentum_update()
            # Batch shuffle for DDP
            x_j_shuffled, reverse_ids = self._batch_shuffle_ddp(x_j)
            target_h = self.target_encoder(x_j_shuffled)
            target_z = self.target_projector(target_h)
            target_z = self._batch_unshuffle_ddp(target_z, reverse_ids)

        # Negative cosine similarity loss
        online_p = F.normalize(online_p, dim=1)
        target_z = F.normalize(target_z, dim=1)
        loss = 2 - 2 * (online_p * target_z).sum(dim=1)
        loss = loss.mean()

        # Symmetric loss (swap views)
        with torch.no_grad():
            self._momentum_update()
            x_i_shuffled, reverse_ids2 = self._batch_shuffle_ddp(x_i)
            target_h2 = self.target_encoder(x_i_shuffled)
            target_z2 = self.target_projector(target_h2)
            target_z2 = self._batch_unshuffle_ddp(target_z2, reverse_ids2)

        online_h2 = self.online_encoder(x_j)
        online_z2 = self.online_projector(online_h2)
        online_p2 = self.online_predictor(online_z2)

        online_p2 = F.normalize(online_p2, dim=1)
        target_z2 = F.normalize(target_z2, dim=1)
        loss2 = 2 - 2 * (online_p2 * target_z2).sum(dim=1)
        loss2 = loss2.mean()

        return (loss + loss2) / 2

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Get representations from online encoder."""
        return self.online_encoder(x)


# ---------------------------------------------------------------------------
# Training utils
# ---------------------------------------------------------------------------

class LARSWrapper:
    """LARS optimizer wrapper for large batch training."""

    def __init__(self, optimizer, eta=0.02, trust_coefficient=0.001):
        self.optimizer = optimizer
        self.eta = eta
        self.trust_coefficient = trust_coefficient

    def step(self):
        for group in self.optimizer.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                # Compute weight norm and grad norm
                weight_norm = torch.norm(p.data)
                grad_norm = torch.norm(p.grad.data)
                if weight_norm > 0 and grad_norm > 0:
                    lars_lr = self.eta * weight_norm / (grad_norm + self.trust_coefficient * weight_norm)
                    p.grad.data = p.grad.data * lars_lr
        self.optimizer.step()

    def zero_grad(self):
        self.optimizer.zero_grad()


class AverageMeter:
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
# Training
# ---------------------------------------------------------------------------

def train_one_epoch(model, train_loader, optimizer, scaler, epoch, args):
    model.train()
    losses = AverageMeter()
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}', disable=not args.rank == 0)

    for (x_i, x_j), _ in pbar:
        x_i = x_i.cuda(non_blocking=True)
        x_j = x_j.cuda(non_blocking=True)

        with autocast(enabled=args.use_fp16):
            loss = model(x_i, x_j)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

        losses.update(loss.item(), x_i.size(0))
        pbar.set_postfix({'loss': losses.avg})

    return losses.avg


def train(args):
    if args.distributed:
        args.rank = int(os.environ.get('RANK', 0))
        args.world_size = int(os.environ.get('WORLD_SIZE', 1))
        args.gpu = int(os.environ.get('LOCAL_RANK', 0))
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.set_device(args.gpu)
    else:
        args.rank = 0
        args.world_size = 1
        args.gpu = 0

    # Model
    model = BYOL(
        backbone=args.backbone,
        projection_dim=args.projection_dim,
        hidden_dim=args.hidden_dim,
        momentum=args.momentum,
    )
    if args.distributed:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = model.cuda(args.gpu)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
    else:
        model = model.cuda()

    # Optimizer
    base_optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr * args.batch_size / 256,
        momentum=args.momentum_sgd,
        weight_decay=args.weight_decay,
    )
    optimizer = LARSWrapper(base_optimizer)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        base_optimizer, T_max=args.epochs, eta_min=0
    )
    scaler = GradScaler(enabled=args.use_fp16)

    # Data
    from augmentations.simclr_aug import SimCLRAugmentation
    aug = SimCLRAugmentation(size=args.image_size)

    if args.dataset == 'cifar10':
        import torchvision.datasets as datasets
        train_ds = datasets.CIFAR10(args.data_dir, train=True, download=True)
    elif args.dataset == 'stl10':
        train_ds = datasets.STL10(args.data_dir, split='unlabeled', download=True)
    elif args.dataset == 'imagenet':
        train_ds = datasets.ImageFolder(os.path.join(args.data_dir, 'train'))
    else:
        raise ValueError(f'Unknown dataset: {args.dataset}')

    from data.dataset import PairedDataset
    train_dataset = PairedDataset(train_ds, transform=aug)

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

    for epoch in range(1, args.epochs + 1):
        if args.distributed:
            sampler.set_epoch(epoch)

        loss = train_one_epoch(model, train_loader, optimizer, scaler, epoch, args)
        scheduler.step()

        if args.rank == 0:
            print(f'Epoch {epoch:03d} | Loss: {loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}')

            if epoch % args.save_every == 0 or epoch == args.epochs:
                state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
                ckpt = {
                    'epoch': epoch,
                    'model': state,
                    'optimizer': base_optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'loss': loss,
                    'args': args,
                }
                os.makedirs(args.output_dir, exist_ok=True)
                torch.save(ckpt, os.path.join(args.output_dir, f'checkpoint_{epoch:04d}.pt'))
                torch.save(ckpt, os.path.join(args.output_dir, 'checkpoint_last.pt'))

    if args.distributed:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def get_args():
    parser = argparse.ArgumentParser('BYOL Self-Supervised Learning')

    parser.add_argument('--backbone', type=str, default='resnet50',
                        choices=['resnet18', 'resnet34', 'resnet50', 'resnet101'])
    parser.add_argument('--projection-dim', type=int, default=256)
    parser.add_argument('--hidden-dim', type=int, default=4096)
    parser.add_argument('--momentum', type=float, default=0.996)

    parser.add_argument('--dataset', type=str, default='stl10',
                        choices=['cifar10', 'stl10', 'imagenet'])
    parser.add_argument('--data-dir', type=str, default='./data')
    parser.add_argument('--image-size', type=int, default=224)

    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.2)
    parser.add_argument('--momentum-sgd', type=float, default=0.9)
    parser.add_argument('--weight-decay', type=float, default=1.5e-6)
    parser.add_argument('--use-fp16', action='store_true', default=True)

    parser.add_argument('--distributed', action='store_true')
    parser.add_argument('--output-dir', type=str, default='./checkpoints/byol')
    parser.add_argument('--save-every', type=int, default=50)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)

    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = True
    train(args)
