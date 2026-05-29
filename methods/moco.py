"""
Momentum Contrast for Unsupervised Visual Representation Learning (MoCo v3)
https://arxiv.org/abs/1911.05722 (v1), https://arxiv.org/abs/2003.04297 (v2),
https://arxiv.org/abs/2104.02057 (v3)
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
# MoCo Model
# ---------------------------------------------------------------------------

class MoCo(nn.Module):
    """MoCo v3: Momentum Contrast with a queue of negative samples.

    Features:
    - Momentum encoder (EMA update of encoder)
    - Queue of negative keys
    - InfoNCE contrastive loss
    """

    def __init__(self, backbone: str = 'resnet50', projection_dim: int = 128,
                 queue_size: int = 65536, momentum: float = 0.999,
                 temperature: float = 0.2, pretrained: bool = False):
        super().__init__()

        self.queue_size = queue_size
        self.momentum = momentum
        self.temperature = temperature

        # Online encoder
        if backbone.startswith('resnet'):
            resnet_cls = getattr(models, backbone)
            self.encoder_q = resnet_cls(pretrained=pretrained)
            feat_dim = self.encoder_q.fc.in_features
            self.encoder_q.fc = nn.Identity()

            self.encoder_k = copy.deepcopy(self.encoder_q)
        else:
            raise ValueError(f'Unknown backbone: {backbone}')

        # Projection heads
        self.projector_q = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, projection_dim),
        )
        self.projector_k = copy.deepcopy(self.projector_q)

        # Initialize key encoder parameters
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False
        for param_q, param_k in zip(self.projector_q.parameters(), self.projector_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        # Create the queue
        self.register_buffer('queue', torch.randn(projection_dim, queue_size))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        """Momentum update of the key encoder."""
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
        for param_q, param_k in zip(self.projector_q.parameters(), self.projector_k.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor):
        """Update the queue with new keys."""
        batch_size = keys.shape[0]

        # Gather keys from all GPUs
        if dist.is_available() and dist.is_initialized():
            keys_gathered = [torch.zeros_like(keys) for _ in range(dist.get_world_size())]
            dist.all_gather(keys_gathered, keys)
            keys = torch.cat(keys_gathered, dim=0)
            batch_size = keys.shape[0]

        ptr = int(self.queue_ptr)
        assert self.queue_size % batch_size == 0, \
            f'Queue size {self.queue_size} must be divisible by batch size {batch_size}'

        # Replace keys at ptr
        self.queue[:, ptr:ptr + batch_size] = keys.T
        ptr = (ptr + batch_size) % self.queue_size
        self.queue_ptr[0] = ptr

    @torch.no_grad()
    def _batch_shuffle_ddp(self, x: torch.Tensor) -> tuple:
        """Batch shuffle for contrastive learning."""
        if not dist.is_available() or not dist.is_initialized():
            return x, None

        batch_size = x.size(0)
        shuffle_idx = torch.randperm(batch_size, device=x.device)
        reverse_idx = torch.argsort(shuffle_idx)

        x_shuffled = x[shuffle_idx]
        return x_shuffled, reverse_idx

    @torch.no_grad()
    def _batch_unshuffle_ddp(self, x: torch.Tensor, reverse_idx: torch.Tensor) -> torch.Tensor:
        if reverse_idx is None:
            return x
        return x[reverse_idx]

    def forward(self, x_q: torch.Tensor, x_k: torch.Tensor) -> torch.Tensor:
        """Forward pass computing InfoNCE loss.

        Args:
            x_q: Query images (first augmentation)
            x_k: Key images (second augmentation)

        Returns:
            InfoNCE contrastive loss.
        """
        batch_size = x_q.size(0)

        # Query: compute features
        q = self.encoder_q(x_q)
        q = self.projector_q(q)
        q = F.normalize(q, dim=1)

        # Key: compute features (no grad + shuffle + momentum update)
        with torch.no_grad():
            self._momentum_update_key_encoder()

            # Shuffle keys for distributed training
            x_k_shuffled, reverse_idx = self._batch_shuffle_ddp(x_k)

            k = self.encoder_k(x_k_shuffled)
            k = self.projector_k(k)
            k = F.normalize(k, dim=1)

            # Unshuffle
            k = self._batch_unshuffle_ddp(k, reverse_idx)

        # InfoNCE loss
        # Positive logits: (N, 1)
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)

        # Negative logits: (N, K) where K = queue_size
        queue = self.queue.clone().detach()
        l_neg = torch.einsum('nc,ck->nk', [q, queue])

        # Logits: (N, 1 + K)
        logits = torch.cat([l_pos, l_neg], dim=1) / self.temperature

        # Labels: positive index is 0
        labels = torch.zeros(batch_size, dtype=torch.long, device=q.device)

        loss = F.cross_entropy(logits, labels)

        # Update queue
        self._dequeue_and_enqueue(k)

        return loss

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Get representations from query encoder."""
        return self.encoder_q(x)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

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


def train_one_epoch(model, train_loader, optimizer, scaler, epoch, args):
    model.train()
    losses = AverageMeter()
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}', disable=not args.rank == 0)

    for (x_q, x_k), _ in pbar:
        x_q = x_q.cuda(non_blocking=True)
        x_k = x_k.cuda(non_blocking=True)

        with autocast(enabled=args.use_fp16):
            loss = model(x_q, x_k)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

        losses.update(loss.item(), x_q.size(0))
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
    model = MoCo(
        backbone=args.backbone,
        projection_dim=args.projection_dim,
        queue_size=args.queue_size,
        momentum=args.momentum,
        temperature=args.temperature,
    )
    if args.distributed:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = model.cuda(args.gpu)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
    else:
        model = model.cuda()

    # Optimizer
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr * args.batch_size / 256,
        momentum=args.momentum_sgd,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=0
    )
    scaler = GradScaler(enabled=args.use_fp16)

    # Data
    from augmentations.simclr_aug import SimCLRAugmentation
    aug = SimCLRAugmentation(size=args.image_size)

    if args.dataset == 'cifar10':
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
                    'optimizer': optimizer.state_dict(),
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
    parser = argparse.ArgumentParser('MoCo Self-Supervised Learning')

    parser.add_argument('--backbone', type=str, default='resnet50',
                        choices=['resnet18', 'resnet34', 'resnet50', 'resnet101'])
    parser.add_argument('--projection-dim', type=int, default=128)
    parser.add_argument('--queue-size', type=int, default=65536)
    parser.add_argument('--momentum', type=float, default=0.999)
    parser.add_argument('--temperature', type=float, default=0.2)

    parser.add_argument('--dataset', type=str, default='stl10',
                        choices=['cifar10', 'stl10', 'imagenet'])
    parser.add_argument('--data-dir', type=str, default='./data')
    parser.add_argument('--image-size', type=int, default=224)

    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.03)
    parser.add_argument('--momentum-sgd', type=float, default=0.9)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--use-fp16', action='store_true', default=True)

    parser.add_argument('--distributed', action='store_true')
    parser.add_argument('--output-dir', type=str, default='./checkpoints/moco')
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
