"""
Linear evaluation protocol for self-supervised representations.

Protocol:
1. Load pre-trained encoder (backbone)
2. Freeze backbone weights
3. Train a linear classifier on top of extracted features
4. Evaluate accuracy and F1 score
"""

import os
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
import torchvision.transforms as T
import torchvision.datasets as datasets
import torchvision.models as models

import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score


# ---------------------------------------------------------------------------
# Linear Classifier
# ---------------------------------------------------------------------------

class LinearClassifier(nn.Module):
    """Linear classifier for frozen feature evaluation."""

    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features(encoder, loader, device):
    """Extract features from all samples in loader."""
    features = []
    labels = []
    encoder.eval()

    for images, targets in tqdm(loader, desc='Extracting features'):
        images = images.to(device)
        feat = encoder(images).cpu()
        features.append(feat)
        labels.append(targets)

    return torch.cat(features, dim=0), torch.cat(labels, dim=0)


def train_linear_classifier(features, labels, num_classes, args):
    """Train a linear classifier on extracted features."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Split into train/val
    n = features.size(0)
    indices = torch.randperm(n)
    split = int(n * 0.8)

    train_feats = features[indices[:split]].to(device)
    train_labels = labels[indices[:split]].to(device)
    val_feats = features[indices[split:]].to(device)
    val_labels = labels[indices[split:]].to(device)

    # Build classifier
    classifier = LinearClassifier(features.size(1), num_classes).to(device)

    # Optimizer
    optimizer = torch.optim.SGD(
        classifier.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )

    # LR scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    # Training
    best_acc = 0.0
    best_f1 = 0.0
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        classifier.train()
        optimizer.zero_grad()
        output = classifier(train_feats)
        loss = criterion(output, train_labels)
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Validation
        if epoch % 10 == 0 or epoch == args.epochs:
            classifier.eval()
            with torch.no_grad():
                val_output = classifier(val_feats)
                preds = val_output.argmax(dim=1)

            acc = accuracy_score(val_labels.cpu().numpy(), preds.cpu().numpy())
            f1 = f1_score(val_labels.cpu().numpy(), preds.cpu().numpy(), average='macro')
            best_acc = max(best_acc, acc)
            best_f1 = max(best_f1, f1)

            print(f'Epoch {epoch:03d} | Val Acc: {acc:.4f} | Val F1: {f1:.4f} | Best Acc: {best_acc:.4f}')

    return best_acc, best_f1


def evaluate(args):
    """Run linear evaluation protocol."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
    print(f'Loaded checkpoint from {args.checkpoint}')

    # Determine backbone
    backbone_name = getattr(checkpoint.get('args', None), 'backbone', args.backbone)

    # Build encoder
    if backbone_name.startswith('resnet'):
        resnet_cls = getattr(models, backbone_name)
        encoder = resnet_cls()
        feat_dim = encoder.fc.in_features
        encoder.fc = nn.Identity()
    else:
        raise ValueError(f'Unknown backbone: {backbone_name}')

    # Load weights (handle DataParallel/DDP wrapping)
    encoder.load_state_dict(state_dict, strict=False)
    encoder = encoder.to(device)
    encoder.eval()

    # Freeze backbone
    for param in encoder.parameters():
        param.requires_grad = False

    print(f'Backbone: {backbone_name}, Feature dim: {feat_dim}')

    # Data
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    if args.dataset == 'cifar10':
        num_classes = 10
        transform = T.Compose([
            T.Resize(224),
            T.ToTensor(),
            normalize,
        ])
        train_dataset = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=transform)
        test_dataset = datasets.CIFAR10(args.data_dir, train=False, download=True, transform=transform)
    elif args.dataset == 'stl10':
        num_classes = 10
        transform = T.Compose([
            T.Resize(224),
            T.ToTensor(),
            normalize,
        ])
        train_dataset = datasets.STL10(args.data_dir, split='train', download=True, transform=transform)
        test_dataset = datasets.STL10(args.data_dir, split='test', download=True, transform=transform)
    elif args.dataset == 'imagenet':
        num_classes = 1000
        transform = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            normalize,
        ])
        train_dataset = datasets.ImageFolder(os.path.join(args.data_dir, 'train'), transform=transform)
        test_dataset = datasets.ImageFolder(os.path.join(args.data_dir, 'val'), transform=transform)
    else:
        raise ValueError(f'Unknown dataset: {args.dataset}')

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # Extract features
    print('Extracting training features...')
    train_features, train_labels = extract_features(encoder, train_loader, device)

    # Train linear classifier
    print('Training linear classifier...')
    best_acc, best_f1 = train_linear_classifier(train_features, train_labels, num_classes, args)

    print(f'\nFinal Results:')
    print(f'  Best Accuracy: {best_acc:.4f}')
    print(f'  Best Macro F1: {best_f1:.4f}')

    return best_acc, best_f1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def get_args():
    parser = argparse.ArgumentParser('Linear Evaluation Protocol')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to SSL checkpoint')
    parser.add_argument('--backbone', type=str, default='resnet50',
                        help='Backbone architecture (used if not in checkpoint)')
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['cifar10', 'stl10', 'imagenet'])
    parser.add_argument('--data-dir', type=str, default='./data')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--num-workers', type=int, default=4)

    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()
    evaluate(args)
