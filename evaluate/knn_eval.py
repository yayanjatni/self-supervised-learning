"""
k-NN evaluation protocol for self-supervised representations.

Simple non-parametric evaluation using k-nearest neighbors on extracted features.
Reports Top-1 and Top-5 accuracy.
"""

import os
import argparse

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.datasets as datasets
import torchvision.models as models
from torch.utils.data import DataLoader

import numpy as np
from tqdm import tqdm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


@torch.no_grad()
def extract_features(encoder, loader, device):
    """Extract features from all samples in loader."""
    features = []
    labels = []
    encoder.eval()

    for images, targets in tqdm(loader, desc='Extracting features'):
        images = images.to(device)
        feat = encoder(images).cpu().numpy()
        features.append(feat)
        labels.append(targets.numpy())

    return np.concatenate(features, axis=0), np.concatenate(labels, axis=0)


def evaluate(args):
    """Run k-NN evaluation."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
    print(f'Loaded checkpoint from {args.checkpoint}')

    # Build encoder
    backbone_name = getattr(checkpoint.get('args', None), 'backbone', args.backbone)
    if backbone_name.startswith('resnet'):
        resnet_cls = getattr(models, backbone_name)
        encoder = resnet_cls()
        feat_dim = encoder.fc.in_features
        encoder.fc = nn.Identity()
    else:
        raise ValueError(f'Unknown backbone: {backbone_name}')

    encoder.load_state_dict(state_dict, strict=False)
    encoder = encoder.to(device)
    encoder.eval()

    # Freeze
    for param in encoder.parameters():
        param.requires_grad = False

    print(f'Backbone: {backbone_name}, Feature dim: {feat_dim}')

    # Data
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        normalize,
    ])

    if args.dataset == 'cifar10':
        num_classes = 10
        train_dataset = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=transform)
        test_dataset = datasets.CIFAR10(args.data_dir, train=False, download=True, transform=transform)
    elif args.dataset == 'stl10':
        num_classes = 10
        train_dataset = datasets.STL10(args.data_dir, split='train', download=True, transform=transform)
        test_dataset = datasets.STL10(args.data_dir, split='test', download=True, transform=transform)
    elif args.dataset == 'imagenet':
        num_classes = 1000
        train_dataset = datasets.ImageFolder(os.path.join(args.data_dir, 'train'), transform=transform)
        test_dataset = datasets.ImageFolder(os.path.join(args.data_dir, 'val'), transform=transform)
    else:
        raise ValueError(f'Unknown dataset: {args.dataset}')

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # Extract features
    print('Extracting training features...')
    train_features, train_labels = extract_features(encoder, train_loader, device)
    print(f'Training set: {train_features.shape}')

    print('Extracting test features...')
    test_features, test_labels = extract_features(encoder, test_loader, device)
    print(f'Test set: {test_features.shape}')

    # Normalize features
    train_features = train_features / (np.linalg.norm(train_features, axis=1, keepdims=True) + 1e-10)
    test_features = test_features / (np.linalg.norm(test_features, axis=1, keepdims=True) + 1e-10)

    # k-NN classifier
    print(f'Training k-NN (k={args.k})...')
    knn = KNeighborsClassifier(
        n_neighbors=args.k,
        metric='cosine',
        n_jobs=args.num_workers,
    )
    knn.fit(train_features, train_labels)

    # Predict
    print('Evaluating...')
    preds = knn.predict(test_features)
    probs = knn.predict_proba(test_features)

    # Top-1 accuracy
    top1 = accuracy_score(test_labels, preds)

    # Top-5 accuracy
    top5_preds = np.argsort(probs, axis=1)[:, -5:]
    top5_correct = np.array([test_labels[i] in top5_preds[i] for i in range(len(test_labels))])
    top5 = top5_correct.mean()

    print(f'\nk-NN Results (k={args.k}):')
    print(f'  Top-1 Accuracy: {top1:.4f}')
    print(f'  Top-5 Accuracy: {top5:.4f}')

    return top1, top5


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def get_args():
    parser = argparse.ArgumentParser('k-NN Evaluation')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to SSL checkpoint')
    parser.add_argument('--backbone', type=str, default='resnet50')
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['cifar10', 'stl10', 'imagenet'])
    parser.add_argument('--data-dir', type=str, default='./data')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--k', type=int, default=200,
                        help='Number of nearest neighbors')
    parser.add_argument('--num-workers', type=int, default=4)

    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()
    evaluate(args)
