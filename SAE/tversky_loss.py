import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TverskyLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 0.7,
        beta: float = 0.3,
        smooth: float = 1e-6,
        weight: Optional[torch.Tensor] = None,
        reduction: str = 'mean'
    ):
        super(TverskyLoss, self).__init__()

        assert alpha + beta <= 2.0, "α + β should be <= 2.0"
        assert alpha >= 0 and beta >= 0, "α and β must be >= 0"

        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.weight = weight
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]

        probs = F.softmax(logits, dim=1)

        if targets.dim() == 1:
            targets_one_hot = F.one_hot(targets, num_classes=num_classes).float()
        else:
            targets_one_hot = targets.float()


        TP = (probs * targets_one_hot).sum(dim=0)
        FP = (probs * (1 - targets_one_hot)).sum(dim=0)
        FN = ((1 - probs) * targets_one_hot).sum(dim=0)

        tversky_index = (TP + self.smooth) / (
            TP + self.alpha * FP + self.beta * FN + self.smooth
        )

        tversky_loss = 1 - tversky_index

        if self.weight is not None:
            if self.weight.device != tversky_loss.device:
                self.weight = self.weight.to(tversky_loss.device)
            tversky_loss = tversky_loss * self.weight

        if self.reduction == 'mean':
            return tversky_loss.mean()
        elif self.reduction == 'sum':
            return tversky_loss.sum()
        else:
            return tversky_loss


class FocalTverskyLoss(nn.Module):

    def __init__(
        self,
        alpha: float = 0.7,
        beta: float = 0.3,
        gamma: float = 1.333,
        smooth: float = 1e-6,
        weight: Optional[torch.Tensor] = None,
        reduction: str = 'mean'
    ):
        super(FocalTverskyLoss, self).__init__()
        self.tversky = TverskyLoss(alpha, beta, smooth, weight, reduction='none')
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        tversky_loss = self.tversky(logits, targets)
        focal_tversky_loss = torch.pow(tversky_loss, self.gamma)

        if self.reduction == 'mean':
            return focal_tversky_loss.mean()
        elif self.reduction == 'sum':
            return focal_tversky_loss.sum()
        else:
            return focal_tversky_loss


class HybridLoss(nn.Module):

    def __init__(
        self,
        alpha: float = 0.7,
        beta: float = 0.3,
        ce_weight: float = 0.5,
        tversky_weight: float = 0.5,
        class_weight: Optional[torch.Tensor] = None,
        smooth: float = 1e-6
    ):
        super(HybridLoss, self).__init__()
        self.tversky_loss = TverskyLoss(alpha, beta, smooth)
        self.ce_weight = ce_weight
        self.tversky_weight = tversky_weight
        self.class_weight = class_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, weight=self.class_weight)

        tversky_loss = self.tversky_loss(logits, targets)

        total_loss = self.ce_weight * ce_loss + self.tversky_weight * tversky_loss

        return total_loss


# Recommended configurations
TVERSKY_CONFIGS = {
    'balanced_acc_focus': {
        'description': 'Focus on improving Balanced Accuracy (increase FP penalty)',
        'alpha': 0.7,
        'beta': 0.3,
        'use_focal': False
    },
    'high_balanced_acc': {
        'description': 'Highly focused on Balanced Accuracy (strong FP penalty)',
        'alpha': 0.8,
        'beta': 0.2,
        'use_focal': False
    },
    'f1_like': {
        'description': 'Similar to F1 (equivalent to Dice Loss)',
        'alpha': 0.5,
        'beta': 0.5,
        'use_focal': False
    },
    'balanced': {
        'description': 'Balance FP and FN',
        'alpha': 0.6,
        'beta': 0.4,
        'use_focal': False
    },
    'focal_balanced_acc': {
        'description': 'Focal Tversky + Balanced Acc optimization',
        'alpha': 0.7,
        'beta': 0.3,
        'use_focal': True,
        'gamma': 1.333
    },
    'hybrid': {
        'description': 'Hybrid CE and Tversky (stable training)',
        'alpha': 0.7,
        'beta': 0.3,
        'ce_weight': 0.5,
        'tversky_weight': 0.5
    }
}


def get_tversky_loss(config_name: str = 'balanced_acc_focus', **kwargs):
    if config_name not in TVERSKY_CONFIGS:
        raise ValueError(f"Unknown config: {config_name}. Available: {list(TVERSKY_CONFIGS.keys())}")

    config = TVERSKY_CONFIGS[config_name].copy()
    config.update(kwargs)

    config.pop('description', None)

    if config.pop('use_focal', False):
        return FocalTverskyLoss(**config)
    elif 'ce_weight' in config:
        return HybridLoss(**config)
    else:
        return TverskyLoss(**config)


if __name__ == "__main__":
    print("="*80)
    print("Tversky Loss Test")
    print("="*80)

    batch_size = 32
    num_classes = 2

    logits = torch.randn(batch_size, num_classes)
    targets = torch.randint(0, num_classes, (batch_size,))

    print(f"\nTest data: batch_size={batch_size}, num_classes={num_classes}")
    print(f"Targets distribution: {targets.bincount()}")

    for config_name in TVERSKY_CONFIGS.keys():
        print(f"\n{'-'*80}")
        print(f"Config: {config_name}")
        print(f"Description: {TVERSKY_CONFIGS[config_name]['description']}")

        loss_fn = get_tversky_loss(config_name)
        loss = loss_fn(logits, targets)

        print(f"Loss value: {loss.item():.4f}")

        if hasattr(loss_fn, 'alpha'):
            print(f"Params: α={loss_fn.alpha}, β={loss_fn.beta}")
        if hasattr(loss_fn, 'gamma'):
            print(f"Focal param: γ={loss_fn.gamma}")

    print(f"\n{'='*80}")
    print("Comparison with standard Cross Entropy:")
    ce_loss = F.cross_entropy(logits, targets)
    print(f"CE Loss: {ce_loss.item():.4f}")
    print("="*80)
