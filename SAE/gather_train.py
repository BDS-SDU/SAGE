import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader
import numpy as np
import random
import json
import os
import logging
from tqdm import tqdm
from typing import Dict, Optional, Tuple
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, balanced_accuracy_score, roc_auc_score, matthews_corrcoef

from config import (
    SAE_CONFIG, JUMPRELU_CONFIG, get_d_in, get_d_sae,
    get_checkpoint_path, get_results_path
)
from data_loader import load_dataset, create_dataloader
from tversky_loss import TverskyLoss, FocalTverskyLoss, get_tversky_loss

logger = logging.getLogger(__name__)


def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    unique, counts = np.unique(labels, return_counts=True)

    n_samples = len(labels)
    n_classes = len(unique)

    weights = n_samples / (n_classes * counts)

    weights = weights / weights[0]

    logger.info(f"Automatically computed class weights: {weights}")
    logger.info(f"  Class distribution: {dict(zip(unique, counts))}")

    return torch.tensor(weights, dtype=torch.float32)


def find_best_threshold_for_f1(probs: np.ndarray, labels: np.ndarray, num_steps: int = 100) -> tuple:
    best_f1 = 0.0
    best_threshold = 0.5

    for threshold in np.linspace(0.1, 0.9, num_steps):
        preds = (probs >= threshold).astype(int)
        f1 = f1_score(labels, preds, zero_division=0)

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    return best_threshold, best_f1


def find_best_threshold_for_mcc(probs: np.ndarray, labels: np.ndarray, num_steps: int = 100) -> tuple:
    best_mcc = -1.0
    best_threshold = 0.5

    for threshold in np.linspace(0.1, 0.9, num_steps):
        preds = (probs >= threshold).astype(int)
        try:
            mcc = matthews_corrcoef(labels, preds)
        except Exception:
            mcc = -1.0

        if mcc > best_mcc:
            best_mcc = mcc
            best_threshold = threshold

    return best_threshold, best_mcc


class JumpReLUSAE(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_sae: int,
        l0_coef: float = 5.0,
        init_threshold: float = 0.0
    ):
        super().__init__()

        self.d_in = d_in
        self.d_sae = d_sae
        self.l0_coef = l0_coef

        self.encoder = nn.Linear(d_in, d_sae)
        self.decoder = nn.Linear(d_sae, d_in, bias=False)

        self.threshold = nn.Parameter(torch.ones(d_sae) * init_threshold)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.encoder.weight)
        nn.init.zeros_(self.encoder.bias)
        nn.init.xavier_uniform_(self.decoder.weight)

        with torch.no_grad():
            self.decoder.weight.data = F.normalize(self.decoder.weight.data, dim=0)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre_activation = self.encoder(x)

        z = F.relu(pre_activation - self.threshold)

        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple:
        pre_activation = self.encoder(x)
        z = F.relu(pre_activation - self.threshold)

        x_recon = self.decode(z)

        return x_recon, z, pre_activation


class SAEClassifierMultiTask(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_sae: int,
        num_classes: int = 2,
        l0_coef: float = 5.0,
        init_threshold: float = 0.0
    ):
        super().__init__()

        self.sae = JumpReLUSAE(d_in, d_sae, l0_coef, init_threshold)

        self.classifier = nn.Linear(d_sae, num_classes)

        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x: torch.Tensor, return_all: bool = False) -> tuple:
        x_recon, z, pre_activation = self.sae(x)

        logits = self.classifier(z)

        l0_loss = self.sae.l0_coef * torch.mean(
            torch.sigmoid((pre_activation - self.sae.threshold) / 0.1)
        )

        if return_all:
            return logits, x_recon, z, l0_loss, pre_activation
        else:
            return logits, x_recon, z, l0_loss


def compute_multitask_loss(
    logits: torch.Tensor,
    x_recon: torch.Tensor,
    l0_loss: torch.Tensor,
    x: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 0.1,
    gamma: float = 1.0,
    class_weights: Optional[torch.Tensor] = None,
    loss_fn: Optional[nn.Module] = None,
    use_tversky: bool = False,
    tversky_alpha: float = 0.7,
    tversky_beta: float = 0.3
) -> Tuple[torch.Tensor, Dict[str, float]]:
    recon_loss = F.mse_loss(x_recon, x)

    sparse_loss = l0_loss

    if loss_fn is not None:
        class_loss = loss_fn(logits, labels)
    elif use_tversky:
        tversky_loss_fn = TverskyLoss(
            alpha=tversky_alpha,
            beta=tversky_beta,
            weight=class_weights
        )
        class_loss = tversky_loss_fn(logits, labels)
    else:
        if class_weights is not None:
            class_weights = class_weights.to(logits.device)
            class_loss = F.cross_entropy(logits, labels, weight=class_weights)
        else:
            class_loss = F.cross_entropy(logits, labels)

    total_loss = alpha * recon_loss + beta * sparse_loss + gamma * class_loss

    loss_dict = {
        'total_loss': total_loss.item(),
        'recon_loss': recon_loss.item(),
        'sparse_loss': sparse_loss.item(),
        'class_loss': class_loss.item(),
        'alpha': alpha,
        'beta': beta,
        'gamma': gamma
    }

    if use_tversky:
        loss_dict['tversky_alpha'] = tversky_alpha
        loss_dict['tversky_beta'] = tversky_beta

    return total_loss, loss_dict


def evaluate_model(
    model: SAEClassifierMultiTask,
    data_loader: DataLoader,
    device: str,
    optimize_threshold: bool = True
) -> Dict[str, float]:
    model.eval()
    all_probs = []
    all_labels = []
    total_loss = 0.0
    n_batches = 0
    active_sum = 0.0
    active_per_sample_sum = 0.0
    feature_count_sum = 0.0
    sample_count = 0

    with torch.no_grad():
        for acts, labels in data_loader:
            acts = acts.to(device)
            labels = labels.to(device)

            logits, x_recon, z, l0_loss = model(acts)

            loss, loss_dict = compute_multitask_loss(
                logits, x_recon, l0_loss, acts, labels
            )
            total_loss += loss_dict['total_loss']
            n_batches += 1

            probs = torch.softmax(logits, dim=1)

            all_probs.extend(probs[:, 1].cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            active_mask = z > 0
            active_sum += active_mask.sum().item()
            active_per_sample_sum += active_mask.sum(dim=1).float().sum().item()
            feature_count_sum += float(z.numel())
            sample_count += z.shape[0]

    if not all_probs:
        return {}

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    default_threshold = 0.5
    default_preds = (all_probs >= default_threshold).astype(int)
    default_accuracy = accuracy_score(all_labels, default_preds)
    default_balanced_acc = balanced_accuracy_score(all_labels, default_preds)
    default_f1 = f1_score(all_labels, default_preds, zero_division=0)
    default_precision = precision_score(all_labels, default_preds, zero_division=0)
    default_recall = recall_score(all_labels, default_preds, zero_division=0)
    try:
        default_mcc = matthews_corrcoef(all_labels, default_preds)
    except Exception:
        default_mcc = 0.0

    if optimize_threshold:
        best_threshold, best_f1 = find_best_threshold_for_f1(all_probs, all_labels)
        best_mcc_threshold, best_mcc = find_best_threshold_for_mcc(all_probs, all_labels)
    else:
        best_threshold = default_threshold
        best_f1 = default_f1
        best_mcc_threshold = default_threshold
        best_mcc = default_mcc
    best_preds = (all_probs >= best_threshold).astype(int)
    best_accuracy = accuracy_score(all_labels, best_preds)
    best_balanced_acc = balanced_accuracy_score(all_labels, best_preds)
    best_precision = precision_score(all_labels, best_preds, zero_division=0)
    best_recall = recall_score(all_labels, best_preds, zero_division=0)
    try:
        mcc_at_best_threshold = matthews_corrcoef(all_labels, best_preds)
    except Exception:
        mcc_at_best_threshold = 0.0

    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = 0.0

    if sample_count == 0 or feature_count_sum == 0:
        avg_active_features = 0.0
        sparsity = 0.0
    else:
        avg_active_features = active_per_sample_sum / sample_count
        sparsity = active_sum / feature_count_sum

    metrics = {
        'accuracy': best_accuracy,
        'balanced_accuracy': best_balanced_acc,
        'f1': best_f1,
        'mcc': mcc_at_best_threshold,
        'precision': best_precision,
        'recall': best_recall,
        'threshold': best_threshold,
        'best_f1': best_f1,
        'best_threshold': best_threshold,
        'best_accuracy': best_accuracy,
        'best_balanced_accuracy': best_balanced_acc,
        'best_mcc': best_mcc,
        'best_mcc_threshold': best_mcc_threshold,
        'best_precision': best_precision,
        'best_recall': best_recall,
        'default_threshold': default_threshold,
        'default_accuracy': default_accuracy,
        'default_balanced_accuracy': default_balanced_acc,
        'default_f1': default_f1,
        'default_mcc': default_mcc,
        'default_precision': default_precision,
        'default_recall': default_recall,
        'auc': auc,
        'avg_active_features': avg_active_features,
        'sparsity': sparsity,
        'feature_sparsity': sparsity,
        'avg_loss': total_loss / n_batches if n_batches > 0 else 0.0
    }

    return metrics


def train_multitask_sae(
    dataset_name: str,
    pooling: str,
    layer_config: str,
    data_mode: str = 'auto',
    model_path: str = None,
    device: str = 'cuda',
    expansion_factor: int = 4,
    alpha: float = 1.0,  
    beta: float = 0.1,  
    gamma: float = 1.0,  
    batch_size: int = 256,
    learning_rate: float = 1e-4,
    epochs: int = 20,
    weight_decay: float = 1e-5,
    l0_coef: float = 5.0,
    use_tversky: bool = False,
    tversky_alpha: float = 0.7, 
    tversky_beta: float = 0.3,   
    log_every: int = 50,
    use_class_weight: bool = True,
    class_weight_values: Optional[list] = None, 
    early_stopping_patience: int = 5,
    optimize_for_f1: bool = True,
    checkpoint_path: str = None,
    no_checkpoint: bool = False,
    seed: int = None,
    preloaded_train_data: Optional[Dict[str, np.ndarray]] = None,
    preloaded_test_data: Optional[Dict[str, np.ndarray]] = None
) -> Tuple[Optional[str], str]:
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        logger.info(f"Set random seed: {seed}")

    logger.info("=" * 80)
    logger.info("Starting multitask joint training of SAE and classifier")
    logger.info("=" * 80)
    logger.info(f"Dataset: {dataset_name}")
    logger.info(f"Pooling: {pooling}")
    logger.info(f"Layer config: {layer_config}")
    logger.info(f"Expansion factor: {expansion_factor}x")
    logger.info(f"Loss weights: α={alpha}, β={beta}, γ={gamma}")
    logger.info(f"Learning rate: {learning_rate}, batch size: {batch_size}")
    logger.info("=" * 80)

    logger.info("\nLoading data...")
    if preloaded_train_data is not None:
        train_data = preloaded_train_data
        logger.info("Using preloaded training data")
    else:
        train_data = load_dataset(
            dataset_name, 'train', pooling, layer_config, data_mode, model_path
        )

    if preloaded_test_data is not None:
        test_data = preloaded_test_data
        logger.info("Using preloaded test data")
    else:
        test_data = load_dataset(
            dataset_name, 'test', pooling, layer_config, data_mode, model_path
        )

    actual_d_in = train_data['activations'].shape[1]
    d_in = actual_d_in
    d_sae = get_d_sae(d_in, expansion_factor)

    logger.info(f"Input dim: {d_in}, SAE dim: {d_sae}")

    train_loader = create_dataloader(
        train_data['activations'], train_data['labels'],
        batch_size=batch_size, shuffle=True
    )
    test_loader = create_dataloader(
        test_data['activations'], test_data['labels'],
        batch_size=batch_size, shuffle=False
    )

    logger.info(f"Train samples: {len(train_data['activations'])}, test samples: {len(test_data['activations'])}")

    if class_weight_values is not None:
        class_weights = torch.tensor(class_weight_values, dtype=torch.float32)
        logger.info(f"Using preset class weights: {class_weights.numpy()}")
        logger.info(f"  Negative weight: {class_weight_values[0]}, positive weight: {class_weight_values[1]}")
    elif use_class_weight:
        class_weights = compute_class_weights(train_data['labels'])
    else:
        class_weights = None

    if use_tversky:
        logger.info(f"\nUsing Tversky Loss:")
        logger.info(f"  α (FP penalty): {tversky_alpha}")
        logger.info(f"  β (FN penalty): {tversky_beta}")
        logger.info(f"  Note: α>{tversky_beta}, increases penalty on False Positives, improves Specificity and Balanced Acc")
    else:
        logger.info("\nUsing standard Cross Entropy Loss")

    if class_weights is not None:
        logger.info(f"Class weights: {class_weights.numpy()}")

    logger.info("\nInitializing model...")
    model = SAEClassifierMultiTask(
        d_in=d_in,
        d_sae=d_sae,
        num_classes=2,
        l0_coef=l0_coef
    ).to(device)

    optimizer = Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )

    def format_loss_tag(alpha_value: float, beta_value: float, gamma_value: float, l0_value: float) -> str:
        def fmt(value: float) -> str:
            return format(value, "g")
        return f"loss_a{fmt(alpha_value)}_b{fmt(beta_value)}_g{fmt(gamma_value)}_l0{fmt(l0_value)}"

    loss_tag = format_loss_tag(alpha, beta, gamma, l0_coef)

    checkpoint_path_to_use: Optional[str] = None
    if no_checkpoint:
        if checkpoint_path:
            logger.info(f"no_checkpoint enabled, skipping checkpoint save: {checkpoint_path}")
        else:
            logger.info("no_checkpoint enabled, skipping checkpoint save")
    else:
        if checkpoint_path is None:
            checkpoint_path = get_checkpoint_path(
                dataset_name, pooling, layer_config, 'multitask', expansion_factor, seed, class_weight_values, loss_tag
            )
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        checkpoint_path_to_use = checkpoint_path

    logger.info(f"\nStarting training for {epochs} epochs...")

    best_mcc = -1.0
    best_metrics = None
    best_epoch = None
    patience_counter = 0

    training_history = []

    for epoch in range(epochs):
        model.train()
        epoch_losses = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (acts, labels) in enumerate(pbar):
            acts = acts.to(device)
            labels = labels.to(device)

            logits, x_recon, z, l0_loss = model(acts)

            total_loss, loss_dict = compute_multitask_loss(
                logits, x_recon, l0_loss, acts, labels,
                alpha=alpha, beta=beta, gamma=gamma,
                class_weights=class_weights,
                use_tversky=use_tversky,
                tversky_alpha=tversky_alpha,
                tversky_beta=tversky_beta
            )

            optimizer.zero_grad()
            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            epoch_losses.append(loss_dict)

            if batch_idx % log_every == 0:
                pbar.set_postfix({
                    'Loss': f"{loss_dict['total_loss']:.4f}",
                    'Recon': f"{loss_dict['recon_loss']:.4f}",
                    'Sparse': f"{loss_dict['sparse_loss']:.4f}",
                    'Class': f"{loss_dict['class_loss']:.4f}"
                })

        avg_losses = {
            key: np.mean([d[key] for d in epoch_losses])
            for key in epoch_losses[0].keys()
        }
        logger.info(f"\nEpoch {epoch+1} evaluation...")

        train_metrics = evaluate_model(model, train_loader, device, optimize_threshold=False)
        test_metrics = evaluate_model(model, test_loader, device, optimize_for_f1)

        epoch_summary = {
            'epoch': epoch + 1,
            'train_loss': float(avg_losses['total_loss']),
            'train_recon_loss': float(avg_losses['recon_loss']),
            'train_sparse_loss': float(avg_losses['sparse_loss']),
            'train_class_loss': float(avg_losses['class_loss']),
            'train_accuracy': float(train_metrics.get('accuracy', 0.0)),
            'train_f1': float(train_metrics.get('f1', 0.0)),
            'train_mcc': float(train_metrics.get('mcc', 0.0)),
            'train_precision': float(train_metrics.get('precision', 0.0)),
            'train_recall': float(train_metrics.get('recall', 0.0)),
            'train_threshold': float(train_metrics.get('threshold', 0.5)),
            'test_accuracy': float(test_metrics['accuracy']),
            'test_balanced_accuracy': float(test_metrics['balanced_accuracy']),
            'test_f1': float(test_metrics['f1']),
            'test_mcc': float(test_metrics.get('mcc', 0.0)),
            'test_best_mcc': float(test_metrics.get('best_mcc', 0.0)),
            'test_best_mcc_threshold': float(test_metrics.get('best_mcc_threshold', 0.5)),
            'test_precision': float(test_metrics['precision']),
            'test_recall': float(test_metrics['recall']),
            'test_threshold': float(test_metrics['threshold']),
            'test_sparsity': float(test_metrics['sparsity']),
            'test_avg_active': float(test_metrics['avg_active_features']),
            'test_default_accuracy': float(test_metrics['default_accuracy']),
            'test_default_balanced_accuracy': float(test_metrics['default_balanced_accuracy']),
            'test_default_f1': float(test_metrics['default_f1']),
            'test_default_mcc': float(test_metrics.get('default_mcc', 0.0)),
            'test_default_precision': float(test_metrics['default_precision']),
            'test_default_recall': float(test_metrics['default_recall']),
        }
        training_history.append(epoch_summary)

        logger.info(f"  Train - Loss: {avg_losses['total_loss']:.4f}, "
                   f"F1: {train_metrics['f1']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
        logger.info(f"  Test - Loss: {test_metrics['avg_loss']:.4f}, "
                   f"F1: {test_metrics['f1']:.4f}, Acc: {test_metrics['accuracy']:.4f}")
        logger.info(f"  Best F1: {test_metrics['best_f1']:.4f} (threshold: {test_metrics['best_threshold']:.3f})")
        logger.info(f"  Best MCC: {test_metrics['best_mcc']:.4f} (threshold: {test_metrics['best_mcc_threshold']:.3f})")
        logger.info(f"  Feature sparsity: {test_metrics['feature_sparsity']:.4f}")

        scheduler.step(test_metrics['best_mcc'])

        current_mcc = test_metrics['best_mcc']
        if current_mcc > best_mcc:
            best_mcc = current_mcc
            best_metrics = dict(test_metrics)
            best_epoch = epoch + 1
            patience_counter = 0

            if checkpoint_path_to_use:
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_f1': test_metrics.get('best_f1'),
                    'best_mcc': best_mcc,
                    'best_metrics': best_metrics,
                    'config': {
                        'dataset': dataset_name,
                        'pooling': pooling,
                        'layer_config': layer_config,
                        'expansion_factor': expansion_factor,
                        'alpha': alpha,
                        'beta': beta,
                        'gamma': gamma,
                        'learning_rate': learning_rate,
                        'batch_size': batch_size,
                        'l0_coef': l0_coef,
                        'd_in': d_in,
                        'd_sae': d_sae
                    }
                }
                torch.save(checkpoint, checkpoint_path_to_use)
                logger.info(f"  Saved best model: {checkpoint_path_to_use}")
            else:
                logger.info("  Skipped saving best model (no_checkpoint)")
        else:
            patience_counter += 1

        if patience_counter >= early_stopping_patience:
            logger.info(f"\nEarly stopping! No improvement for {early_stopping_patience} consecutive epochs")
            break

    logger.info("\n" + "=" * 80)
    logger.info("Training completed!")
    logger.info("=" * 80)
    logger.info(f"Best test MCC: {best_mcc:.4f}")
    logger.info(f"Best epoch: {best_epoch}")
    logger.info(f"Best metrics: {best_metrics}")
    if checkpoint_path_to_use:
        logger.info(f"Checkpoint saved to: {checkpoint_path_to_use}")
    else:
        logger.info("Checkpoint saving disabled (no_checkpoint)")

    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.float32):
            return float(obj)
        elif isinstance(obj, np.float64):
            return float(obj)
        elif isinstance(obj, np.int32):
            return int(obj)
        elif isinstance(obj, np.int64):
            return int(obj)
        elif isinstance(obj, dict):
            return {key: convert_numpy(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(item) for item in obj]
        else:
            return obj

    def format_best_metrics(metrics: Optional[Dict[str, float]]) -> Dict[str, float]:
        if not metrics:
            return {}
        formatted = {
            'accuracy': metrics['accuracy'],
            'balanced_accuracy': metrics['balanced_accuracy'],
            'f1': metrics['f1'],
            'mcc': metrics.get('mcc'),
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'threshold': metrics['threshold'],
            'default_threshold': metrics['default_threshold'],
            'default_accuracy': metrics['default_accuracy'],
            'default_balanced_accuracy': metrics['default_balanced_accuracy'],
            'default_f1': metrics['default_f1'],
            'default_mcc': metrics.get('default_mcc'),
            'default_precision': metrics['default_precision'],
            'default_recall': metrics['default_recall'],
            'avg_active_features': metrics['avg_active_features'],
            'sparsity': metrics['sparsity'],
            'feature_sparsity': metrics.get('feature_sparsity', metrics['sparsity']),
            'best_f1': metrics.get('f1'),
            'best_accuracy': metrics.get('accuracy'),
            'best_mcc': metrics.get('best_mcc'),
            'best_mcc_threshold': metrics.get('best_mcc_threshold'),
            'best_precision': metrics.get('precision'),
            'best_recall': metrics.get('recall'),
            'best_balanced_accuracy': metrics.get('balanced_accuracy')
        }
        return formatted

    formatted_best_metrics = format_best_metrics(best_metrics)

    results = {
        'config': {
            'dataset': dataset_name,
            'pooling': pooling,
            'layer_config': layer_config,
            'expansion_factor': expansion_factor,
            'alpha': alpha,
            'beta': beta,
            'gamma': gamma,
            'learning_rate': learning_rate,
            'batch_size': batch_size,
            'epochs': epochs,
            'l0_coef': l0_coef,
            'd_in': d_in,
            'd_sae': d_sae
        },
        'training_history': convert_numpy(training_history),
        'best_stage': 'multitask',
        'best_epoch': best_epoch,
        'best_metrics': convert_numpy(formatted_best_metrics),
        'best_test_metrics': convert_numpy(formatted_best_metrics)
    }

    results = convert_numpy(results)

    results_path = get_results_path(
        dataset_name, pooling, layer_config, 'multitask', expansion_factor, seed, class_weight_values, loss_tag
    )
    os.makedirs(os.path.dirname(results_path), exist_ok=True)

    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"Detailed results saved to: {results_path}")
    logger.info("=" * 80)

    return checkpoint_path_to_use, results_path


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Multitask joint training of SAE and classifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python gather_train.py --dataset pb_expl_7b --pooling lasttoken --layer_config layer31

  # Custom loss weights
  python gather_train.py --dataset pb_expl_7b --pooling lasttoken --layer_config layer31 \\
    --alpha 1.0 --beta 0.1 --gamma 2.0

  # More training epochs
  python gather_train.py --dataset pb_expl_7b --pooling lasttoken --layer_config layer31 \\
    --epochs 50 --learning-rate 5e-5

  # bigvul dataset
  python gather_train.py --dataset bigvul_expl --pooling lasttoken --layer_config layer31 \\
    --data_mode array_csv --batch-size 128
        """
    )

    parser.add_argument('--dataset', type=str, required=True,
                       choices=['primevul', 'primevul_paired', 'bigvul', 'preciseBugs'],
                       help='Dataset name')
    parser.add_argument('--pooling', type=str, required=True,
                       choices=['firsttoken', 'lasttoken', 'meanpool', 'maxpool'],
                       help='Pooling method')
    parser.add_argument('--layer_config', type=str, required=True,
                       help='Layer config (e.g. layer0, layer1, ..., layer31, all_layers_concat)')

    parser.add_argument('--alpha', type=float, default=1.0,
                       help='Reconstruction loss weight (default: 1.0)')
    parser.add_argument('--beta', type=float, default=0.1,
                       help='Sparsity loss weight (default: 0.1)')
    parser.add_argument('--gamma', type=float, default=1.0,
                       help='Classification loss weight (default: 1.0)')

    parser.add_argument('--batch_size', type=int, default=256,
                       help='Batch size (default: 256)')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='Learning rate (default: 1e-4)')
    parser.add_argument('--epochs', type=int, default=20,
                       help='Training epochs (default: 20)')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='Weight decay (default: 1e-5)')
    parser.add_argument('--l0_coef', type=float, default=5.0,
                       help='L0 sparsity coefficient (default: 5.0)')

    parser.add_argument('--data_mode', type=str, default='auto',
                       choices=['auto', 'dict_npy', 'array_csv', 'extract'],
                       help='Data loading mode (default: auto)')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Model path (only needed for extract mode)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (default: cuda)')
    parser.add_argument('--expansion_factor', type=int, default=4, choices=[4, 8],
                       help='SAE expansion factor (default: 4)')
    parser.add_argument('--log_every', type=int, default=50,
                       help='Log every N batches (default: 50)')
    parser.add_argument('--no_class_weight', action='store_true',
                       help='Do not use class weights')
    parser.add_argument('--class_weights', type=float, nargs=2, default=None,
                       metavar=('NEG_WEIGHT', 'POS_WEIGHT'),
                       help='Preset class weights [negative_weight, positive_weight], e.g. --class_weights 1.0 10.0')
    parser.add_argument('--early_stopping_patience', type=int, default=5,
                       help='Early stopping patience (default: 5)')
    parser.add_argument('--no_optimize_f1', action='store_true',
                       help='Do not optimize F1 score threshold')
    parser.add_argument('--checkpoint_path', type=str, default=None,
                       help='Checkpoint save path (auto-generated by default)')
    parser.add_argument('--no_checkpoint', action='store_true',
                       help='Do not save model checkpoints, only save JSON results')
    parser.add_argument('--log_file', type=str, default=None,
                       help='Log file path')

    args = parser.parse_args()

    log_format = '%(asctime)s - %(levelname)s - %(message)s'

    if args.log_file:
        logging.basicConfig(
            level=logging.INFO,
            format=log_format,
            handlers=[
                logging.FileHandler(args.log_file),
                logging.StreamHandler()
            ]
        )
    else:
        logging.basicConfig(
            level=logging.INFO,
            format=log_format
        )

    checkpoint_path, results_path = train_multitask_sae(
        dataset_name=args.dataset,
        pooling=args.pooling,
        layer_config=args.layer_config,
        data_mode=args.data_mode,
        model_path=args.model_path,
        device=args.device,
        expansion_factor=args.expansion_factor,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        weight_decay=args.weight_decay,
        l0_coef=args.l0_coef,
        log_every=args.log_every,
        use_class_weight=not args.no_class_weight,
        class_weight_values=args.class_weights,
        early_stopping_patience=args.early_stopping_patience,
        optimize_for_f1=not args.no_optimize_f1,
        checkpoint_path=args.checkpoint_path,
        no_checkpoint=args.no_checkpoint
    )

    logger.info(f"\nTraining completed! Results: {results_path}")
    if checkpoint_path:
        logger.info(f"Checkpoint: {checkpoint_path}")
    else:
        logger.info("Checkpoint: not saved (no_checkpoint)")


if __name__ == "__main__":
    main()
