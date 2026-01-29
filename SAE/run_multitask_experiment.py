import argparse
import logging
import os
import sys
import itertools
import json
from typing import List, Optional

from config import EXPERIMENTS, POOLING_METHODS, get_results_path, MODEL_NUM_LAYERS
from data_loader import preload_raw_data, get_data_for_layer
from gather_train import train_multitask_sae


def get_all_results_json_path(dataset: str, model_name: str = None) -> str:
    override_path = os.environ.get('SAE_RESULTS_JSON')
    if override_path:
        return override_path
    result_base = os.environ.get('SAE_RESULT_BASE', '')
    if model_name is None:
        model_name = os.environ.get('SAE_MODEL_NAME', 'unknown_model')
    return os.path.join(result_base, model_name, dataset, 'multitask_all_experiments_results.json')


def load_all_results(json_path: str) -> dict:
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return {'best_checkpoint': None, 'all_results': []}


def save_all_results(json_path: str, data: dict):
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as f:
        json.dump(data, f, indent=2)


def delete_checkpoint_if_exists(checkpoint_path: str, logger):
    if checkpoint_path and os.path.exists(checkpoint_path):
        try:
            os.remove(checkpoint_path)
            logger.info(f"Deleted non-best checkpoint: {checkpoint_path}")
            return True
        except Exception as e:
            logger.warning(f"Failed to delete checkpoint: {checkpoint_path}, error: {e}")
    return False


def check_experiment_completed(all_results: list, pooling: str, layer: str,
                                expansion_factor: int, seed: int,
                                alpha: float, beta: float, gamma: float, l0_coef: float) -> dict:
    for result in all_results:
        if (result.get('pooling') == pooling and
            result.get('layer') == layer and
            result.get('expansion_factor') == expansion_factor and
            result.get('seed') == seed and
            abs(result.get('alpha', 0) - alpha) < 1e-6 and
            abs(result.get('beta', 0) - beta) < 1e-6 and
            abs(result.get('gamma', 0) - gamma) < 1e-6 and
            abs(result.get('l0_coef', 0) - l0_coef) < 1e-6 and
            result.get('status') == 'success'):
            return result
    return None


def get_layer_best_from_results(all_results: list, pooling: str, layer: str,
                                 expansion_factor: int, seed: int) -> tuple:
    best_mcc = -1.0
    best_config = None
    best_metrics = None

    for result in all_results:
        if (result.get('pooling') == pooling and
            result.get('layer') == layer and
            result.get('expansion_factor') == expansion_factor and
            result.get('seed') == seed and
            result.get('status') == 'success'):
            mcc = result.get('best_mcc', -1.0)
            if mcc > best_mcc:
                best_mcc = mcc
                best_config = {
                    'alpha': result.get('alpha'),
                    'beta': result.get('beta'),
                    'gamma': result.get('gamma'),
                    'l0_coef': result.get('l0_coef')
                }
                best_metrics = {
                    'best_mcc': result.get('best_mcc', 0),
                    'best_f1': result.get('best_f1', 0),
                    'best_accuracy': result.get('best_accuracy', 0),
                    'best_balanced_accuracy': result.get('best_balanced_accuracy', 0),
                    'best_precision': result.get('best_precision', 0),
                    'best_recall': result.get('best_recall', 0),
                    'feature_sparsity': result.get('feature_sparsity', 0)
                }

    return best_mcc, best_config, best_metrics


def run_hyperparam_search_experiment(
    dataset: str,
    pooling: str,
    layer_config: str,
    beta_list: list,
    gamma_list: list,
    l0_coef_list: list,
    alpha: float = 1.0,
    data_mode: str = 'auto',
    model_path: str = None,
    device: str = 'cuda',
    expansion_factor: int = 4,
    epochs: int = 10,
    learning_rate: float = 1e-4,
    batch_size: int = 256,
    use_tversky: bool = False,
    tversky_alpha: float = 0.7,
    tversky_beta: float = 0.3,
    class_weight_values: list = None,
    seed: int = 42,
    no_checkpoint: bool = False,
    preloaded_train_data: Optional[dict] = None,
    preloaded_test_data: Optional[dict] = None
):
    logger = logging.getLogger(__name__)

    model_name = os.environ.get('SAE_MODEL_NAME', 'unknown_model')

    logger.info("=" * 80)
    logger.info("Starting hyperparameter search experiment (keep best checkpoint only)")
    logger.info("=" * 80)
    logger.info(f"Model: {model_name}")
    logger.info(f"Dataset: {dataset}")
    logger.info(f"Pooling: {pooling}")
    logger.info(f"Layer config: {layer_config}")
    logger.info(f"Expansion factor: {expansion_factor}x")
    logger.info(f"Fixed params: α={alpha}")
    logger.info(f"Search params:")
    logger.info(f"  β list: {beta_list}")
    logger.info(f"  γ list: {gamma_list}")
    logger.info(f"  L0 coef list: {l0_coef_list}")
    logger.info(f"Epochs: {epochs}, lr: {learning_rate}, batch size: {batch_size}")
    logger.info("=" * 80)

    total_experiments = len(beta_list) * len(gamma_list) * len(l0_coef_list)
    logger.info(f"\nTotal experiments: {total_experiments}")
    hyperparams = list(itertools.product(beta_list, gamma_list, l0_coef_list))

    all_results_path = get_all_results_json_path(dataset, model_name)
    all_results_data = load_all_results(all_results_path)
    logger.info(f"Aggregated results file: {all_results_path}")

    global_best_mcc = -1.0
    global_best_checkpoint = None
    if all_results_data['best_checkpoint']:
        global_best_mcc = all_results_data['best_checkpoint'].get('best_mcc', -1.0)
        global_best_checkpoint = all_results_data['best_checkpoint'].get('checkpoint_path')
        logger.info(f"Current global best MCC: {global_best_mcc:.4f}")

    layer_best_mcc, layer_best_config, layer_best_metrics = get_layer_best_from_results(
        all_results_data['all_results'], pooling, layer_config, expansion_factor, seed
    )
    layer_best_checkpoint = None 

    if layer_best_mcc > -1.0:
        logger.info(f"Restored layer best MCC from existing results: {layer_best_mcc:.4f}")
        logger.info(f"  Config: α={layer_best_config['alpha']}, β={layer_best_config['beta']}, γ={layer_best_config['gamma']}, L0={layer_best_config['l0_coef']}")

    skipped_count = 0
    new_experiments = 0

    for idx, (beta, gamma, l0_coef) in enumerate(hyperparams, 1):
        existing_result = check_experiment_completed(
            all_results_data['all_results'], pooling, layer_config,
            expansion_factor, seed, alpha, beta, gamma, l0_coef
        )

        if existing_result:
            skipped_count += 1
            logger.info(f"\n Skipping experiment {idx}/{total_experiments} (already completed)")
            logger.info(f"   Hyperparams: α={alpha}, β={beta}, γ={gamma}, L0={l0_coef}")
            logger.info(f"   Existing MCC: {existing_result.get('best_mcc', 'N/A'):.4f}")
            continue

        new_experiments += 1
        logger.info("\n" + "=" * 80)
        logger.info(f"Experiment {idx}/{total_experiments} (new experiment #{new_experiments})")
        logger.info("=" * 80)
        logger.info(f"Current hyperparams: α={alpha}, β={beta}, γ={gamma}, L0={l0_coef}")
        logger.info("=" * 80)

        checkpoint_path = None
        current_mcc = -1.0
        current_metrics = {}

        try:
            checkpoint_path, results_path = train_multitask_sae(
                dataset_name=dataset,
                pooling=pooling,
                layer_config=layer_config,
                data_mode=data_mode,
                model_path=model_path,
                device=device,
                expansion_factor=expansion_factor,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                batch_size=batch_size,
                learning_rate=learning_rate,
                epochs=epochs,
                l0_coef=l0_coef,
                use_tversky=use_tversky,
                tversky_alpha=tversky_alpha,
                tversky_beta=tversky_beta,
                class_weight_values=class_weight_values,
                seed=seed,
                no_checkpoint=no_checkpoint,
                preloaded_train_data=preloaded_train_data,
                preloaded_test_data=preloaded_test_data
            )

            if not results_path:
                raise FileNotFoundError("No results file path returned")

            if os.path.exists(results_path):
                with open(results_path, 'r') as f:
                    result_data = json.load(f)

                best_metrics = result_data.get('best_test_metrics', {})
                current_mcc = best_metrics.get('best_mcc', -1.0)
                current_f1 = best_metrics.get('best_f1', 0.0)
                current_accuracy = best_metrics.get('best_accuracy', 0.0)
                current_balanced_acc = best_metrics.get('best_balanced_accuracy', 0.0)
                current_precision = best_metrics.get('best_precision', 0.0)
                current_recall = best_metrics.get('best_recall', 0.0)
                feature_sparsity = best_metrics.get('feature_sparsity', 0.0)

                current_metrics = {
                    'best_mcc': current_mcc,
                    'best_f1': current_f1,
                    'best_accuracy': current_accuracy,
                    'best_balanced_accuracy': current_balanced_acc,
                    'best_precision': current_precision,
                    'best_recall': current_recall,
                    'feature_sparsity': feature_sparsity
                }

                logger.info(f"\nExperiment {idx} completed!")
                logger.info(f"  Best MCC: {current_mcc:.4f}")
                logger.info(f"  Best F1: {current_f1:.4f}")

                experiment_result = {
                    'model': model_name,
                    'pooling': pooling,
                    'layer': layer_config,
                    'expansion_factor': expansion_factor,
                    'seed': seed,
                    'class_weights': 'auto' if class_weight_values is None else str(class_weight_values),
                    'alpha': alpha,
                    'beta': beta,
                    'gamma': gamma,
                    'l0_coef': l0_coef,
                    'epochs': epochs,
                    'best_mcc': current_mcc,
                    'best_f1': current_f1,
                    'best_accuracy': current_accuracy,
                    'best_balanced_accuracy': current_balanced_acc,
                    'best_precision': current_precision,
                    'best_recall': current_recall,
                    'feature_sparsity': feature_sparsity,
                    'status': 'success'
                }
                all_results_data['all_results'].append(experiment_result)

                if current_mcc > layer_best_mcc:
                    if (not no_checkpoint and layer_best_checkpoint and
                            layer_best_checkpoint != checkpoint_path):
                        delete_checkpoint_if_exists(layer_best_checkpoint, logger)

                    layer_best_mcc = current_mcc
                    layer_best_checkpoint = checkpoint_path
                    layer_best_config = {
                        'alpha': alpha,
                        'beta': beta,
                        'gamma': gamma,
                        'l0_coef': l0_coef
                    }
                    layer_best_metrics = current_metrics
                    logger.info(f"New layer best MCC: {layer_best_mcc:.4f}")
                else:
                    if not no_checkpoint:
                        delete_checkpoint_if_exists(checkpoint_path, logger)

            else:
                logger.warning(f"Results file not found: {results_path}")
                experiment_result = {
                    'model': model_name,
                    'pooling': pooling,
                    'layer': layer_config,
                    'expansion_factor': expansion_factor,
                    'seed': seed,
                    'class_weights': 'auto' if class_weight_values is None else str(class_weight_values),
                    'alpha': alpha,
                    'beta': beta,
                    'gamma': gamma,
                    'l0_coef': l0_coef,
                    'epochs': epochs,
                    'status': 'missing_results'
                }
                all_results_data['all_results'].append(experiment_result)
                if not no_checkpoint:
                    delete_checkpoint_if_exists(checkpoint_path, logger)

        except Exception as e:
            logger.error(f"Experiment {idx} failed: {str(e)}")
            experiment_result = {
                'model': model_name,
                'pooling': pooling,
                'layer': layer_config,
                'expansion_factor': expansion_factor,
                'seed': seed,
                'class_weights': 'auto' if class_weight_values is None else str(class_weight_values),
                'alpha': alpha,
                'beta': beta,
                'gamma': gamma,
                'l0_coef': l0_coef,
                'epochs': epochs,
                'status': 'failed',
                'error': str(e)
            }
            all_results_data['all_results'].append(experiment_result)
            if checkpoint_path and not no_checkpoint:
                delete_checkpoint_if_exists(checkpoint_path, logger)

        save_all_results(all_results_path, all_results_data)

    if layer_best_mcc > global_best_mcc:
        logger.info(f"\nNew global best MCC! {layer_best_mcc:.4f} > {global_best_mcc:.4f}")

        if (not no_checkpoint and global_best_checkpoint and
                global_best_checkpoint != layer_best_checkpoint):
            delete_checkpoint_if_exists(global_best_checkpoint, logger)

        all_results_data['best_checkpoint'] = {
            'model': model_name,
            'pooling': pooling,
            'layer': layer_config,
            'expansion_factor': expansion_factor,
            'seed': seed,
            'class_weights': 'auto' if class_weight_values is None else str(class_weight_values),
            'alpha': layer_best_config['alpha'],
            'beta': layer_best_config['beta'],
            'gamma': layer_best_config['gamma'],
            'l0_coef': layer_best_config['l0_coef'],
            'epochs': epochs,
            'checkpoint_path': layer_best_checkpoint,
            'best_mcc': layer_best_metrics['best_mcc'],
            'best_f1': layer_best_metrics['best_f1'],
            'best_accuracy': layer_best_metrics['best_accuracy'],
            'best_balanced_accuracy': layer_best_metrics['best_balanced_accuracy'],
            'best_precision': layer_best_metrics['best_precision'],
            'best_recall': layer_best_metrics['best_recall'],
            'feature_sparsity': layer_best_metrics['feature_sparsity']
        }
    else:
        logger.info(f"\nLayer best MCC ({layer_best_mcc:.4f}) did not exceed global best ({global_best_mcc:.4f})")
        if layer_best_checkpoint and not no_checkpoint:
            delete_checkpoint_if_exists(layer_best_checkpoint, logger)

    save_all_results(all_results_path, all_results_data)

    logger.info("\n" + "=" * 80)
    logger.info("Hyperparameter search completed!")
    logger.info("=" * 80)
    logger.info(f"Model: {model_name}")
    logger.info(f"Dataset: {dataset}")
    logger.info(f"Layer config: {layer_config}")
    logger.info(f"Total experiments: {total_experiments}")
    logger.info(f"Skipped (already completed): {skipped_count}")
    logger.info(f"Newly run: {new_experiments}")
    logger.info(f"Total successful for this layer: {sum(1 for r in all_results_data['all_results'] if r.get('status') == 'success' and r.get('layer') == layer_config)}")

    if all_results_data['best_checkpoint']:
        best = all_results_data['best_checkpoint']
        logger.info(f"\nCurrent global best config:")
        logger.info(f"  MCC: {best['best_mcc']:.4f}")
        logger.info(f"  Layer: {best['layer']}")
        logger.info(f"  Hyperparams: α={best['alpha']}, β={best['beta']}, γ={best['gamma']}, L0={best['l0_coef']}")
        logger.info(f"  Checkpoint: {best['checkpoint_path']}")

    logger.info(f"\nAggregated results saved: {all_results_path}")
    logger.info("=" * 80)

    return layer_best_checkpoint if layer_best_mcc > global_best_mcc else global_best_checkpoint


def _parse_layers_arg(layers_arg: str, available_layers: Optional[List[int]] = None) -> List[int]:
    text = (layers_arg or "").strip().lower()
    if text == "all":
        if available_layers:
            return sorted(set(available_layers))
        return list(range(32))

    tokens = [t for t in text.replace(" ", "").split(",") if t]
    layers: List[int] = []
    for token in tokens:
        if token.startswith("layer"):
            token = token[5:]
        if "-" in token:
            parts = token.split("-", 1)
            if len(parts) != 2:
                raise ValueError(f"Cannot parse layer range: {token}")
            start_str, end_str = parts
            if start_str.startswith("layer"):
                start_str = start_str[5:]
            if end_str.startswith("layer"):
                end_str = end_str[5:]
            start = int(start_str)
            end = int(end_str)
            if end < start:
                raise ValueError(f"Invalid layer range: {token}")
            layers.extend(range(start, end + 1))
        else:
            layers.append(int(token))

    unique_layers = sorted(set(layers))
    if available_layers:
        missing = [l for l in unique_layers if l not in available_layers]
        if missing:
            raise ValueError(f"Layer indices out of available range: {missing}")
    return unique_layers


def _layer_hint_from_config(dataset: str) -> Optional[List[int]]:
    model_name = os.environ.get('SAE_MODEL_NAME')
    if model_name:
        n_layers = MODEL_NUM_LAYERS.get(model_name)
        if n_layers:
            return list(range(n_layers))

    dataset_cfg = EXPERIMENTS.get(dataset, {})
    n_layers = dataset_cfg.get('n_layers')
    if n_layers:
        return list(range(int(n_layers)))
    return None


def run_layer_scan(
    dataset: str,
    pooling: str,
    layers: str,
    beta_list: list,
    gamma_list: list,
    l0_coef_list: list,
    alpha: float = 1.0,
    data_mode: str = 'auto',
    model_path: str = None,
    device: str = 'cuda',
    expansion_factor: int = 4,
    epochs: int = 10,
    learning_rate: float = 1e-4,
    batch_size: int = 256,
    use_tversky: bool = False,
    tversky_alpha: float = 0.7,
    tversky_beta: float = 0.3,
    class_weight_values: list = None,
    seed: int = 42,
    no_checkpoint: bool = False
):
    logger = logging.getLogger(__name__)

    layers_text = (layers or "").strip().lower()
    layer_hint = _layer_hint_from_config(dataset)
    target_layers = _parse_layers_arg(layers, layer_hint)
    preload_layers = None if layers_text == "all" else target_layers

    logger.info("Preloading train/test data (Load Once, Train Many)")
    preloaded_train = preload_raw_data(dataset, 'train', pooling, preload_layers)
    preloaded_test = preload_raw_data(dataset, 'test', pooling, preload_layers)

    available_train = preloaded_train.get('available_layers', [])
    available_test = preloaded_test.get('available_layers', [])
    available_layers = (
        sorted(set(available_train) & set(available_test))
        if available_train and available_test
        else None
    )

    if available_layers:
        if layers_text == "all":
            target_layers = available_layers
        else:
            missing = [l for l in target_layers if l not in available_layers]
            if missing:
                raise ValueError(f"Layer indices out of available range: {missing}")
    if not target_layers:
        logger.warning("No layers parsed, task finished")
        return

    logger.info(f"Target layer list: {target_layers}")

    for layer_idx in target_layers:
        layer_config = f"layer{layer_idx}"
        logger.info(f"\nStarting layer search: {layer_config}")
        train_layer = get_data_for_layer(preloaded_train, layer_config)
        test_layer = get_data_for_layer(preloaded_test, layer_config)

        run_hyperparam_search_experiment(
            dataset=dataset,
            pooling=pooling,
            layer_config=layer_config,
            beta_list=beta_list,
            gamma_list=gamma_list,
            l0_coef_list=l0_coef_list,
            alpha=alpha,
            data_mode=data_mode,
            model_path=model_path,
            device=device,
            expansion_factor=expansion_factor,
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
            use_tversky=use_tversky,
            tversky_alpha=tversky_alpha,
            tversky_beta=tversky_beta,
            class_weight_values=class_weight_values,
            seed=seed,
            no_checkpoint=no_checkpoint,
            preloaded_train_data=train_layer,
            preloaded_test_data=test_layer
        )

        del train_layer
        del test_layer


def main():
    parser = argparse.ArgumentParser(
        description="Run multitask SAE training experiment - hyperparameter search version (keep best checkpoint only)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Hyperparameter search
  python run_multitask_hyperparam_search.py --dataset bigvul --pooling lasttoken --layers all \\
    --beta_list 0 0.05 0.1 0.2 --gamma_list 0.5 1.0 2.0 3.0 --l0_coef_list 1 5 10
        """
    )

    parser.add_argument('--dataset', type=str, required=True,
                       choices=sorted(EXPERIMENTS.keys()),
                       help='Dataset name')
    parser.add_argument('--pooling', type=str, required=True,
                       choices=POOLING_METHODS,
                       help='Pooling method')
    parser.add_argument('--layers', type=str, required=True,
                       help='Layer list (e.g. "0,1,2", "0-3" or "all")')

    parser.add_argument('--beta_list', type=float, nargs='+', required=True,
                       help='Sparsity loss weight list (e.g. 0 0.05 0.1 0.2)')
    parser.add_argument('--gamma_list', type=float, nargs='+', required=True,
                       help='Classification loss weight list (e.g. 0.5 1.0 2.0 3.0)')
    parser.add_argument('--l0_coef_list', type=float, nargs='+', required=True,
                       help='L0 sparsity coefficient list (e.g. 1 5 10)')

    parser.add_argument('--alpha', type=float, default=1.0,
                       help='Reconstruction loss weight L_recon (fixed, default: 1.0)')

    parser.add_argument('--data_mode', type=str, default='auto',
                       choices=['auto', 'dict_npy', 'array_csv', 'extract', 'npz', 'primevul_format'],
                       help='Data loading mode (default: auto)')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Model path (only needed for extract mode)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (default: cuda)')
    parser.add_argument('--expansion_factor', type=int, default=8, choices=[4, 8, 16],
                       help='SAE expansion factor (default: 8)')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Training epochs (default: 10)')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='Learning rate (default: 1e-4)')
    parser.add_argument('--batch_size', type=int, default=256,
                       help='Batch size (default: 256)')

    parser.add_argument('--use_tversky', action='store_true',
                       help='Use Tversky Loss instead of Cross Entropy')
    parser.add_argument('--tversky_alpha', type=float, default=0.7,
                       help='Tversky Loss alpha - FP penalty weight (default: 0.7)')
    parser.add_argument('--tversky_beta', type=float, default=0.3,
                       help='Tversky Loss beta - FN penalty weight (default: 0.3)')

    parser.add_argument('--class_weights', type=float, nargs=2, default=None,
                       metavar=('NEG_WEIGHT', 'POS_WEIGHT'),
                       help='Preset class weights [negative_weight, positive_weight]')

    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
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

    run_layer_scan(
        dataset=args.dataset,
        pooling=args.pooling,
        layers=args.layers,
        beta_list=args.beta_list,
        gamma_list=args.gamma_list,
        l0_coef_list=args.l0_coef_list,
        alpha=args.alpha,
        data_mode=args.data_mode,
        model_path=args.model_path,
        device=args.device,
        expansion_factor=args.expansion_factor,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        use_tversky=args.use_tversky,
        tversky_alpha=args.tversky_alpha,
        tversky_beta=args.tversky_beta,
        class_weight_values=args.class_weights,
        seed=args.seed,
        no_checkpoint=args.no_checkpoint
    )


if __name__ == "__main__":
    main()
