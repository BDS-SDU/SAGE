import os
from typing import Dict, Any, List, Union

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAGE_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "../../../"))

SAE_MODEL_NAME = os.environ.get('SAE_MODEL_NAME', None)
SAE_RESULT_BASE = os.environ.get('SAE_RESULT_BASE', None)

if SAE_MODEL_NAME and SAE_RESULT_BASE:
    CHECKPOINT_DIR = os.path.join(SAE_RESULT_BASE, SAE_MODEL_NAME, "{dataset}", "checkpoints")
    RESULTS_DIR = os.path.join(SAE_RESULT_BASE, SAE_MODEL_NAME, "{dataset}")
    HIDDEN_STATE_BASE = os.environ.get('SAE_HIDDEN_STATE_BASE', '')
else:
    CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
    RESULTS_DIR = os.path.join(BASE_DIR, "results")
    HIDDEN_STATE_BASE = None

if not SAE_MODEL_NAME:
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


EXPERIMENTS = {
    'primevul': {
        'data_mode': 'primevul_format',
        'train_npy': None,  
        'test_npy': None,
        'val_npy': None,
        'n_samples_train': None,
        'n_samples_test': None,
        'n_layers': 32,
        'hidden_dim': 4096,
    },
    'primevul_paired': {
        'data_mode': 'primevul_format',
        'train_npy': None,
        'test_npy': None,
        'val_npy': None,
        'n_samples_train': None,
        'n_samples_test': None,
        'n_layers': 32,
        'hidden_dim': 4096,
    },
    'bigvul': {
        'data_mode': 'primevul_format',
        'train_npy': None, 
        'test_npy': None,
        'val_npy': None,
        'n_samples_train': None,
        'n_samples_test': None,
        'n_layers': 32,
        'hidden_dim': 4096,
    },
    'preciseBugs': {
        'data_mode': 'primevul_format',
        'train_npy': None,
        'test_npy': None,
        'val_npy': None,
        'n_samples_train': None,
        'n_samples_test': None,
        'n_layers': 32,
        'hidden_dim': 4096,
    }
}

MODEL_HIDDEN_DIMS = {
    'llama3-8b': 4096,
    'mistral-7b': 4096,
    'qwencoder-7b': 3584, 
    'codellama-7b': 4096,
    'CodeLlama-7B': 4096,
    'CodeLlama-13b': 5120,
    'CodeLlama-13B': 5120,
    'CodeLlama-34b': 8192,
    'CodeLlama-34B': 8192,
}

MODEL_NUM_LAYERS = {
    'llama3-8b': 32,
    'mistral-7b': 32,
    'qwencoder-7b': 28,
    'codellama-7b': 32,
    'CodeLlama-7B': 32,
    'CodeLlama-13b': 40,  
    'CodeLlama-13B': 40,
    'CodeLlama-34b': 48,  
    'CodeLlama-34B': 48,
}


def _setup_dataset_paths():
    if not (SAE_MODEL_NAME and HIDDEN_STATE_BASE):
        return

    model_base = os.path.join(HIDDEN_STATE_BASE, SAE_MODEL_NAME, "no_padding")

    model_hidden_dim = MODEL_HIDDEN_DIMS.get(SAE_MODEL_NAME, 4096)

    if 'bigvul' in EXPERIMENTS:
        EXPERIMENTS['bigvul']['train_npy'] = os.path.join(model_base, "bigvul/train_subset_features.npy")
        EXPERIMENTS['bigvul']['test_npy'] = os.path.join(model_base, "bigvul/test_features.npy")
        EXPERIMENTS['bigvul']['val_npy'] = os.path.join(model_base, "bigvul/test_subset_features.npy")
        EXPERIMENTS['bigvul']['hidden_dim'] = model_hidden_dim

    if 'primevul' in EXPERIMENTS:
        EXPERIMENTS['primevul']['train_npy'] = os.path.join(model_base, "primevul/primevul_train_subset_features.npy")
        EXPERIMENTS['primevul']['test_npy'] = os.path.join(model_base, "primevul/primevul_test_features.npy")
        EXPERIMENTS['primevul']['val_npy'] = os.path.join(model_base, "primevul/primevul_test_subset_features.npy")
        EXPERIMENTS['primevul']['hidden_dim'] = model_hidden_dim

    if 'preciseBugs' in EXPERIMENTS:
        EXPERIMENTS['preciseBugs']['train_npy'] = os.path.join(model_base, "preciseBugs/train_features.npy")
        EXPERIMENTS['preciseBugs']['test_npy'] = os.path.join(model_base, "preciseBugs/test_features.npy")
        EXPERIMENTS['preciseBugs']['val_npy'] = os.path.join(model_base, "preciseBugs/test_subset_features.npy")
        EXPERIMENTS['preciseBugs']['hidden_dim'] = model_hidden_dim

_setup_dataset_paths()

LAYER_CONFIGS = {}
MAX_LAYERS = 48
for i in range(MAX_LAYERS):
    LAYER_CONFIGS[f'layer{i}'] = i


LAYER_CONFIGS['all_layers_concat'] = list(range(32))

POOLING_METHODS = ['firsttoken', 'lasttoken', 'meanpool', 'maxpool']


SAE_CONFIG = {
    'expansion_factor': 4,  
    'expansion_factors': [4, 8],  
    'l0_coefficient': 1.0,  
    
    'batch_size': 256,
    'lr_unsupervised': 1e-4,
    'lr_supervised_frozen': 1e-3,  
    'lr_supervised_sae': 1e-5,    
    'lr_supervised_clf': 1e-4,     
    
    'epochs_unsupervised': 10,
    'epochs_supervised_frozen': 5,
    'epochs_supervised_unfrozen': 3,
    

    'weight_decay': 1e-5,
    'l0_coef_supervised': 0.1, 
    

    'use_class_weight': True,  
    'class_weights': {
        'pb_expl_7b': [1.0, 3.93],     
        'bigvul_expl': [1.0, 16.49],   
    },
    
    'optimize_for_f1': True, 
    'early_stopping_metric': 'f1', 
    'early_stopping_patience': 3, 
    
    'save_every_n_epochs': 5,
    'log_every_n_batches': 50,
    'device': 'cuda',
}


JUMPRELU_CONFIG = {
    'init_threshold': 0.0,  
    'bandwidth': 0.1,      
}


def get_d_in(layer_config: str, hidden_dim: int = 4096) -> int:

    if layer_config == 'all_layers_concat':
        return hidden_dim * 32  
    else:
        return hidden_dim  


def get_d_sae(d_in: int, expansion_factor: int = 4) -> int:
    return d_in * expansion_factor


def get_experiment_name(dataset: str, pooling: str, layer_config: str, stage: str = '', expansion_factor: int = 4, seed: int = None, class_weights: list = None, loss_tag: str = None) -> str:
    if SAE_MODEL_NAME:
        name = f"{SAE_MODEL_NAME}_{dataset}_{pooling}_{layer_config}_x{expansion_factor}"
    else:
        name = f"{dataset}_{pooling}_{layer_config}_x{expansion_factor}"

    if seed is not None:
        name += f"_seed{seed}"

    if class_weights is not None:
        cw_str = f"cw{class_weights[0]}_{class_weights[1]}"
        name += f"_{cw_str}"
    else:
        name += "_auto"

    if loss_tag:
        name += f"_{loss_tag}"

    if stage:
        name += f"_{stage}"
    return name


def get_checkpoint_path(dataset: str, pooling: str, layer_config: str, stage: str, expansion_factor: int = 4, seed: int = None, class_weights: list = None, loss_tag: str = None) -> str:
    exp_name = get_experiment_name(dataset, pooling, layer_config, stage, expansion_factor, seed, class_weights, loss_tag)

    if SAE_MODEL_NAME and SAE_RESULT_BASE:
        if stage == 'multitask':
            ckpt_dir_template = os.path.join(SAE_RESULT_BASE, SAE_MODEL_NAME, "{dataset}", "multitask_checkpoints")
            ckpt_dir = ckpt_dir_template.format(dataset=dataset)
        else:
            ckpt_dir = CHECKPOINT_DIR.format(dataset=dataset)
    else:
        ckpt_dir = os.path.join(CHECKPOINT_DIR, dataset)

    os.makedirs(ckpt_dir, exist_ok=True)
    return os.path.join(ckpt_dir, f"{exp_name}.pt")


def get_results_path(dataset: str, pooling: str, layer_config: str, stage: str, expansion_factor: int = 4, seed: int = None, class_weights: list = None, loss_tag: str = None) -> str:
    exp_name = get_experiment_name(dataset, pooling, layer_config, stage, expansion_factor, seed, class_weights, loss_tag)

    if SAE_MODEL_NAME and SAE_RESULT_BASE:
        results_dir = RESULTS_DIR.format(dataset=dataset)
    else:
        results_dir = os.path.join(RESULTS_DIR, dataset)

    os.makedirs(results_dir, exist_ok=True)
    return os.path.join(results_dir, f"{exp_name}.json")


def print_config():
    print("=" * 80)
    print("SAE Training Configuration")
    print("=" * 80)
    print(f"\nDataset configuration:")
    for name, cfg in EXPERIMENTS.items():
        print(f"  {name}:")
        print(f"    Train samples: {cfg.get('n_samples_train', 'Unknown')}")
        print(f"    Test samples: {cfg.get('n_samples_test', 'Unknown')}")
        print(f"    Layers: {cfg.get('n_layers', 32)}")
        print(f"    Hidden dim: {cfg.get('hidden_dim', 4096)}")

    print(f"\nLayer configuration:")
    for name, layers in LAYER_CONFIGS.items():
        if isinstance(layers, list):
            print(f"  {name}: concat {len(layers)} layers")
        else:
            print(f"  {name}: layer {layers}")

    print(f"\nPooling methods: {', '.join(POOLING_METHODS)}")

    print(f"\nSAE hyperparameters:")
    for key, value in SAE_CONFIG.items():
        print(f"  {key}: {value}")
    
    print("=" * 80)


if __name__ == "__main__":
    print_config()
    
    print("\nDimension examples (selected layers):")
    sample_layers = ['layer0', 'layer15', 'layer31', 'all_layers_concat']
    for layer_config in sample_layers:
        if layer_config in LAYER_CONFIGS:
            d_in = get_d_in(layer_config)
            for exp_factor in SAE_CONFIG['expansion_factors']:
                d_sae = get_d_sae(d_in, exp_factor)
                print(f"  {layer_config} (x{exp_factor}): d_in={d_in}, d_sae={d_sae}")
    
    print(f"\nTotal layer configs: {len(LAYER_CONFIGS)}")
    print(f"Expansion factors: {SAE_CONFIG['expansion_factors']}")
    print(f"Experiments per dataset: {len(POOLING_METHODS)} pooling × {len(LAYER_CONFIGS)} layers × {len(SAE_CONFIG['expansion_factors'])} expansions = {len(POOLING_METHODS) * len(LAYER_CONFIGS) * len(SAE_CONFIG['expansion_factors'])}")
