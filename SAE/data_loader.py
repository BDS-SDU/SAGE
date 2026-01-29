import os
import fcntl
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple, Optional, List, Union, Any
import logging
from contextlib import contextmanager

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
    logging.warning("pandas not installed, CSV loading mode unavailable")

from config import EXPERIMENTS, LAYER_CONFIGS, get_d_in

logger = logging.getLogger(__name__)


class ActivationDataset(Dataset):
    def __init__(self, activations: np.ndarray, labels: np.ndarray):
        self.activations = torch.from_numpy(activations).float()
        self.labels = torch.from_numpy(labels).long()
        
        assert len(self.activations) == len(self.labels), \
            f"Activations and labels count mismatch: {len(self.activations)} vs {len(self.labels)}"
    
    def __len__(self):
        return len(self.activations)
    
    def __getitem__(self, idx):
        return self.activations[idx], self.labels[idx]


def extract_layers(hidden_states: np.ndarray, layer_config: str) -> np.ndarray:
    layers = LAYER_CONFIGS[layer_config]
    
    if isinstance(layers, int):
        return hidden_states[:, layers, :] 
    elif isinstance(layers, list):
        selected = hidden_states[:, layers, :] 
        n_samples = selected.shape[0]
        return selected.reshape(n_samples, -1)
    else:
        raise ValueError(f"Unsupported layer config type: {type(layers)}")


def _pooling_to_npz_feature(pooling: str) -> str:
    if pooling == 'lasttoken':
        return 'last_token'
    if pooling == 'meanpool':
        return 'mean'
    if pooling == 'maxpool':
        return 'max'
    raise ValueError(f"NPZ mode only supports lasttoken, meanpool or maxpool, got: {pooling}")


def _sorted_sample_ids(sample_ids: List[Union[str, int]]) -> List[str]:
    def _key(val):
        s = str(val)
        return int(s) if s.isdigit() else s

    return [str(x) for x in sorted(sample_ids, key=_key)]


def _pooling_to_primevul_suffix(pooling: str) -> str:
    if pooling == 'lasttoken':
        return 'last_token'
    if pooling == 'meanpool':
        return 'mean'
    if pooling == 'maxpool':
        return 'max'
    raise ValueError(f"Unsupported pooling method: {pooling}")


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "y", "on")


def _primevul_cache_dir(npy_path: str, pooling: str) -> str:
    dataset_name = os.path.basename(os.path.dirname(npy_path))
    file_key = os.path.splitext(os.path.basename(npy_path))[0]
    base_dir = os.environ.get("SAE_LAYER_CACHE_DIR")
    if base_dir:
        return os.path.join(base_dir, dataset_name, pooling, file_key)
    return os.path.join(os.path.dirname(npy_path), "layer_cache", pooling, file_key)


def _primevul_cache_paths(cache_dir: str, layer_idx: int) -> Tuple[str, str, str]:
    layer_path = os.path.join(cache_dir, f"layer{layer_idx}.npy")
    labels_path = os.path.join(cache_dir, "labels.npy")
    shuffle_path = os.path.join(cache_dir, "shuffle_idx.npy")
    return layer_path, labels_path, shuffle_path


def _atomic_save_npy(path: str, array: np.ndarray) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "wb") as f:
        np.save(f, array)
    os.replace(tmp_path, path)


@contextmanager
def _file_lock(lock_path: str):
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def _filter_hidden_states(
    hidden_states: np.ndarray,
    target_layers: Optional[List[int]]
) -> Tuple[np.ndarray, Optional[List[int]]]:
    if not target_layers:
        return hidden_states, None

    target_layers_sorted = sorted(set(target_layers))
    missing = [l for l in target_layers_sorted if l < 0 or l >= hidden_states.shape[1]]
    if missing:
        raise ValueError(f"Missing layer indices in hidden_states: {missing}")

    return hidden_states[:, target_layers_sorted, :], target_layers_sorted


def _primevul_features_to_soa(
    features_list: List[Dict[str, Any]],
    suffix: str,
    allowed_layers: Optional[List[int]] = None
) -> Dict[int, np.ndarray]:
    if not features_list:
        return {}

    allowed_set = set(allowed_layers) if allowed_layers is not None else None
    sample0 = features_list[0]
    layer_keys: List[Tuple[int, str]] = []
    for key in sample0.keys():
        if not key.startswith("layer_") or not key.endswith(f"_{suffix}"):
            continue
        parts = key.split("_")
        if len(parts) < 3:
            continue
        if not parts[1].isdigit():
            continue
        layer_idx = int(parts[1])
        if allowed_set is not None and layer_idx not in allowed_set:
            continue
        layer_keys.append((layer_idx, key))

    layer_keys.sort(key=lambda item: item[0])
    if not layer_keys:
        raise ValueError(f"No layer keys found for pooling={suffix} in PrimeVul features")

    if allowed_set is not None:
        layer_indices = {idx for idx, _ in layer_keys}
        missing = sorted(allowed_set - layer_indices)
        if missing:
            raise ValueError(f"Missing layers in PrimeVul features: {missing}")

    n_samples = len(features_list)
    features_by_layer: Dict[int, np.ndarray] = {}
    for layer_idx, key in layer_keys:
        sample_feat = np.asarray(sample0[key]).reshape(-1)
        features_by_layer[layer_idx] = np.empty(
            (n_samples, sample_feat.shape[0]), dtype=np.float32
        )
        features_by_layer[layer_idx][0] = sample_feat.astype(np.float32, copy=False)

    for idx in range(1, n_samples):
        feat_dict = features_list[idx]
        for layer_idx, key in layer_keys:
            if key not in feat_dict:
                raise ValueError(f"Missing key in feature dict: {key}")
            sample_feat = np.asarray(feat_dict[key]).reshape(-1)
            features_by_layer[layer_idx][idx] = sample_feat.astype(np.float32, copy=False)

    return features_by_layer


def _load_primevul_layer_cache(
    npy_path: str,
    pooling: str,
    target_layers: List[int]
) -> Optional[Dict[str, Any]]:
    cache_dir = _primevul_cache_dir(npy_path, pooling)
    labels_path = os.path.join(cache_dir, "labels.npy")
    if not os.path.exists(labels_path):
        return None

    features_by_layer: Dict[int, np.ndarray] = {}
    for layer_idx in target_layers:
        layer_path = os.path.join(cache_dir, f"layer{layer_idx}.npy")
        if not os.path.exists(layer_path):
            return None
        features_by_layer[layer_idx] = np.load(layer_path, mmap_mode='r')

    labels = np.load(labels_path)
    logger.info(f"Using PrimeVul layer cache: {cache_dir}")
    return {
        'mode': 'primevul_format',
        'features_by_layer': features_by_layer,
        'labels': labels,
        'available_layers': sorted(features_by_layer.keys()),
        'pooling': pooling
    }


def _ensure_primevul_layer_cache(
    npy_path: str,
    pooling: str,
    target_layers: List[int]
) -> None:
    cache_dir = _primevul_cache_dir(npy_path, pooling)
    os.makedirs(cache_dir, exist_ok=True)
    lock_path = os.path.join(cache_dir, "build.lock")

    with _file_lock(lock_path):
        layer_paths = {
            layer_idx: os.path.join(cache_dir, f"layer{layer_idx}.npy")
            for layer_idx in target_layers
        }
        labels_path = os.path.join(cache_dir, "labels.npy")
        shuffle_path = os.path.join(cache_dir, "shuffle_idx.npy")

        missing_layers = [layer for layer, path in layer_paths.items() if not os.path.exists(path)]
        labels_exist = os.path.exists(labels_path)
        shuffle_exist = os.path.exists(shuffle_path)

        if not missing_layers and labels_exist and shuffle_exist:
            return

        logger.info(f"Building PrimeVul layer cache: {cache_dir}")

        data = np.load(npy_path, allow_pickle=True).item()
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict format, but got {type(data)}")
        if 'features' not in data or 'labels' not in data:
            raise KeyError(f"No recognizable keys found: {list(data.keys())}")

        features_list = data['features']
        labels = np.asarray(data['labels'], dtype=np.int64)
        n_samples = len(labels)
        if n_samples != len(features_list):
            raise ValueError("features and labels count mismatch")

        perm = None
        if shuffle_exist:
            perm = np.load(shuffle_path)
            if perm.shape[0] != n_samples:
                perm = None
                shuffle_exist = False

        if not shuffle_exist:
            perm = np.arange(n_samples)
            np.random.shuffle(perm)
            _atomic_save_npy(shuffle_path, perm)
            labels_exist = False
            missing_layers = list(target_layers)

        if not labels_exist:
            labels_shuffled = labels[perm]
            _atomic_save_npy(labels_path, labels_shuffled)

        suffix = _pooling_to_primevul_suffix(pooling)
        for layer_idx in missing_layers:
            layer_path = layer_paths[layer_idx]
            
            first_idx = perm[0]
            first_feat = np.asarray(features_list[first_idx][f'layer_{layer_idx}_{suffix}']).reshape(-1)
            hidden_dim = first_feat.shape[0]
            
            activations = np.empty((n_samples, hidden_dim), dtype=np.float32)

            for dest_idx in range(n_samples):
                src_idx = perm[dest_idx]
                
                feat_dict = features_list[src_idx]
                key = f'layer_{layer_idx}_{suffix}'
                
                if key not in feat_dict:
                    raise ValueError(f"Missing key in feature dict: {key}")
                
                feat = np.asarray(feat_dict[key]).reshape(-1)
                
                activations[dest_idx] = feat.astype(np.float32, copy=False)

            _atomic_save_npy(layer_path, activations)


def load_from_npz(npz_path: str, pooling: str, layer_config: str) -> Dict[str, np.ndarray]:
    feature_suffix = _pooling_to_npz_feature(pooling)
    logger.info(f"Loading data from NPZ: {npz_path} (pooling={pooling}, layer_config={layer_config})")

    with np.load(npz_path) as data:
        sample_ids = set()
        for key in data.files:
            if key.startswith('sample_') and key.endswith('_label'):
                parts = key.split('_')
                if len(parts) >= 3:
                    sample_ids.add(parts[1])

        sample_ids = _sorted_sample_ids(list(sample_ids))
        if not sample_ids:
            raise ValueError(f"No sample labels found in {npz_path}")

        layers = LAYER_CONFIGS[layer_config]
        activations: List[np.ndarray] = []
        labels: List[int] = []

        for sid in sample_ids:
            label_key = f"sample_{sid}_label"
            if label_key not in data:
                raise ValueError(f"Missing label key: {label_key}")

            label_arr = np.array(data[label_key]).reshape(-1)
            label_val = int(label_arr[0]) if label_arr.size > 0 else -1

            if isinstance(layers, int):
                feat_key = f"sample_{sid}_layer_{layers}_{feature_suffix}"
                if feat_key not in data:
                    raise ValueError(f"Missing feature key: {feat_key}")
                feat = np.array(data[feat_key])
                sample_feat = feat.reshape(-1) if feat.ndim > 1 else feat
            elif isinstance(layers, list):
                feat_list = []
                for layer_idx in layers:
                    feat_key = f"sample_{sid}_layer_{layer_idx}_{feature_suffix}"
                    if feat_key not in data:
                        raise ValueError(f"Missing feature key: {feat_key}")
                    feat = np.array(data[feat_key])
                    feat_list.append(feat.reshape(-1) if feat.ndim > 1 else feat)
                sample_feat = np.concatenate(feat_list, axis=-1)
            else:
                raise ValueError(f"Unsupported layer config type: {type(layers)}")

            activations.append(sample_feat.astype(np.float32, copy=False))
            labels.append(label_val)

    activations = np.stack(activations, axis=0)
    labels = np.array(labels, dtype=np.int64)

    logger.info(f"  Loading complete: activations shape={activations.shape}, labels shape={labels.shape}")
    return {
        'activations': activations,
        'labels': labels
    }


def load_primevul_format(
    npy_path: str,
    pooling: str,
    layer_config: str,
    preloaded_data: Optional[Dict[str, Any]] = None
) -> Dict[str, np.ndarray]:
    logger.info(f"Loading data from primevul format npy: {npy_path}")

    layers = LAYER_CONFIGS[layer_config]
    if preloaded_data is None and _env_flag("SAE_LAYER_CACHE", False):
        if isinstance(layers, int):
            target_layers = [layers]
        elif isinstance(layers, list):
            target_layers = list(layers)
        else:
            raise ValueError(f"Unsupported layer config type: {type(layers)}")

        cached = _load_primevul_layer_cache(npy_path, pooling, target_layers)
        if cached is None:
            _ensure_primevul_layer_cache(npy_path, pooling, target_layers)
            cached = _load_primevul_layer_cache(npy_path, pooling, target_layers)
        if cached is None:
            raise RuntimeError("PrimeVul layer cache loading failed, please check cache directory permissions or disk space")

        features_by_layer = cached['features_by_layer']
        labels = np.asarray(cached['labels'], dtype=np.int64)
        if isinstance(layers, int):
            activations = features_by_layer[layers]
        else:
            activations = np.concatenate(
                [features_by_layer[layer_idx] for layer_idx in layers],
                axis=-1
            )
        return {
            'activations': activations.astype(np.float32, copy=False),
            'labels': labels
        }

    if preloaded_data is None:
        data = np.load(npy_path, allow_pickle=True).item()
    else:
        data = preloaded_data

    if not isinstance(data, dict):
        raise ValueError(f"Expected dict format, but got {type(data)}")

    features_list = data['features']
    labels = np.array(data['labels'], dtype=np.int64)

    logger.info(f"  Number of samples: {len(features_list)}")
    logger.info(f"  Number of labels: {len(labels)}")

    suffix = _pooling_to_primevul_suffix(pooling)

    activations = []
    for feat_dict in features_list:
        if isinstance(layers, int):
            key = f'layer_{layers}_{suffix}'
            if key not in feat_dict:
                raise ValueError(f"Missing key in feature dict: {key}")
            sample_feat = feat_dict[key]
        elif isinstance(layers, list):
            feat_list = []
            for layer_idx in layers:
                key = f'layer_{layer_idx}_{suffix}'
                if key not in feat_dict:
                    raise ValueError(f"Missing key in feature dict: {key}")
                feat_list.append(feat_dict[key])
            sample_feat = np.concatenate(feat_list, axis=-1)
        else:
            raise ValueError(f"Unsupported layer config type: {type(layers)}")

        activations.append(sample_feat.astype(np.float32, copy=False))

    activations = np.stack(activations, axis=0)

    indices = np.arange(len(activations))
    np.random.shuffle(indices)
    activations = activations[indices]
    labels = labels[indices]
    logger.info(f"  ✓ Data shuffled (to avoid class clustering issues)")

    logger.info(f"  Loading complete: activations shape={activations.shape}, labels shape={labels.shape}")
    return {
        'activations': activations,
        'labels': labels
    }


def preload_raw_data(
    dataset_name: str,
    split: str,
    pooling: str,
    target_layers: Optional[List[int]] = None
) -> Dict[str, Any]:
    if dataset_name not in EXPERIMENTS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    config = EXPERIMENTS[dataset_name]
    data_mode = config.get('data_mode', 'dict_npy')

    if data_mode == 'auto':
        data_mode = config.get('data_mode', 'dict_npy')
        if dataset_name == 'bigvul_expl':
            dict_path_key = f'{split}_npy_dict'
            if dict_path_key in config:
                dict_path = config[dict_path_key].format(pooling=pooling)
                if os.path.exists(dict_path):
                    data_mode = 'dict_npy'
                    logger.info(f"Auto-detected dict npy format: {dict_path}")
                else:
                    data_mode = 'array_csv'
                    logger.info("Using array+CSV mode")

    logger.info(
        f"Preloading data: dataset={dataset_name}, split={split}, pooling={pooling}, mode={data_mode}"
    )

    if data_mode == 'dict_npy':
        npy_key = f'{split}_npy' if f'{split}_npy' in config else f'{split}_npy_dict'
        npy_path = config[npy_key].format(pooling=pooling)
        logger.info(f"npy_path: {npy_path}")
        data = np.load(npy_path, allow_pickle=True)
        if isinstance(data, np.ndarray) and data.dtype == object and data.shape == ():
            data = data.item()
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict format, but got {type(data)}")
        if 'hidden_states' in data:
            hidden_states = data['hidden_states']
            labels = np.asarray(data['labels'], dtype=np.int64)
            hidden_states, layer_index_map = _filter_hidden_states(hidden_states, target_layers)
            available_layers = (
                list(range(hidden_states.shape[1]))
                if layer_index_map is None
                else layer_index_map
            )
            payload = {
                'mode': 'dict_npy',
                'hidden_states': hidden_states,
                'labels': labels,
                'available_layers': available_layers
            }
            if layer_index_map is not None:
                payload['layer_index_map'] = layer_index_map
            return payload
        if 'features' in data and 'labels' in data:
            logger.info("Detected features/labels structure, using primevul compatible preloading")
            suffix = _pooling_to_primevul_suffix(pooling)
            features_by_layer = _primevul_features_to_soa(
                data['features'],
                suffix,
                target_layers
            )
            labels = np.asarray(data['labels'], dtype=np.int64)
            indices = np.arange(len(labels))
            np.random.shuffle(indices)
            labels = labels[indices]
            for layer_idx in list(features_by_layer.keys()):
                features_by_layer[layer_idx] = features_by_layer[layer_idx][indices]
            logger.info("  ✓ Data shuffled (to avoid class clustering issues)")
            return {
                'mode': 'primevul_format',
                'features_by_layer': features_by_layer,
                'labels': labels,
                'available_layers': sorted(features_by_layer.keys()),
                'pooling': pooling
            }
        raise KeyError(f"No recognizable keys found: {list(data.keys())}")

    if data_mode == 'array_csv':
        if not HAS_PANDAS:
            raise ImportError("pandas is required for CSV loading mode")
        npy_path = config[f'{split}_npy_array'].format(pooling=pooling)
        csv_path = config[f'{split}_csv']
        hidden_states = np.load(npy_path)
        df = pd.read_csv(csv_path)
        labels = df['target'].values.astype(np.int64)
        if hidden_states.shape[0] != len(labels):
            raise ValueError(
                f"Hidden states and labels count mismatch: {hidden_states.shape[0]} vs {len(labels)}"
            )
        hidden_states, layer_index_map = _filter_hidden_states(hidden_states, target_layers)
        available_layers = (
            list(range(hidden_states.shape[1]))
            if layer_index_map is None
            else layer_index_map
        )
        payload = {
            'mode': 'array_csv',
            'hidden_states': hidden_states,
            'labels': labels,
            'available_layers': available_layers
        }
        if layer_index_map is not None:
            payload['layer_index_map'] = layer_index_map
        return payload

    if data_mode == 'extract':
        if not HAS_PANDAS:
            raise ImportError("pandas is required for CSV loading mode")
        csv_path = config.get(f'{split}_csv')
        if not csv_path:
            raise ValueError("Extract mode requires CSV path, but not found in config")
        model_path = config.get('model_path')
        if not model_path:
            raise ValueError("Extract mode requires model_path")
        prompt_template = config.get(
            'prompt_template',
            'Does this code have vulnerability? Answer Yes or No:\n{code}\nAnswer:'
        )

        from extract_hidden_states import extract_hidden_states_from_model

        df = pd.read_csv(csv_path)
        codes = df['processed_func'].tolist() if 'processed_func' in df.columns else df['func'].tolist()
        labels = df['target'].values.astype(np.int64)
        prompts = [prompt_template.format(code=code) for code in codes]

        hidden_states = extract_hidden_states_from_model(
            model_path=model_path,
            texts=prompts,
            pooling=pooling,
            layers=list(range(32)),
        )
        hidden_states, layer_index_map = _filter_hidden_states(hidden_states, target_layers)
        available_layers = (
            list(range(hidden_states.shape[1]))
            if layer_index_map is None
            else layer_index_map
        )
        payload = {
            'mode': 'extract',
            'hidden_states': hidden_states,
            'labels': labels,
            'available_layers': available_layers
        }
        if layer_index_map is not None:
            payload['layer_index_map'] = layer_index_map
        return payload

    if data_mode == 'npz':
        npz_key = f'{split}_npz'
        if npz_key not in config:
            raise ValueError(f"Missing {npz_key} path in config")
        npz_path = config[npz_key]
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"NPZ file not found: {npz_path}")
        feature_suffix = _pooling_to_npz_feature(pooling)
        data = np.load(npz_path)

        sample_ids = set()
        for key in data.files:
            if key.startswith('sample_') and key.endswith('_label'):
                parts = key.split('_')
                if len(parts) >= 3:
                    sample_ids.add(parts[1])
        sample_ids = _sorted_sample_ids(list(sample_ids))
        if not sample_ids:
            raise ValueError(f"No sample labels found in {npz_path}")

        labels = []
        for sid in sample_ids:
            label_key = f"sample_{sid}_label"
            if label_key not in data:
                raise ValueError(f"Missing label key: {label_key}")
            label_arr = np.array(data[label_key]).reshape(-1)
            label_val = int(label_arr[0]) if label_arr.size > 0 else -1
            labels.append(label_val)

        available_layers = set()
        for key in data.files:
            if not key.endswith(f"_{feature_suffix}"):
                continue
            if "_layer_" not in key:
                continue
            parts = key.split("_")
            if "layer" in parts:
                try:
                    layer_idx = int(parts[parts.index("layer") + 1])
                    available_layers.add(layer_idx)
                except (ValueError, IndexError):
                    continue

        if target_layers:
            target_set = set(target_layers)
            missing = sorted(target_set - available_layers)
            if missing:
                raise ValueError(f"Missing layers in NPZ features: {missing}")
            available_layers = target_set

        return {
            'mode': 'npz',
            'npz_data': data,
            'sample_ids': sample_ids,
            'labels': np.array(labels, dtype=np.int64),
            'feature_suffix': feature_suffix,
            'available_layers': sorted(available_layers)
        }

    if data_mode == 'primevul_format':
        npy_key = f'{split}_npy'
        if npy_key not in config:
            raise ValueError(f"Missing {npy_key} path in config")
        npy_path = config[npy_key]
        if not os.path.exists(npy_path):
            raise FileNotFoundError(f"NPY file not found: {npy_path}")

        if target_layers and _env_flag("SAE_LAYER_CACHE", False):
            cached = _load_primevul_layer_cache(npy_path, pooling, target_layers)
            if cached is not None:
                return cached
            _ensure_primevul_layer_cache(npy_path, pooling, target_layers)
            cached = _load_primevul_layer_cache(npy_path, pooling, target_layers)
            if cached is None:
                raise RuntimeError("PrimeVul layer cache build failed, please check disk space or cache directory permissions")
            return cached

        data = np.load(npy_path, allow_pickle=True).item()
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict format, but got {type(data)}")
        if 'features' not in data or 'labels' not in data:
            raise KeyError(f"No recognizable keys found: {list(data.keys())}")

        suffix = _pooling_to_primevul_suffix(pooling)
        features_by_layer = _primevul_features_to_soa(
            data['features'],
            suffix,
            target_layers
        )
        labels = np.asarray(data['labels'], dtype=np.int64)

        indices = np.arange(len(labels))
        np.random.shuffle(indices)
        labels = labels[indices]
        for layer_idx in list(features_by_layer.keys()):
            features_by_layer[layer_idx] = features_by_layer[layer_idx][indices]
        logger.info("  ✓ Data shuffled (to avoid class clustering issues)")

        return {
            'mode': 'primevul_format',
            'features_by_layer': features_by_layer,
            'labels': labels,
            'available_layers': sorted(features_by_layer.keys()),
            'pooling': pooling
        }

    raise ValueError(f"Unsupported data mode: {data_mode}")


def get_data_for_layer(preloaded_data: Dict[str, Any], layer_config: str) -> Dict[str, np.ndarray]:
    if preloaded_data is None:
        raise ValueError("preloaded_data cannot be None")

    mode = preloaded_data.get('mode')
    labels = preloaded_data.get('labels')

    if mode in ('dict_npy', 'array_csv', 'extract'):
        hidden_states = preloaded_data['hidden_states']
        layer_index_map = preloaded_data.get('layer_index_map')
        if not layer_index_map:
            activations = extract_layers(hidden_states, layer_config)
            return {
                'activations': activations.astype(np.float32, copy=False),
                'labels': labels
            }

        index_lookup = {layer_idx: idx for idx, layer_idx in enumerate(layer_index_map)}
        layers = LAYER_CONFIGS[layer_config]
        if isinstance(layers, int):
            if layers not in index_lookup:
                raise ValueError(f"Missing layer{layers} in preloaded data")
            activations = hidden_states[:, index_lookup[layers], :]
        elif isinstance(layers, list):
            missing = [layer_idx for layer_idx in layers if layer_idx not in index_lookup]
            if missing:
                raise ValueError(f"Missing layer{missing} in preloaded data")
            selected = hidden_states[:, [index_lookup[layer_idx] for layer_idx in layers], :]
            n_samples = selected.shape[0]
            activations = selected.reshape(n_samples, -1)
        else:
            raise ValueError(f"Unsupported layer config type: {type(layers)}")
        return {
            'activations': activations.astype(np.float32, copy=False),
            'labels': labels
        }

    if mode == 'primevul_format':
        features_by_layer = preloaded_data['features_by_layer']
        layers = LAYER_CONFIGS[layer_config]
        if isinstance(layers, int):
            if layers not in features_by_layer:
                raise ValueError(f"Missing layer{layers} in preloaded data")
            activations = features_by_layer[layers]
        elif isinstance(layers, list):
            for layer_idx in layers:
                if layer_idx not in features_by_layer:
                    raise ValueError(f"Missing layer{layer_idx} in preloaded data")
            activations = np.concatenate(
                [features_by_layer[layer_idx] for layer_idx in layers],
                axis=-1
            )
        else:
            raise ValueError(f"Unsupported layer config type: {type(layers)}")
        return {
            'activations': activations,
            'labels': labels
        }

    if mode == 'npz':
        data = preloaded_data['npz_data']
        sample_ids = preloaded_data['sample_ids']
        feature_suffix = preloaded_data['feature_suffix']
        layers = LAYER_CONFIGS[layer_config]
        activations: List[np.ndarray] = []

        if isinstance(layers, int):
            for sid in sample_ids:
                feat_key = f"sample_{sid}_layer_{layers}_{feature_suffix}"
                if feat_key not in data:
                    raise ValueError(f"Missing feature key: {feat_key}")
                feat = np.array(data[feat_key])
                sample_feat = feat.reshape(-1) if feat.ndim > 1 else feat
                activations.append(sample_feat.astype(np.float32, copy=False))
        elif isinstance(layers, list):
            for sid in sample_ids:
                feat_list = []
                for layer_idx in layers:
                    feat_key = f"sample_{sid}_layer_{layer_idx}_{feature_suffix}"
                    if feat_key not in data:
                        raise ValueError(f"Missing feature key: {feat_key}")
                    feat = np.array(data[feat_key])
                    feat_list.append(feat.reshape(-1) if feat.ndim > 1 else feat)
                activations.append(np.concatenate(feat_list, axis=-1).astype(np.float32, copy=False))
        else:
            raise ValueError(f"Unsupported layer config type: {type(layers)}")

        activations = np.stack(activations, axis=0)
        return {
            'activations': activations,
            'labels': labels
        }

    raise ValueError(f"Unsupported preloaded data mode: {mode}")


def load_dict_npy(npy_path: str, layer_config: str, pooling: Optional[str] = None) -> Dict[str, np.ndarray]:
    logger.info(f"Loading data from dict npy: {npy_path}")

    data = np.load(npy_path, allow_pickle=True)
    
    if isinstance(data, np.ndarray) and data.dtype == object and data.shape == ():
        data = data.item()
    
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict format, but got {type(data)}")
    if 'hidden_states' in data:
        hidden_states = data['hidden_states']
        labels = data['labels']

        logger.info(f"  Hidden states shape: {hidden_states.shape}")
        logger.info(f"  Labels shape: {labels.shape}")

        activations = extract_layers(hidden_states, layer_config)
        logger.info(f"  Extracted activations shape: {activations.shape}")

        return {
            'activations': activations.astype(np.float32),
            'labels': labels.astype(np.int64)
        }

    if 'features' in data and 'labels' in data:
        logger.info("Detected features/labels structure, using primevul compatible parsing")
        if pooling is None:
            raise ValueError("Parsing features format requires pooling parameter")
        return load_primevul_format(npy_path, pooling, layer_config, preloaded_data=data)

    raise KeyError(f"No recognizable keys found: {list(data.keys())}")


def load_array_csv(npy_path: str, csv_path: str, layer_config: str) -> Dict[str, np.ndarray]:

    if not HAS_PANDAS:
        raise ImportError("pandas is required for CSV loading mode")
    
    logger.info(f"Loading data from array npy + CSV:")
    logger.info(f"  npy: {npy_path}")
    logger.info(f"  csv: {csv_path}")

    hidden_states = np.load(npy_path)  
    logger.info(f"  Hidden states shape: {hidden_states.shape}")

    df = pd.read_csv(csv_path)
    labels = df['target'].values.astype(np.int64)
    logger.info(f"  Labels from CSV: {len(labels)} samples")

    if hidden_states.shape[0] != len(labels):
        raise ValueError(
            f"Hidden states and labels count mismatch: {hidden_states.shape[0]} vs {len(labels)}"
        )

    activations = extract_layers(hidden_states, layer_config)
    logger.info(f"  Extracted activations shape: {activations.shape}")
    
    return {
        'activations': activations.astype(np.float32),
        'labels': labels
    }


def load_from_extract(csv_path: str, model_path: str, prompt_template: str,
                     pooling: str, layer_config: str) -> Dict[str, np.ndarray]:

    if not HAS_PANDAS:
        raise ImportError("pandas is required for CSV loading mode")
    
    logger.info(f"Extracting hidden states from CSV in real-time: {csv_path}")
    logger.info(f"  Model: {model_path}")
    logger.info(f"  Pooling: {pooling}")

    from extract_hidden_states import extract_hidden_states_from_model
    
    df = pd.read_csv(csv_path)
    codes = df['processed_func'].tolist() if 'processed_func' in df.columns else df['func'].tolist()
    labels = df['target'].values.astype(np.int64)

    prompts = [prompt_template.format(code=code) for code in codes]
    logger.info(f"  Built {len(prompts)} prompts")

    hidden_states = extract_hidden_states_from_model(
        model_path=model_path,
        texts=prompts,
        pooling=pooling,
        layers=list(range(32)),
    )
    logger.info(f"  Extracted hidden states shape: {hidden_states.shape}")

    activations = extract_layers(hidden_states, layer_config)
    logger.info(f"  Extracted activations shape: {activations.shape}")
    
    return {
        'activations': activations.astype(np.float32),
        'labels': labels
    }


def load_dataset(
    dataset_name: str,
    split: str,
    pooling: str,
    layer_config: str,
    data_mode: str = 'auto',
    model_path: Optional[str] = None
) -> Dict[str, np.ndarray]:

    if dataset_name not in EXPERIMENTS:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    config = EXPERIMENTS[dataset_name]

    if data_mode == 'auto':
        data_mode = config.get('data_mode', 'dict_npy')

        if dataset_name == 'bigvul_expl':
            dict_path_key = f'{split}_npy_dict'
            if dict_path_key in config:
                dict_path = config[dict_path_key].format(pooling=pooling)
                if os.path.exists(dict_path):
                    data_mode = 'dict_npy'
                    logger.info(f"Auto-detected dict npy format: {dict_path}")
                else:
                    data_mode = 'array_csv'
                    logger.info(f"Using array+CSV mode")
        elif data_mode == 'npz':
            logger.info("Using NPZ mode to load features")
    
    logger.info(f"Loading data: dataset={dataset_name}, split={split}, pooling={pooling}, "
                f"layer_config={layer_config}, mode={data_mode}")
    
    if data_mode == 'dict_npy':
        npy_key = f'{split}_npy' if f'{split}_npy' in config else f'{split}_npy_dict'
        npy_path = config[npy_key].format(pooling=pooling)
        logger.info(f"npy_path: {npy_path}")
        return load_dict_npy(npy_path, layer_config, pooling)
    
    elif data_mode == 'array_csv':
        npy_path = config[f'{split}_npy_array'].format(pooling=pooling)
        csv_path = config[f'{split}_csv']
        return load_array_csv(npy_path, csv_path, layer_config)

    elif data_mode == 'extract':
        csv_path = config.get(f'{split}_csv')
        if not csv_path:
            raise ValueError(f"Extract mode requires CSV path, but not found in config")
        
        model_path = model_path or config.get('model_path')
        if not model_path:
            raise ValueError(f"Extract mode requires model_path")
        
        prompt_template = config.get('prompt_template', 
                                     'Does this code have vulnerability? Answer Yes or No:\n{code}\nAnswer:')
        
        return load_from_extract(csv_path, model_path, prompt_template, pooling, layer_config)

    elif data_mode == 'npz':
        npz_key = f'{split}_npz'
        if npz_key not in config:
            raise ValueError(f"Missing {npz_key} path in config")
        npz_path = config[npz_key]
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"NPZ file not found: {npz_path}")
        return load_from_npz(npz_path, pooling, layer_config)

    elif data_mode == 'primevul_format':
        npy_key = f'{split}_npy'
        if npy_key not in config:
            raise ValueError(f"Missing {npy_key} path in config")
        npy_path = config[npy_key]
        if not os.path.exists(npy_path):
            raise FileNotFoundError(f"NPY file not found: {npy_path}")
        return load_primevul_format(npy_path, pooling, layer_config)

    else:
        raise ValueError(f"Unsupported data mode: {data_mode}")


def create_dataloader(
    activations: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0
) -> DataLoader:
    dataset = ActivationDataset(activations, labels)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("Test data loader")
    print("=" * 80)

    try:
        data = load_dataset('pb_expl_7b', 'train', 'lasttoken', 'layer31')
        print(f"\npb_expl_7b train set:")
        print(f"  Activations shape: {data['activations'].shape}")
        print(f"  Labels shape: {data['labels'].shape}")
        print(f"  Label distribution: {np.bincount(data['labels'])}")
    except Exception as e:
        print(f"pb_expl_7b loading failed: {e}")
    try:
        data = load_dataset('bigvul_expl', 'train', 'lasttoken', 'layer31', data_mode='auto')
        print(f"\nbigvul_expl train set:")
        print(f"  Activations shape: {data['activations'].shape}")
        print(f"  Labels shape: {data['labels'].shape}")
    except Exception as e:
        print(f"bigvul_expl loading failed: {e}")
