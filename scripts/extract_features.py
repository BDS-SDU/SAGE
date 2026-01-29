import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
from tqdm import tqdm
import torch
from collections import deque

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.model_loader import ModelLoader
from utils.data_loader import DatasetLoader
from utils.feature_extractor import FeatureExtractor

import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

QWEN25_CODER_7B_PATH = "/add/users/shanzy/documents/qwencoder-7b/"


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description="Extract hidden states from LLMs (CodeLlama/Qwen/etc.)")

    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.json",
        help="Path to configuration file"
    )

    parser.add_argument(
        "--model_path",
        type=str,
        help="Path to model (overrides config)"
    )

    parser.add_argument(
        "--model_type",
        type=str,
        choices=["causal_lm", "encoder", "auto"],
        default="auto",
        help="Model type: causal_lm (CodeLlama/GPT), encoder (UniXcoder/CodeBERT), or auto for auto-detection"
    )

    parser.add_argument(
        "--data_path",
        type=str,
        help="Path to dataset (overrides config, for single file)"
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        help="Directory containing train.csv/test.csv (overrides config)"
    )

    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "test", "val", "both", "all"],
        help="Dataset split to process (for data_dir mode)"
    )

    parser.add_argument(
        "--output_path",
        type=str,
        help="Path to save features (overrides config, for single file mode)"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        help="Output directory for features (overrides config, for split mode)"
    )

    parser.add_argument(
        "--extraction_mode",
        type=str,
        choices=["last_token", "mean", "max", "both", "all"],
        default="both",
        help="Extraction mode: last_token, mean, max, both (last_token+mean), or all (last_token+mean+max)"
    )

    parser.add_argument(
        "--layers",
        type=str,
        help="Comma-separated layer indices to extract (e.g., '0,5,10,15,20,25,30')"
    )

    parser.add_argument(
        "--max_samples",
        type=int,
        help="Maximum number of samples to process"
    )

    parser.add_argument(
        "--data_format",
        type=str,
        choices=["jsonl", "json", "txt", "csv"],
        help="Dataset file format (overrides config)"
    )

    parser.add_argument(
        "--text_key",
        type=str,
        help="Key to use for text/code field (overrides config)"
    )

    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        help="Save checkpoint every N samples (overrides config)"
    )

    parser.add_argument(
        "--max_checkpoints",
        type=int,
        help="Keep at most N checkpoints (overrides config)"
    )

    parser.add_argument(
        "--num_shards",
        type=int,
        help="Total number of shards to split the dataset into for parallel processing"
    )

    parser.add_argument(
        "--shard_id",
        type=int,
        help="Zero-based shard index to process when using sharded extraction"
    )

    parser.add_argument(
        "--start_index",
        type=int,
        help="Start index (inclusive) for partial dataset processing"
    )

    parser.add_argument(
        "--end_index",
        type=int,
        help="End index (exclusive) for partial dataset processing"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for processing"
    )

    parser.add_argument(
        "--max_length",
        type=int,
        default=4096,
        help="Maximum sequence length"
    )

    parser.add_argument(
        "--prompt_template",
        type=str,
        help="Prompt template to wrap input text (e.g., 'Does this code contain any security vulnerabilities? Answer with yes or no.\\n\\nCode:\\n{code}\\n\\nAnswer:')"
    )

    parser.add_argument(
        "--use_qwen25_coder",
        action="store_true",
        help=f"Use local Qwen2.5-Coder-7B model preset at {QWEN25_CODER_7B_PATH}"
    )

    parser.add_argument(
        "--load_in_8bit",
        action="store_true",
        help="Load model in 8-bit quantization to reduce memory usage (requires bitsandbytes)"
    )

    parser.add_argument(
        "--load_in_4bit",
        action="store_true",
        help="Load model in 4-bit quantization to maximize memory savings (requires bitsandbytes)"
    )

    args = parser.parse_args()

    config = {}
    if os.path.exists(args.config):
        config = load_config(args.config)
        logger.info(f"Loaded config from {args.config}")
    else:
        logger.warning(f"Config file not found: {args.config}")

    provided_data_path = args.data_path is not None
    provided_data_dir = args.data_dir is not None

    model_path = args.model_path or config.get("model_path")
    model_type = args.model_type if args.model_type != "auto" else config.get("model_type")
    data_path = args.data_path or config.get("data_path")
    data_dir = args.data_dir or config.get("data_dir")
    split = args.split or config.get("split")
    output_path = args.output_path or config.get("output_path")
    output_dir = args.output_dir or config.get("output_dir")
    extraction_mode = args.extraction_mode or config.get("extraction_mode", "both")
    max_samples = args.max_samples or config.get("max_samples")
    batch_size = args.batch_size or config.get("batch_size", 8)
    max_length = args.max_length or config.get("max_length", 512)
    data_format = args.data_format or config.get("data_format", "jsonl")
    text_key = args.text_key or config.get("text_key")
    prompt_template = args.prompt_template or config.get("prompt_template")
    checkpoint_interval = (
        config.get("checkpoint_interval", 0)
        if args.checkpoint_interval is None
        else args.checkpoint_interval
    )
    max_checkpoints = (
        config.get("max_checkpoints", 1)
        if args.max_checkpoints is None
        else args.max_checkpoints
    )
    num_shards = args.num_shards or config.get("num_shards")
    shard_id = args.shard_id if args.shard_id is not None else config.get("shard_id")
    start_index_override = args.start_index if args.start_index is not None else config.get("start_index")
    end_index_override = args.end_index if args.end_index is not None else config.get("end_index")

    if args.use_qwen25_coder:
        model_path = QWEN25_CODER_7B_PATH
        model_type = "causal_lm"
        logger.info(f"Using Qwen2.5-Coder-7B preset at {QWEN25_CODER_7B_PATH}")
    elif not model_path and os.path.exists(QWEN25_CODER_7B_PATH):
        model_path = QWEN25_CODER_7B_PATH
        model_type = model_type or "causal_lm"
        logger.info(f"No model_path provided; defaulting to local Qwen2.5-Coder-7B at {QWEN25_CODER_7B_PATH}")

    if shard_id is not None:
        if num_shards is None or num_shards <= 0:
            logger.error("num_shards must be a positive integer when shard_id is provided")
            sys.exit(1)
        if shard_id < 0 or shard_id >= num_shards:
            logger.error(f"shard_id must be in [0, {num_shards - 1}]")
            sys.exit(1)
    elif num_shards:
        logger.error("num_shards provided without shard_id; both are required for sharded processing")
        sys.exit(1)

    if args.layers:
        layer_indices = [int(x.strip()) for x in args.layers.split(",")]
    else:
        layer_indices = config.get("layer_indices")

    if not model_path:
        logger.error("model_path is required (via --model_path or config)")
        sys.exit(1)

    if not data_path and not data_dir:
        logger.error("Either data_path or data_dir is required (via args or config)")
        sys.exit(1)

    if data_path and data_dir:
        if provided_data_path and not provided_data_dir:
            logger.info("data_path provided via CLI; ignoring data_dir from config")
            data_dir = None
        elif provided_data_dir and not provided_data_path:
            logger.info("data_dir provided via CLI; ignoring data_path from config")
            data_path = None
        else:
            logger.error("Cannot specify both data_path and data_dir. Choose one mode.")
            sys.exit(1)

    if data_path and not output_path:
        output_path = "outputs/features.npy"

    if data_dir and not output_dir:
        output_dir = "outputs/features"

    logger.info("=" * 80)
    logger.info("SAGE - Hidden State Extraction")
    logger.info("=" * 80)
    logger.info(f"Model path: {model_path}")
    logger.info(f"Model type: {model_type if model_type else 'auto-detect'}")
    if args.load_in_8bit:
        logger.info("Quantization: 8-bit")
    elif args.load_in_4bit:
        logger.info("Quantization: 4-bit")
    else:
        logger.info("Quantization: None (fp16/fp32)")
    if data_path:
        logger.info(f"Data path: {data_path}")
        logger.info(f"Output path: {output_path}")
    else:
        logger.info(f"Data dir: {data_dir}")
        logger.info(f"Split: {split}")
        logger.info(f"Output dir: {output_dir}")
    logger.info(f"Data format: {data_format}")
    logger.info(f"Text key: {text_key}")
    logger.info(f"Extraction mode: {extraction_mode}")
    logger.info(f"Layer indices: {layer_indices}")
    logger.info(f"Max samples: {max_samples}")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Max length: {max_length}")
    if prompt_template:
        logger.info(f"Prompt template: {prompt_template[:100]}...")
    if checkpoint_interval and max_checkpoints:
        logger.info(f"Checkpointing enabled: every {checkpoint_interval} samples, keep last {max_checkpoints}")
    else:
        logger.info("Checkpointing disabled")
    if num_shards:
        logger.info(f"Sharded processing enabled: shard_id={shard_id}, num_shards={num_shards}")
    if start_index_override is not None or end_index_override is not None:
        logger.info(f"Processing subset override: start_index={start_index_override}, end_index={end_index_override}")
    logger.info("=" * 80)

    logger.info("\n[Step 1/4] Loading model...")
    model_loader = ModelLoader(
        model_path,
        model_type=model_type,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit
    )
    model, tokenizer = model_loader.load()
    model_info = model_loader.get_model_info()
    logger.info(f"Model info: {model_info}")

    logger.info("\n[Step 2/4] Creating feature extractor...")
    feature_extractor = FeatureExtractor(
        model=model,
        tokenizer=tokenizer,
        layer_indices=layer_indices,
        extraction_mode=extraction_mode,
        prompt_template=prompt_template,
        model_type=model_loader.model_type
    )
    feature_info = feature_extractor.get_feature_info()
    logger.info(f"Feature info: {feature_info}")

    if data_path:
        process_single_file(
            data_path=data_path,
            output_path=output_path,
            feature_extractor=feature_extractor,
            data_format=data_format,
            text_key=text_key,
            max_samples=max_samples,
            max_length=max_length,
            batch_size=batch_size,
            feature_info=feature_info,
            checkpoint_interval=checkpoint_interval,
            max_checkpoints=max_checkpoints,
            shard_id=shard_id,
            num_shards=num_shards,
            start_index_override=start_index_override,
            end_index_override=end_index_override
        )
    else:
        splits_to_process = []
        if split == "both":
            splits_to_process = ["train", "test"]
        elif split == "all":
            splits_to_process = ["train", "val", "test"]
        else:
            splits_to_process = [split]

        for current_split in splits_to_process:
            logger.info("\n" + "=" * 80)
            logger.info(f"Processing {current_split} split")
            logger.info("=" * 80)

            split_data_path = os.path.join(data_dir, f"{current_split}.csv")
            split_output_path = os.path.join(output_dir, f"{current_split}_features.npy")

            if not os.path.exists(split_data_path):
                logger.error(f"Dataset not found: {split_data_path}")
                continue

            process_single_file(
                data_path=split_data_path,
                output_path=split_output_path,
                feature_extractor=feature_extractor,
                data_format=data_format,  
                text_key=text_key,
                max_samples=max_samples,
                max_length=max_length,
                batch_size=batch_size,
                feature_info=feature_info,
                checkpoint_interval=checkpoint_interval,
                max_checkpoints=max_checkpoints,
                shard_id=shard_id,
                num_shards=num_shards,
                start_index_override=start_index_override,
                end_index_override=end_index_override
            )

    logger.info("\n" + "=" * 80)
    logger.info("All extractions complete!")
    logger.info("=" * 80)


def load_latest_checkpoint(tmp_dir: str):
    if not os.path.exists(tmp_dir):
        return None, None, 0

    checkpoint_files = []
    for file in os.listdir(tmp_dir):
        if file.startswith("features_tmp_") and (file.endswith(".npy") or file.endswith(".npz")):
            try:
                num_str = Path(file).stem.replace("features_tmp_", "")
                num = int(num_str)
                checkpoint_files.append((num, os.path.join(tmp_dir, file)))
            except ValueError:
                continue

    if not checkpoint_files:
        return None, None, 0

    checkpoint_files.sort(key=lambda x: x[0], reverse=True)
    latest_num, latest_file = checkpoint_files[0]

    logger.info(f"Found checkpoint: {latest_file} (processed {latest_num} samples)")

    try:
        checkpoint_raw = np.load(latest_file, allow_pickle=True)
        if isinstance(checkpoint_raw, np.ndarray) and checkpoint_raw.shape == ():
            checkpoint_data = checkpoint_raw.item()
        else:
            checkpoint_data = checkpoint_raw
        return checkpoint_data, latest_file, latest_num
    except Exception as e:
        logger.warning(f"Failed to load checkpoint {latest_file}: {str(e)}")
        return None, None, 0


def extract_features_from_checkpoint(checkpoint_data):
    if isinstance(checkpoint_data, dict):
        all_features = list(checkpoint_data.get("features", []))
        processed_sample_ids = list(checkpoint_data.get("sample_ids", []))
        processed_labels = list(checkpoint_data.get("labels", []))
        processed_metadata = list(checkpoint_data.get("metadata", []))
        return all_features, processed_sample_ids, processed_labels, processed_metadata

    if isinstance(checkpoint_data, np.ndarray) and checkpoint_data.shape == ():
        try:
            checkpoint_dict = checkpoint_data.item()
            if isinstance(checkpoint_dict, dict):
                all_features = list(checkpoint_dict.get("features", []))
                processed_sample_ids = list(checkpoint_dict.get("sample_ids", []))
                processed_labels = list(checkpoint_dict.get("labels", []))
                processed_metadata = list(checkpoint_dict.get("metadata", []))
                return all_features, processed_sample_ids, processed_labels, processed_metadata
        except Exception:
            pass

    all_features = []
    processed_sample_ids = []
    processed_labels = []
    processed_metadata = []

    sample_dict = {}
    for key in checkpoint_data.keys():
        if key.startswith("sample_"):
            parts = key.split("_", 2) 
            if len(parts) >= 3:
                sample_id = parts[1]
                field_name = parts[2]

                if sample_id not in sample_dict:
                    sample_dict[sample_id] = {}

                sample_dict[sample_id][field_name] = checkpoint_data[key]

    for sample_id in sorted(sample_dict.keys(), key=lambda x: int(x) if x.isdigit() else x):
        sample_data = sample_dict[sample_id]

        features = {}
        metadata = {}
        label = -1

        for key, value in sample_data.items():
            if key == "label":
                label = int(value[0]) if len(value) > 0 else -1
            elif key.startswith("meta_"):
                meta_key = key.replace("meta_", "")
                metadata[meta_key] = str(value[0]) if len(value) > 0 else ""
            else:
                features[key] = value

        if features:  
            all_features.append(features)
            processed_sample_ids.append(int(sample_id) if sample_id.isdigit() else sample_id)
            processed_labels.append(label)
            processed_metadata.append(metadata)

    return all_features, processed_sample_ids, processed_labels, processed_metadata


def process_single_file(
    data_path: str,
    output_path: str,
    feature_extractor,
    data_format: str,
    text_key: str,
    max_samples: int,
    max_length: int,
    batch_size: int,
    feature_info: dict,
    checkpoint_interval: int = 0,
    max_checkpoints: int = 1,
    shard_id: int = None,
    num_shards: int = None,
    start_index_override: int = None,
    end_index_override: int = None
):
    logger.info(f"\n[Step 3/4] Loading dataset from {data_path}...")
    dataset_loader = DatasetLoader(data_path, file_format=data_format)
    data = dataset_loader.load()

    if max_samples:
        data = data[:max_samples]
        logger.info(f"Limited to {max_samples} samples")

    total_samples = len(data)

    slice_start = start_index_override if start_index_override is not None else 0
    slice_end = end_index_override if end_index_override is not None else total_samples

    if num_shards:
        if shard_id is None:
            raise ValueError("shard_id must be provided when num_shards is set")
        slice_start = (total_samples * shard_id) // num_shards
        slice_end = (total_samples * (shard_id + 1)) // num_shards
        logger.info(f"Sharded processing: shard {shard_id}/{num_shards - 1} -> [{slice_start}, {slice_end})")

    slice_start = max(0, min(slice_start, total_samples))
    slice_end = max(slice_start, min(slice_end, total_samples))

    if slice_start != 0 or slice_end != total_samples:
        logger.info(f"Processing subset of data: [{slice_start}, {slice_end}) (total {total_samples})")

    data = data[slice_start:slice_end]

    processing_info = {
        "data_path": data_path,
        "output_path": output_path,
        "start_index": slice_start,
        "end_index": slice_end,
        "total_samples_before_slice": total_samples,
        "samples_in_slice": len(data),
        "num_shards": num_shards,
        "shard_id": shard_id,
        "max_length": max_length,
        "batch_size": batch_size,
    }

    logger.info(f"Loaded {len(data)} samples for this run")

    logger.info("\n[Step 4/4] Extracting features...")

    texts = []
    labels = []
    sample_ids = []
    metadata = []

    for idx, sample in enumerate(data):
        text = dataset_loader.get_text_field(sample, text_key)
        texts.append(text)
        labels.append(sample.get("target", -1))
        sample_ids.append(sample.get("id", idx))

        meta = {
            "data_name": sample.get("data_name", ""),
        }
        metadata.append(meta)

    if any(label != -1 for label in labels):
        positive_count = sum(1 for l in labels if l == 1)
        negative_count = sum(1 for l in labels if l == 0)
        logger.info(f"Label distribution: {positive_count} positives, {negative_count} negatives")

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        logger.info(f"Output directory created/verified: {out_dir}")

    tmp_base = out_dir if out_dir else "."
    tmp_dir_name = "tmp"
    if shard_id is not None:
        tmp_dir_name = f"tmp_shard{shard_id}"
    elif start_index_override is not None or end_index_override is not None:
        tmp_dir_name = "tmp_partial"
    tmp_dir = os.path.join(tmp_base, tmp_dir_name)
    os.makedirs(tmp_dir, exist_ok=True)
    logger.info(f"Temporary directory created: {tmp_dir}")

    checkpoint_data, checkpoint_file, start_index = load_latest_checkpoint(tmp_dir)

    all_features = []
    processed_sample_ids = []
    processed_labels = []
    processed_metadata = []
    skipped_indices = []
    checkpoint_interval = max(0, int(checkpoint_interval))
    max_checkpoints = max(0, int(max_checkpoints))
    checkpoint_enabled = checkpoint_interval > 0 and max_checkpoints != 0
    checkpoint_files = deque()

    if checkpoint_data is not None:
        logger.info("=" * 80)
        logger.info(f"Resuming from checkpoint: {checkpoint_file}")
        logger.info(f"Already processed: {start_index} samples")
        logger.info(f"Remaining: {len(texts) - start_index} samples")
        logger.info("=" * 80)

        all_features, processed_sample_ids, processed_labels, processed_metadata = \
            extract_features_from_checkpoint(checkpoint_data)

        logger.info(f"Loaded {len(all_features)} features from checkpoint")

        checkpoint_files.append(checkpoint_file)
    else:
        start_index = 0
        logger.info("No checkpoint found, starting from scratch")

    logger.info("Extracting features with progress bar...")
    with tqdm(total=len(texts), desc="Processing samples", unit="sample", initial=start_index) as pbar:
        for i in range(start_index, len(texts), batch_size):
            batch_end = min(i + batch_size, len(texts))
            batch_texts = texts[i:batch_end]
            batch_indices = range(i, batch_end)

            for j, (text, idx) in enumerate(zip(batch_texts, batch_indices)):
                global_idx = i + j
                try:
                    features = feature_extractor.extract_from_text(text, max_length)
                    all_features.append(features)
                    processed_sample_ids.append(sample_ids[idx])
                    processed_labels.append(labels[idx])
                    processed_metadata.append(metadata[idx])

                    if checkpoint_enabled and (global_idx + 1) % checkpoint_interval == 0:
                        tmp_file = os.path.join(tmp_dir, f"features_tmp_{global_idx + 1}.npy")
                        save_features_to_file(
                            all_features,
                            tmp_file,
                            processed_sample_ids,
                            processed_labels,
                            processed_metadata,
                            processing_info
                        )
                        checkpoint_files.append(tmp_file)
                        while len(checkpoint_files) > max_checkpoints:
                            old_file = checkpoint_files.popleft()
                            try:
                                os.remove(old_file)
                                logger.info(f"Removed old checkpoint {old_file}")
                            except FileNotFoundError:
                                logger.warning(f"Old checkpoint already removed: {old_file}")
                            except Exception as exc:
                                logger.warning(f"Failed to remove old checkpoint {old_file}: {exc}")
                        logger.info(f"Saved checkpoint to {tmp_file} (kept last {max_checkpoints})")

                except RuntimeError as e:
                    logger.info(str(e))
                    if "out of memory" in str(e).lower():
                        logger.warning(f"OOM error at sample {idx} (text length: {len(text)}). Skipping...")
                        skipped_indices.append(idx)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    else:
                        logger.error(f"RuntimeError at sample {idx}: {str(e)}. Skipping...")
                        skipped_indices.append(idx)
                except Exception as e:
                    logger.error(f"Error processing sample {idx}: {str(e)}. Skipping...")
                    skipped_indices.append(idx)

                pbar.update(1)

    logger.info(f"\nSaving final features to {output_path}...")

    save_features_to_file(
        all_features,
        output_path,
        processed_sample_ids,
        processed_labels,
        processed_metadata,
        processing_info
    )

    logger.info("=" * 80)
    logger.info("Extraction complete!")
    logger.info(f"Features saved to: {output_path}")
    logger.info(f"Total samples processed: {len(all_features)}")
    logger.info(f"Total samples skipped: {len(skipped_indices)}")
    if skipped_indices:
        logger.info(f"Skipped sample indices: {skipped_indices[:10]}{'...' if len(skipped_indices) > 10 else ''}")
    logger.info(f"Features per sample: {feature_info['features_per_sample']}")
    logger.info("=" * 80)

    logger.info("Cleaning up temporary files...")
    try:
        import shutil
        shutil.rmtree(tmp_dir)
        logger.info("Temporary files cleaned up successfully")
    except Exception as e:
        logger.warning(f"Failed to clean up temporary directory: {str(e)}")


def save_features_to_file(
    features: list,
    output_path: str,
    sample_ids: list,
    labels: list,
    metadata: list,
    processing_info: dict = None
):
    if output_path.endswith('.npy'):
        payload = {
            "features": features,
            "sample_ids": sample_ids,
            "labels": labels,
            "metadata": metadata,
        }
        if processing_info is not None:
            payload["processing_info"] = processing_info
        np.save(output_path, payload, allow_pickle=True)

    elif output_path.endswith('.pt'):
        save_dict = {}

        for idx, feat_dict in enumerate(features):
            sample_id = sample_ids[idx] if sample_ids else idx

            for key, value in feat_dict.items():
                save_dict[f"sample_{sample_id}_{key}"] = torch.from_numpy(value)

            if labels is not None and idx < len(labels):
                save_dict[f"sample_{sample_id}_label"] = torch.tensor([labels[idx]])

            if metadata is not None and idx < len(metadata):
                save_dict[f"sample_{sample_id}_metadata"] = metadata[idx]

        if processing_info is not None:
            save_dict["processing_info"] = processing_info

        torch.save(save_dict, output_path)

    else:
        raise ValueError("output_path must end with .npy or .pt")


if __name__ == "__main__":
    main()
