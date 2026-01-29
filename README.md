# SAGE: Sparse Autoencoder for Code Vulnerability Detection

SAGE (Sparse Autoencoder for Generative models) is a framework for extracting and learning interpretable sparse features from Large Language Models (LLMs) trained on code, with applications in vulnerability detection.

## Overview

SAGE implements a two-stage pipeline:

1. **Hidden State Extraction**: Extract hidden states from code-focused LLMs (e.g., CodeLlama, Qwen) for code samples
2. **Sparse Autoencoder (SAE) Training**: Train multi-task SAEs on the extracted hidden states to learn interpretable sparse features

The learned sparse features can be used for vulnerability detection, code understanding, and interpretability analysis.

## Pipeline Workflow

```
Raw Code Dataset (CSV/JSONL)
    ↓
[Stage 1: Extract Hidden States]
    → scripts/extract_features.py
    → Extracts hidden states from specified model layers
    → Saves features to .npy files
    ↓
Hidden State Features (.npy)
    ↓
[Stage 2: Train Sparse Autoencoder]
    → SAE/run_multitask_experiment.py
    → Trains SAE with multi-task learning
    → Learns sparse representations
    ↓
Trained SAE Model + Sparse Features
    → Used for vulnerability detection
    → Interpretable feature analysis
```

## Installation

### Requirements

- Python >= 3.8
- PyTorch >= 2.0.0
- CUDA-capable GPU (recommended)

### Setup

```bash
# Clone the repository
git clone https://github.com/S2yyyy/SAGE.git
cd SAGE

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

```
torch>=2.0.0
transformers>=4.30.0
numpy>=1.20.0
datasets>=2.0.0
tqdm>=4.60.0
accelerate>=0.20.0
sentencepiece>=0.1.99
protobuf>=3.20.0
```

## Dataset Availability

The SAGE framework relies on high-quality code vulnerability datasets. For the purpose of reproducibility and further research, we provide our processed hidden state features and consolidated datasets via Figshare.

**Access our dataset here:** [SAGE Research Dataset (Private Link for Reviewers)](https://figshare.com/s/39054bdbd847e552dc71)

> [!IMPORTANT]
> During the double-blind review process, the link above provides anonymous access to the data. Upon acceptance, this will be replaced by a permanent DOI link.

The dataset package includes:
- **Processed Hidden States**: Layer-wise extractions from CodeLlama and Qwen models.
- **Labels**: Binary vulnerability labels (0: Safe, 1: Vulnerable).
- **Metadata**: Original source function names and CWE mappings (where available).

## Stage 1: Extract Hidden States

The `scripts/extract_features.py` script extracts hidden states from pre-trained language models.

### Basic Usage

```bash
python scripts/extract_features.py \
    --model_path /path/to/model \
    --data_dir /path/to/dataset \
    --output_dir outputs/hidden_states \
    --split both \
    --layers 0,5,10,15,20,25,30 \
    --extraction_mode both \
    --batch_size 8 \
    --max_length 4096
```

### Command-Line Arguments

#### Model Configuration

- `--model_path`: Path to the pre-trained model (e.g., CodeLlama-7B, Qwen2.5-Coder-7B)
- `--model_type`: Model type - `causal_lm`, `encoder`, or `auto` (auto-detection, default: `auto`)
- `--load_in_8bit`: Enable 8-bit quantization for memory efficiency
- `--load_in_4bit`: Enable 4-bit quantization for memory efficiency

#### Data Configuration

- `--data_dir`: Directory containing dataset files (e.g., `train.csv`, `test.csv`)
- `--data_path`: Path to a single dataset file (alternative to `--data_dir`)
- `--split`: Which split to process - `train`, `test`, `val`, `both` (train+test), or `all` (train+test+val)
- `--data_format`: Data format - `csv`, `jsonl`, `json`, `txt`, or `auto` (default: `auto`)
- `--text_key`: Key name for text field in dataset (default: auto-detected from `text`, `code`, `processed_func`, `content`)
- `--label_key`: Key name for label field (default: auto-detected from `label`, `target`)

#### Feature Extraction Configuration

- `--layers`: Comma-separated layer indices to extract (e.g., `0,5,10,15,20,25,30`)
  - Use specific indices for selected layers
  - Leave empty to extract all layers
- `--extraction_mode`: How to pool hidden states
  - `last_token`: Use the last token's hidden state (for causal LMs)
  - `mean`: Average pooling over all tokens
  - `max`: Max pooling over all tokens
  - `both`: Extract both last_token and mean (default)
  - `all`: Extract last_token, mean, and max
- `--prompt_template`: Optional prompt template for task-specific extraction (e.g., "Does this code contain a vulnerability?")

#### Output Configuration

- `--output_dir`: Directory to save extracted features (for split mode)
- `--output_path`: Path to save features (for single file mode)
- `--output_format`: Output format - `npy` (default) or `pt` (PyTorch)

#### Processing Configuration

- `--batch_size`: Batch size for processing (default: 4)
- `--max_length`: Maximum sequence length in tokens (default: 4096)
- `--max_samples`: Maximum number of samples to process (optional, for debugging)

#### Distributed Processing

- `--num_shards`: Total number of shards for distributed processing
- `--shard_id`: ID of current shard (0-indexed)

### Example Commands

#### Extract from BigVul Dataset (CodeLlama-7B)

```bash
python scripts/extract_features.py \
    --model_path /path/to/codellama-7b \
    --data_dir data/bigvul \
    --output_dir outputs/bigvul_features \
    --split both \
    --layers 0,5,10,15,20,25,30,31 \
    --extraction_mode both \
    --batch_size 8 \
    --max_length 4096 \
```

#### Extract All Layers with 4-bit Quantization

```bash
python scripts/extract_features.py \
    --model_path /path/to/codellama-7b \
    --data_dir data/primevul \
    --output_dir outputs/primevul_all_layers \
    --split train \
    --extraction_mode both \
    --batch_size 4 \
    --max_length 4096 \
    --load_in_4bit
```

#### Distributed Extraction (4 Shards)

Process the dataset in parallel across 4 GPUs or machines:

```bash
# Shard 0 (GPU 0)
CUDA_VISIBLE_DEVICES=0 python scripts/extract_features.py \
    --model_path /path/to/model \
    --data_dir data/dataset \
    --output_dir outputs/features \
    --num_shards 4 --shard_id 0

# Shard 1 (GPU 1)
CUDA_VISIBLE_DEVICES=1 python scripts/extract_features.py \
    --model_path /path/to/model \
    --data_dir data/dataset \
    --output_dir outputs/features \
    --num_shards 4 --shard_id 1

# ... repeat for shard_id 2 and 3
```

#### Extract with Prompt Template

```bash
python scripts/extract_features.py \
    --model_path /path/to/codellama-7b \
    --data_dir data/bigvul \
    --output_dir outputs/bigvul_prompted \
    --split both \
    --layers 15,20,25,30 \
    --extraction_mode last_token \
    --prompt_template "Does this code contain a security vulnerability? Code: " \
    --batch_size 8
```

### Output Format

The script saves features in `.npy` format (NumPy dictionary):

```python
{
    'features': [
        {
            'layer_0_last_token': array([...]),  # shape: (hidden_dim,)
            'layer_0_mean': array([...]),
            'layer_5_last_token': array([...]),
            # ... for each layer and extraction mode
        },
        # ... one dict per sample
    ],
    'sample_ids': [...],           # Original sample IDs
    'labels': [0, 1, 0, ...],      # Binary labels (1=vulnerable, 0=safe)
    'metadata': {
        'data_name': 'bigvul',
        'split': 'train'
    },
    'processing_info': {
        'model_path': '/path/to/model',
        'extraction_mode': 'both',
        'layers': [0, 5, 10, ...],
        'num_samples': 10000
    }
}
```

### Checkpoint and Recovery

The extraction script automatically saves checkpoints:

- Checkpoints saved every `--checkpoint_interval` samples
- Automatic recovery: if interrupted, re-run the same command to resume from last checkpoint
- Old checkpoints are automatically cleaned up (keeps last `--max_checkpoints`)

## Stage 2: Train Sparse Autoencoder

After extracting hidden states, train the SAE using the `SAE/run_multitask_experiment.py` script.

### Configuration

First, set environment variables for paths:

```bash
export SAE_MODEL_NAME="codellama-7b"
export SAE_HIDDEN_STATE_BASE="/path/to/hidden_states"
export SAE_RESULT_BASE="/path/to/results"
```

### Basic Usage

```bash
python SAE/run_multitask_experiment.py \
    --dataset bigvul \
    --pooling lasttoken \
    --layers all \
    --beta_list 0.0 0.1 0.5 \
    --gamma_list 0.5 1.0 2.0 \
    --l0_coef_list 0.5 1.0 2.0 \
    --alpha 1.0 \
    --expansion_factor 8 \
    --epochs 10 \
    --learning_rate 1e-4 \
    --batch_size 256 \
    --seed 42
```

### Command-Line Arguments

#### Dataset Configuration

- `--dataset`: Dataset name - `bigvul`, `preciseBugs`, `primevul`, or `primevul_paired` (required)
- `--pooling`: Pooling method - `firsttoken`, `lasttoken`, `meanpool`, or `maxpool` (required)
- `--layers`: Layer configuration (required)
  - Specific layer: `layer0`, `layer15`, `layer31`
  - All layers concatenated: `all`
- `--data_mode`: Data loading mode - `auto`, `dict_npy`, `array_csv`, `extract`, `npz`, or `primevul_format` (default: `auto`)

#### Model Configuration

- `--model_path`: Path to model for extracting d_in (optional, uses config defaults)
- `--device`: Device to use - `cuda` or `cpu` (default: `cuda`)
- `--expansion_factor`: SAE expansion factor - `4`, `8`, or `16` (default: `8`)
  - Determines SAE hidden dimension: `d_sae = d_in * expansion_factor`

#### Hyperparameter Search

- `--beta_list`: List of beta values (reconstruction loss weight) to search (required)
- `--gamma_list`: List of gamma values (classification loss weight) to search (required)
- `--l0_coef_list`: List of L0 coefficients (sparsity loss weight) to search (required)
- `--alpha`: Alpha value (base reconstruction weight, default: 1.0)

#### Training Configuration

- `--epochs`: Number of training epochs (default: 10)
- `--learning_rate`: Learning rate (default: 1e-4)
- `--batch_size`: Training batch size (default: 256)
- `--seed`: Random seed for reproducibility (default: 42)

#### Loss Function Options

- `--use_tversky`: Use Tversky loss instead of Cross-Entropy for classification
- `--tversky_alpha`: Tversky loss alpha parameter (default: 0.7)
- `--tversky_beta`: Tversky loss beta parameter (default: 0.3)
- `--class_weights`: Class weights for loss function - two values: `NEG_WEIGHT POS_WEIGHT`

#### Other Options

- `--no_checkpoint`: Disable checkpoint saving
- `--log_file`: Path to log file (default: auto-generated)

### Example Training Commands

#### Basic Training with Hyperparameter Search

```bash
python SAE/run_multitask_experiment.py \
    --dataset bigvul \
    --pooling lasttoken \
    --layers all \
    --beta_list 0 0.5 1.0 \
    --gamma_list 0.5 1.0 \
    --l0_coef_list 1.0 2.0 \
    --alpha 1.0 \
    --expansion_factor 8 \
    --epochs 10 \
    --learning_rate 1e-4 \
    --batch_size 256 \
    --seed 42
```

#### Training with Tversky Loss (for Imbalanced Data)

```bash
python SAE/run_multitask_experiment.py \
    --dataset preciseBugs \
    --pooling meanpool \
    --layers layer31 \
    --beta_list 0.1 \
    --gamma_list 1.0 \
    --l0_coef_list 1.0 \
    --alpha 1.0 \
    --expansion_factor 8 \
    --epochs 15 \
    --learning_rate 1e-4 \
    --batch_size 256 \
    --use_tversky \
    --tversky_alpha 0.7 \
    --tversky_beta 0.3 \
    --seed 42
```

#### Training with Custom Class Weights

```bash
python SAE/run_multitask_experiment.py \
    --dataset primevul \
    --pooling lasttoken \
    --layers all \
    --beta_list 0 \
    --gamma_list 0.5 \
    --l0_coef_list 1.0 \
    --alpha 1.0 \
    --expansion_factor 16 \
    --epochs 10 \
    --learning_rate 1e-4 \
    --batch_size 128 \
    --class_weights 1.0 3.0 \
    --seed 42
```

#### Using Shell Script (Recommended)

Create a training script (e.g., `SAE/train.sh`):

```bash
#!/bin/bash

export SAE_MODEL_NAME="codellama-7b"
export SAE_HIDDEN_STATE_BASE="/path/to/hidden_states"
export SAE_RESULT_BASE="/path/to/results"

CUDA_VISIBLE_DEVICES=0 python SAE/run_multitask_experiment.py \
--dataset bigvul \
--pooling lasttoken \
--layers all \
--beta_list 0 \
--gamma_list 0.5 \
--l0_coef_list 1 \
--alpha 1.0 \
--expansion_factor 8 \
--epochs 10 \
--learning_rate 1e-4 \
--batch_size 256 \
--seed 42
```

Run the script:

```bash
bash SAE/train.sh
```

### Multi-Task Loss Function

The SAE is trained with a combined loss:

```
Total Loss = α * Reconstruction Loss + β * L0 Sparsity Loss + γ * Classification Loss

where:
- Reconstruction Loss: MSE between input and reconstructed hidden states
- L0 Sparsity Loss: Encourages sparse activations (few active features)
- Classification Loss: Cross-Entropy or Tversky Loss for vulnerability prediction
```

### Output

Training results are saved to:

```
$SAE_RESULT_BASE/
└── $SAE_MODEL_NAME/
    └── $dataset/
        ├── multitask_all_experiments_results.json  # All experiment results
        └── checkpoints/
            └── best_model_*.pt                      # Best checkpoint per config
```

Each result includes:

- Best MCC, F1, Accuracy, Precision, Recall, Balanced Accuracy
- Feature sparsity metrics
- Training configuration
- Checkpoint path

## Project Structure

```
SAGE/
├── scripts/
│   ├── extract_features.py          # Hidden state extraction (Stage 1)
│   └── [other analysis scripts]
│
├── SAE/
│   ├── run_multitask_experiment.py  # SAE training entry point (Stage 2)
│   ├── gather_train.py              # Training loop implementation
│   ├── config.py                    # Configuration management
│   ├── data_loader.py               # Data loading for SAE training
│   ├── tversky_loss.py              # Loss functions
│   └── train.sh                     # Example training script
│
├── utils/
│   ├── model_loader.py              # LLM model loading
│   ├── data_loader.py               # Dataset loading
│   └── feature_extractor.py         # Hidden state extraction logic
│
├── configs/                         # Example configuration files
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

## Supported Datasets

- **BigVul**: Large-scale vulnerability dataset
- **PreciseBugs**: High-quality bug dataset
- **PrimeVul**: Vulnerability dataset with paired samples
- **Custom**: Any CSV/JSONL dataset with text and binary labels

## Supported Models

- **CodeLlama** (7B, 13B, 34B)
- **Qwen2.5-Coder** (7B, 14B, 32B)
- **DeepSeek-Coder** (6.7B, 33B)
- **StarCoder** (15B)
- Any HuggingFace causal LM or encoder model

## Tips and Best Practices

### Hidden State Extraction

1. **Layer Selection**: Start with layers in the middle-to-upper range (e.g., layers 15-31 for 32-layer models)
2. **Memory Management**: Use `--load_in_4bit` or `--load_in_8bit` for large models
3. **Batch Size**: Reduce if encountering OOM errors
4. **Checkpointing**: Use `--checkpoint_interval 500` for long runs
5. **Distributed Processing**: Use `--num_shards` for very large datasets

### SAE Training

1. **Hyperparameter Search**: Start with broad ranges, then refine
   - Beta (reconstruction): `[0, 0.1, 0.5, 1.0]`
   - Gamma (classification): `[0.5, 1.0, 2.0]`
   - L0 coefficient (sparsity): `[0.5, 1.0, 2.0]`
2. **Expansion Factor**: Use 8x for most cases, 16x for very sparse features
3. **Imbalanced Data**: Use `--use_tversky` or `--class_weights`
4. **Overfitting**: Monitor validation metrics, reduce epochs if needed
5. **Multiple Seeds**: Run with different `--seed` values for robustness

### Performance Optimization

- **GPU Selection**: Set `CUDA_VISIBLE_DEVICES` to use specific GPUs
- **Mixed Precision**: Automatically enabled by PyTorch when available
- **Batch Size**: Increase for better GPU utilization (up to memory limits)
- **Checkpoint Management**: Script automatically keeps only best checkpoints

## Troubleshooting

### Out of Memory (OOM) Errors

- Reduce `--batch_size`
- Use `--load_in_4bit` or `--load_in_8bit`
- Reduce `--max_length`
- Extract fewer layers at once

### Checkpoint Recovery Not Working

- Ensure you run the exact same command
- Check that checkpoint files exist in output directory
- Verify file permissions

### Poor SAE Performance

- Try different layer selections
- Increase `--expansion_factor`
- Adjust hyperparameters (beta, gamma, l0_coef)
- Use `--use_tversky` for imbalanced datasets
- Ensure hidden states were extracted correctly

### Data Loading Errors

- Verify data format matches expected structure
- Check that label column exists and contains 0/1 values
- Ensure text column is not empty
- Try setting `--data_format` and `--text_key` explicitly

## Citation

If you use SAGE in your research, please cite:

```bibtex
@article{sage2024,
  title={SAGE: Sparse Autoencoder for Code Vulnerability Detection},
  author={Your Name},
  journal={arXiv preprint},
  year={2024}
}
```

## License

This project is licensed under the [MIT License](LICENSE) - see the [LICENSE](LICENSE) file for details.

## Contact

For questions or issues, please open an issue on GitHub.
