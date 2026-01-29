"""
Feature Extractor for Hidden States
Extracts last token and mean hidden states from transformer models
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Extract hidden states from transformer models"""

    def __init__(
        self,
        model,
        tokenizer,
        layer_indices: Optional[List[int]] = None,
        extraction_mode: str = "both",
        prompt_template: Optional[str] = None,
        model_type: Optional[str] = None
    ):
        """
        Initialize FeatureExtractor

        Args:
            model: Transformer model (with output_hidden_states=True)
            tokenizer: Tokenizer instance
            layer_indices: List of layer indices to extract from (None for all layers)
            extraction_mode: "last_token", "mean", "max", "cls", "both", or "all"
                           - "last_token": Extract last token (for causal LM)
                           - "mean": Mean pooling over sequence
                           - "max": Max pooling over sequence
                           - "cls": Extract [CLS] token (for encoder models)
                           - "both": Extract both last_token/cls and mean
                           - "all": Extract last_token/cls, mean, and max
            prompt_template: Optional prompt template to wrap the input text
                           (e.g., "Does this code contain any security vulnerabilities? Answer with 'yes' or 'no'.\n\nCode:\n{code}\n\nAnswer:")
            model_type: Type of model ('causal_lm' or 'encoder') - auto-detected if None
        """
        self.model = model
        self.tokenizer = tokenizer
        self.layer_indices = layer_indices
        self.extraction_mode = extraction_mode
        self.prompt_template = prompt_template

        # Get total number of layers
        self.num_layers = model.config.num_hidden_layers
        self.hidden_size = model.config.hidden_size

        # Auto-detect model type if not provided
        if model_type is None:
            model_type = self._detect_model_type()
        self.model_type = model_type

        if self.layer_indices is None:
            self.layer_indices = list(range(self.num_layers))

        logger.info(f"FeatureExtractor initialized with {len(self.layer_indices)} layers")
        logger.info(f"Model type: {self.model_type}")
        logger.info(f"Extraction mode: {self.extraction_mode}")
        if self.prompt_template:
            logger.info(f"Using prompt template: {self.prompt_template[:100]}...")

    def _detect_model_type(self) -> str:
        """Auto-detect model type from model architecture"""
        from transformers import AutoModelForCausalLM

        if isinstance(self.model, AutoModelForCausalLM):
            return 'causal_lm'
        else:
            # Check if it's a RoBERTa-like model
            model_type_str = self.model.config.model_type if hasattr(self.model.config, 'model_type') else ''
            if 'roberta' in model_type_str.lower() or 'bert' in model_type_str.lower():
                return 'encoder'
            # Default to encoder for AutoModel
            return 'encoder'

    @torch.no_grad()
    def extract_from_text(
        self,
        text: str,
        max_length: int = 512
    ) -> Dict[str, np.ndarray]:
        """
        Extract hidden states from a single text

        Args:
            text: Input text (or code)
            max_length: Maximum sequence length

        Returns:
            Dictionary with extracted features
        """
        # Apply prompt template if provided
        if self.prompt_template:
            # Replace {code} placeholder with the actual text
            input_text = self.prompt_template.replace("{code}", text)
        else:
            input_text = text

        # Tokenize (without padding to preserve original sequence length)
        inputs = self.tokenizer(
            input_text,
            max_length=max_length,
            truncation=True,
            padding=False,
            return_tensors="pt"
        )

        # Move to model's device
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Forward pass
        outputs = self.model(**inputs, output_hidden_states=True)

        # Extract hidden states
        hidden_states = outputs.hidden_states  # Tuple of (num_layers + 1) tensors
        # Each tensor shape: (batch_size, seq_len, hidden_size)

        features = {}

        # Get actual sequence length (without padding)
        attention_mask = inputs["attention_mask"]
        seq_len = attention_mask.sum(dim=1).item()

        for layer_idx in self.layer_indices:
            # hidden_states[0] is embedding layer, hidden_states[1] is first transformer layer
            layer_hidden = hidden_states[layer_idx + 1]  # Shape: (1, seq_len, hidden_size)

            layer_key = f"layer_{layer_idx}"

            # For encoder models, use [CLS] token; for causal LM, use last token
            if self.extraction_mode in ["last_token", "both", "all", "cls"]:
                if self.model_type == 'encoder':
                    # For encoder models (RoBERTa/BERT): extract [CLS] token (first token)
                    cls_token_hidden = layer_hidden[0, 0, :].cpu().numpy()
                    features[f"{layer_key}_cls"] = cls_token_hidden
                else:
                    # For causal LM: extract last token (last non-padding token)
                    last_token_hidden = layer_hidden[0, seq_len - 1, :].cpu().numpy()
                    features[f"{layer_key}_last_token"] = last_token_hidden

            if self.extraction_mode in ["mean", "both", "all"]:
                # Extract mean over sequence (only non-padding tokens)
                valid_hidden = layer_hidden[0, :seq_len, :]  # (seq_len, hidden_size)
                mean_hidden = valid_hidden.mean(dim=0).cpu().numpy()
                features[f"{layer_key}_mean"] = mean_hidden

            if self.extraction_mode in ["max", "all"]:
                # Extract max over sequence (only non-padding tokens)
                valid_hidden = layer_hidden[0, :seq_len, :]  # (seq_len, hidden_size)
                max_hidden = valid_hidden.max(dim=0).values.cpu().numpy()
                features[f"{layer_key}_max"] = max_hidden

        return features

    @torch.no_grad()
    def extract_from_batch(
        self,
        texts: List[str],
        max_length: int = 512,
        batch_size: int = 8
    ) -> List[Dict[str, np.ndarray]]:
        """
        Extract hidden states from a batch of texts

        Args:
            texts: List of input texts
            max_length: Maximum sequence length
            batch_size: Batch size for processing

        Returns:
            List of feature dictionaries
        """
        all_features = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            logger.info(f"Processing batch {i // batch_size + 1}/{(len(texts) + batch_size - 1) // batch_size}")

            # Process each text in the batch individually to handle variable lengths properly
            for text in batch_texts:
                features = self.extract_from_text(text, max_length)
                all_features.append(features)

        return all_features

    def save_features(
        self,
        features: List[Dict[str, np.ndarray]],
        output_path: str,
        sample_ids: Optional[List] = None,
        labels: Optional[List] = None,
        predictions: Optional[List] = None,
        metadata: Optional[List[Dict]] = None
    ):
        """
        Save extracted features to disk

        Args:
            features: List of feature dictionaries
            output_path: Path to save features (.npz or .pt)
            sample_ids: Optional list of sample IDs
            labels: Optional list of labels (ground truth)
            predictions: Optional list of model predictions
            metadata: Optional list of metadata dictionaries
        """
        logger.info(f"Saving features to {output_path}")

        if output_path.endswith('.npz'):
            # Save as numpy compressed format
            save_dict = {}

            for idx, feat_dict in enumerate(features):
                sample_id = sample_ids[idx] if sample_ids else idx

                # Save features
                for key, value in feat_dict.items():
                    save_dict[f"sample_{sample_id}_{key}"] = value

                # Save label if provided
                if labels is not None and idx < len(labels):
                    save_dict[f"sample_{sample_id}_label"] = np.array([labels[idx]])

                # Save prediction if provided
                if predictions is not None and idx < len(predictions):
                    save_dict[f"sample_{sample_id}_prediction"] = np.array([predictions[idx]])

                # Save metadata if provided
                if metadata is not None and idx < len(metadata):
                    meta = metadata[idx]
                    for meta_key, meta_value in meta.items():
                        # Save strings and simple types
                        if isinstance(meta_value, (str, int, float)):
                            # Store as string for NPZ compatibility
                            save_dict[f"sample_{sample_id}_meta_{meta_key}"] = np.array([str(meta_value)])

            np.savez_compressed(output_path, **save_dict)

        elif output_path.endswith('.pt'):
            # Save as PyTorch format
            save_dict = {}

            for idx, feat_dict in enumerate(features):
                sample_id = sample_ids[idx] if sample_ids else idx

                # Save features
                for key, value in feat_dict.items():
                    save_dict[f"sample_{sample_id}_{key}"] = torch.from_numpy(value)

                # Save label if provided
                if labels is not None and idx < len(labels):
                    save_dict[f"sample_{sample_id}_label"] = torch.tensor([labels[idx]])

                # Save prediction if provided
                if predictions is not None and idx < len(predictions):
                    save_dict[f"sample_{sample_id}_prediction"] = torch.tensor([predictions[idx]])

                # Save metadata if provided
                if metadata is not None and idx < len(metadata):
                    save_dict[f"sample_{sample_id}_metadata"] = metadata[idx]

            torch.save(save_dict, output_path)

        else:
            raise ValueError("output_path must end with .npz or .pt")

        logger.info(f"Features saved successfully")

    def get_feature_info(self) -> Dict:
        """Get information about extracted features"""
        # Calculate features per layer based on extraction mode
        if self.extraction_mode == "all":
            features_per_layer = 3  # last_token/cls + mean + max
        elif self.extraction_mode == "both":
            features_per_layer = 2  # last_token/cls + mean
        else:
            features_per_layer = 1  # single mode (last_token, mean, max, or cls)

        return {
            "num_layers": len(self.layer_indices),
            "layer_indices": self.layer_indices,
            "hidden_size": self.hidden_size,
            "extraction_mode": self.extraction_mode,
            "features_per_sample": len(self.layer_indices) * features_per_layer
        }
