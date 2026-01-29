"""
Model Loader for CodeLlama/Qwen and UniXcoder
"""

import torch
from transformers import AutoModelForCausalLM, AutoModel, AutoTokenizer, RobertaModel
from typing import Tuple, Optional, Union
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelLoader:
    """Load and manage transformer models (CodeLlama, UniXcoder, etc.)"""

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        use_multi_gpu: bool = True,
        model_type: Optional[str] = None,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False
    ):
        """
        Initialize ModelLoader

        Args:
            model_path: Path to the local model
            device: Device to load model on ('cuda', 'cpu', or None for auto)
            use_multi_gpu: Whether to use multi-GPU if available (default: True)
            model_type: Type of model ('causal_lm', 'encoder', or None for auto-detect)
                       - 'causal_lm': CodeLlama, GPT, etc. (decoder models)
                       - 'encoder': UniXcoder, CodeBERT, RoBERTa, etc. (encoder-only models)
            load_in_8bit: Load model in 8-bit quantization (requires bitsandbytes)
            load_in_4bit: Load model in 4-bit quantization (requires bitsandbytes)
        """
        self.model_path = model_path
        self.use_multi_gpu = use_multi_gpu
        self.model_type = model_type
        self.load_in_8bit = load_in_8bit
        self.load_in_4bit = load_in_4bit

        # Auto-detect model type if not specified
        if self.model_type is None:
            self.model_type = self._detect_model_type()
            logger.info(f"Auto-detected model type: {self.model_type}")

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"Using device: {self.device}")
        logger.info(f"Model type: {self.model_type}")

        # Validate quantization options
        if self.load_in_8bit and self.load_in_4bit:
            raise ValueError("Cannot use both 8-bit and 4-bit quantization simultaneously")

        if (self.load_in_8bit or self.load_in_4bit):
            logger.info(f"Quantization enabled: {'8-bit' if self.load_in_8bit else '4-bit'}")
            try:
                import bitsandbytes
                version = getattr(bitsandbytes, '__version__', 'unknown')
                logger.info(f"bitsandbytes version: {version}")
            except ImportError:
                raise ImportError(
                    "bitsandbytes is required for quantization. "
                    "Install it with: pip install bitsandbytes"
                )

        self.model = None
        self.tokenizer = None
        self.device_map = None  # Store device_map for multi-GPU setup

    def _detect_model_type(self) -> str:
        """
        Auto-detect model type based on model path or config

        Returns:
            'causal_lm' or 'encoder'
        """
        model_path_lower = self.model_path.lower()

        # Check for encoder-only models
        encoder_keywords = ['unixcoder', 'codebert', 'roberta', 'bert', 'graphcodebert']
        if any(keyword in model_path_lower for keyword in encoder_keywords):
            return 'encoder'

        # Check for decoder/causal LM models
        causal_keywords = ['llama', 'codellama', 'gpt', 'opt', 'bloom', 'qwen', 'qwencoder']
        if any(keyword in model_path_lower for keyword in causal_keywords):
            return 'causal_lm'

        # Try to load config and detect
        try:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(self.model_path, trust_remote_code=True)

            # Check architecture
            if hasattr(config, 'architectures') and config.architectures:
                arch = config.architectures[0].lower()
                if 'causallm' in arch or 'gpt' in arch:
                    return 'causal_lm'
                elif 'roberta' in arch or 'bert' in arch:
                    return 'encoder'
        except Exception as e:
            logger.warning(f"Failed to auto-detect model type from config: {e}")

        # Default to causal_lm for backward compatibility
        logger.warning("Could not auto-detect model type, defaulting to 'causal_lm'")
        return 'causal_lm'

    def load(self) -> Tuple[Union[AutoModelForCausalLM, AutoModel], AutoTokenizer]:
        """
        Load model and tokenizer

        Returns:
            Tuple of (model, tokenizer)
        """
        logger.info(f"Loading model from {self.model_path}")
        logger.info(f"Model type: {self.model_type}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True
        )

        # Preload config to handle rope_scaling quirks (e.g., Llama3 configs missing 'type')
        from transformers import AutoConfig
        try:
            self.config = AutoConfig.from_pretrained(
                self.model_path,
                trust_remote_code=True
            )
        except ValueError as e:
            if "rope_scaling" in str(e):
                import json
                from pathlib import Path
                from transformers.models.llama import LlamaConfig

                cfg_path = Path(self.model_path) / "config.json"
                with open(cfg_path, "r") as f:
                    cfg_dict = json.load(f)

                rope_scaling = cfg_dict.get("rope_scaling")
                if isinstance(rope_scaling, dict):
                    # Normalize to the minimal expected fields
                    rope_type = rope_scaling.get("type", rope_scaling.get("rope_type", "linear"))
                    if rope_type not in {"linear", "dynamic"}:
                        logger.warning(
                            "Unsupported rope_scaling type '%s'; coercing to 'linear' for compatibility.",
                            rope_type,
                        )
                        rope_type = "linear"
                    rope_scaling = {
                        "type": rope_type,
                        "factor": rope_scaling.get("factor", 1.0),
                    }
                    cfg_dict["rope_scaling"] = rope_scaling

                logger.warning(
                    "Patched rope_scaling in config to satisfy transformers validation: %s",
                    cfg_dict.get("rope_scaling"),
                )
                self.config = LlamaConfig.from_dict(cfg_dict)
            else:
                raise

        # Configure padding based on model type
        if self.model_type == 'causal_lm':
            # For causal LM: ensure pad token and left padding
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"
        else:
            # For encoder models: ensure pad token (usually already set) and right padding
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token or "[PAD]"
            self.tokenizer.padding_side = "right"

        # Select appropriate model class
        if self.model_type == 'encoder':
            ModelClass = AutoModel
            logger.info("Loading encoder model (UniXcoder/CodeBERT/RoBERTa)")
        else:
            ModelClass = AutoModelForCausalLM
            logger.info("Loading causal LM model (CodeLlama/GPT)")

        # Ensure hidden states are enabled via config (avoid passing to __init__)
        if getattr(self.config, "output_hidden_states", None) is not True:
            self.config.output_hidden_states = True

        # Prepare common loading arguments
        load_kwargs = {
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
            "config": self.config,
        }

        # Add quantization config if enabled
        if self.load_in_8bit or self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            if self.load_in_4bit:
                logger.info("Configuring 4-bit quantization (NF4 + double quantization)")
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",  # NormalFloat4 quantization
                    bnb_4bit_use_double_quant=True,  # Double quantization for better compression
                    bnb_4bit_compute_dtype=torch.float16  # Use fp16 for computation
                )
            else:  # 8-bit
                logger.info("Configuring 8-bit quantization")
                quantization_config = BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_threshold=6.0  # Threshold for outlier detection
                )

            load_kwargs["quantization_config"] = quantization_config
            load_kwargs["device_map"] = "auto"  # Required for quantization

        # Load model with output_hidden_states enabled
        if self.device == "cuda":
            num_gpus = torch.cuda.device_count()

            if self.load_in_8bit or self.load_in_4bit:
                # Quantization mode (forces device_map='auto')
                logger.info(f"Loading quantized model on CUDA with device_map='auto'")
                self.model = ModelClass.from_pretrained(
                    self.model_path,
                    **load_kwargs
                )
                # Store the device map for reference
                self.device_map = self.model.hf_device_map
                # Get the device of the first layer (embedding layer)
                self.device = self.model.device if hasattr(self.model, 'device') else list(self.device_map.values())[0]
                logger.info(f"Model distributed across devices: {self.device_map}")
                logger.info(f"Input device (first layer): {self.device}")
            elif self.use_multi_gpu and num_gpus > 1:
                logger.info(f"Multi-GPU mode enabled: using {num_gpus} GPUs with device_map='auto'")
                self.model = ModelClass.from_pretrained(
                    self.model_path,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    **load_kwargs
                )
                # Store the device map for reference
                self.device_map = self.model.hf_device_map
                # Get the device of the first layer (embedding layer)
                self.device = self.model.device if hasattr(self.model, 'device') else list(self.device_map.values())[0]
                logger.info(f"Model distributed across devices: {self.device_map}")
                logger.info(f"Input device (first layer): {self.device}")
            else:
                logger.info("Single GPU mode: loading model on cuda:0")
                self.model = ModelClass.from_pretrained(
                    self.model_path,
                    torch_dtype=torch.float16,
                    **load_kwargs
                )
                self.model = self.model.to("cuda:0")
                self.device = "cuda:0"
        else:
            logger.info("Loading model on CPU")
            # Remove quantization config for CPU (not supported)
            if "quantization_config" in load_kwargs:
                logger.warning("Quantization is not supported on CPU, loading in fp32")
                load_kwargs.pop("quantization_config")
                load_kwargs.pop("device_map", None)

            self.model = ModelClass.from_pretrained(
                self.model_path,
                torch_dtype=torch.float32,
                **load_kwargs
            )
            self.model = self.model.to(self.device)

        # Keep pad_token_id synced
        if getattr(self.model, "config", None) is not None:
            self.model.config.pad_token_id = self.tokenizer.pad_token_id

        self.model.eval()

        logger.info("Model loaded successfully")

        return self.model, self.tokenizer

    def get_model_info(self) -> dict:
        """Get model information"""
        if self.model is None:
            raise ValueError("Model not loaded yet. Call load() first.")

        num_layers = self.model.config.num_hidden_layers
        hidden_size = self.model.config.hidden_size

        return {
            "num_layers": num_layers,
            "hidden_size": hidden_size,
            "device": self.device,
            "device_map": self.device_map,
            "dtype": next(self.model.parameters()).dtype
        }

    def get_input_device(self) -> str:
        """
        Get the device where input tensors should be placed
        For multi-GPU models, this is the device of the first layer

        Returns:
            Device string (e.g., 'cuda:0', 'cuda:1', 'cpu')
        """
        if self.model is None:
            raise ValueError("Model not loaded yet. Call load() first.")

        return self.device
