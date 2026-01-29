"""
Dataset Loader
"""

import json
import os
import csv
from typing import List, Dict, Any, Optional
from torch.utils.data import Dataset
import logging

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
    logging.warning("pandas not available, falling back to standard csv module")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetLoader:
    """Load and manage datasets"""

    def __init__(self, data_path: str, file_format: str = "jsonl"):
        """
        Initialize DatasetLoader

        Args:
            data_path: Path to the dataset file or directory
            file_format: Format of the dataset ('jsonl', 'json', 'txt', 'csv')
        """
        self.data_path = data_path
        self.file_format = file_format
        self.data = []

    def load(self) -> List[Dict[str, Any]]:
        """
        Load dataset from file

        Returns:
            List of data samples
        """
        logger.info(f"Loading dataset from {self.data_path}")

        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset file not found: {self.data_path}")

        if self.file_format == "jsonl":
            self.data = self._load_jsonl()
        elif self.file_format == "json":
            self.data = self._load_json()
        elif self.file_format == "txt":
            self.data = self._load_txt()
        elif self.file_format == "csv":
            self.data = self._load_csv()
        else:
            raise ValueError(f"Unsupported file format: {self.file_format}")

        logger.info(f"Loaded {len(self.data)} samples")

        return self.data

    def _load_jsonl(self) -> List[Dict[str, Any]]:
        """Load JSONL format"""
        data = []
        with open(self.data_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data

    def _load_json(self) -> List[Dict[str, Any]]:
        """Load JSON format"""
        with open(self.data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # If it's a dict with a 'data' key, extract that
        if isinstance(data, dict) and 'data' in data:
            return data['data']

        # If it's a dict, wrap it in a list
        if isinstance(data, dict):
            return [data]

        return data

    def _load_txt(self) -> List[Dict[str, Any]]:
        """Load TXT format (one sample per line)"""
        data = []
        with open(self.data_path, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if line:
                    data.append({
                        "id": idx,
                        "text": line
                    })
        return data

    def _load_csv(self) -> List[Dict[str, Any]]:
        """Load CSV format using pandas for better handling of large files"""
        if HAS_PANDAS:
            return self._load_csv_pandas()
        else:
            return self._load_csv_fallback()

    def _load_csv_pandas(self) -> List[Dict[str, Any]]:
        """Load CSV using pandas (recommended for large files)"""
        try:
            # Read CSV with pandas - handles large fields automatically
            logger.info(f"Loading CSV with pandas from {self.data_path}")

            # First try with C engine for speed
            try:
                df = pd.read_csv(
                    self.data_path,
                    encoding='utf-8',
                    engine='c',  # Faster C engine
                    on_bad_lines='skip'  # Skip problematic lines silently
                )
            except Exception as e:
                logger.info(f"C engine failed ({str(e)}), trying Python engine with more robust settings...")
                # Fallback to Python engine with more robust settings
                df = pd.read_csv(
                    self.data_path,
                    encoding='utf-8',
                    on_bad_lines='skip',  # Skip problematic lines silently
                    engine='python',  # More flexible parser
                    quoting=1,  # QUOTE_ALL
                    escapechar='\\'  # Use backslash as escape character
                )

            logger.info(f"CSV loaded: {len(df)} rows, {len(df.columns)} columns")
            logger.info(f"Columns: {list(df.columns)}")

            # Convert DataFrame to list of dicts
            data = []
            for idx, row in df.iterrows():
                sample = {
                    "id": idx,
                    "data_name": str(row.get("data_name", "")) if pd.notna(row.get("data_name")) else "",
                    "text": str(row.get("processed_func", "")) if pd.notna(row.get("processed_func")) else "",
                    "processed_func": str(row.get("processed_func", "")) if pd.notna(row.get("processed_func")) else "",
                    "target": int(row.get("target", -1)) if pd.notna(row.get("target")) else -1
                }

                # Add all other columns
                for col in df.columns:
                    if col not in sample and col != '':
                        val = row.get(col)
                        # Convert NaN to empty string, otherwise convert to string
                        sample[col] = str(val) if pd.notna(val) else ""

                data.append(sample)

            return data

        except Exception as e:
            logger.error(f"Error loading CSV with pandas: {e}")
            logger.info("Falling back to standard csv module")
            return self._load_csv_fallback()

    def _load_csv_fallback(self) -> List[Dict[str, Any]]:
        """Fallback CSV loader using standard csv module with increased field size limit"""
        try:
            # Set to maximum possible value for the system
            import sys
            max_size = sys.maxsize
            while True:
                try:
                    csv.field_size_limit(max_size)
                    break
                except OverflowError:
                    max_size = int(max_size / 10)

            logger.info(f"CSV field size limit set to: {max_size} bytes")

        except Exception as e:
            logger.warning(f"Could not set CSV field size limit: {e}")

        data = []
        try:
            with open(self.data_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for idx, row in enumerate(reader):
                    # Create a clean dict with all fields
                    sample = {
                        "id": idx,
                        "data_name": row.get("data_name", ""),
                        "text": row.get("processed_func", ""),  # Use processed_func as text
                        "processed_func": row.get("processed_func", ""),
                        "target": int(row.get("target", -1)) if row.get("target") else -1
                    }
                    # Add any other fields from the CSV
                    for key, value in row.items():
                        if key not in sample and key != '':
                            sample[key] = value
                    data.append(sample)

                    # Log progress for large files
                    if (idx + 1) % 10000 == 0:
                        logger.info(f"Loaded {idx + 1} rows...")

        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            raise

        return data

    def get_text_field(self, sample: Dict[str, Any], text_key: Optional[str] = None) -> str:
        """
        Extract text from a sample

        Args:
            sample: Data sample
            text_key: Key to extract text from (auto-detect if None)

        Returns:
            Text string
        """
        if text_key and text_key in sample:
            return sample[text_key]

        # Auto-detect common text fields
        for key in ['text', 'processed_func', 'content', 'code', 'input', 'prompt', 'query']:
            if key in sample:
                return sample[key]

        # If sample is a string, return it
        if isinstance(sample, str):
            return sample

        # Fallback: convert to string
        return str(sample)


class CodeDataset(Dataset):
    """PyTorch Dataset wrapper for code data"""

    def __init__(self, data: List[Dict[str, Any]], tokenizer, text_key: Optional[str] = None, max_length: int = 512):
        """
        Initialize CodeDataset

        Args:
            data: List of data samples
            tokenizer: Tokenizer instance
            text_key: Key to extract text from samples
            max_length: Maximum sequence length
        """
        self.data = data
        self.tokenizer = tokenizer
        self.text_key = text_key
        self.max_length = max_length
        self.loader = DatasetLoader("")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.data[idx]
        text = self.loader.get_text_field(sample, self.text_key)

        # Tokenize
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "text": text,
            "sample_id": sample.get("id", idx)
        }
