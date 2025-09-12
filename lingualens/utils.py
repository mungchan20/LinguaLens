"""
Utility functions for LinguaLens.

This module provides common utilities for file I/O, text processing,
and model management.
"""

import os
import json
from typing import List, Dict, Any, Optional
import torch
import transformers


def load_text_data(file_path: str) -> List[str]:
    """
    Load text data from file, one line per example.
    
    Args:
        file_path: Path to the text file
        
    Returns:
        List of cleaned text lines
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Text file not found: {file_path}")
        
    with open(file_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    
    if not lines:
        raise ValueError(f"No valid lines found in {file_path}")
        
    return lines


def save_json_results(results: Dict[str, Any], output_path: str) -> None:
    """
    Save analysis results to JSON file.
    
    Args:
        results: Results dictionary to save
        output_path: Output file path
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def setup_tokenizer(model_path: str) -> transformers.AutoTokenizer:
    """
    Setup and configure tokenizer for the model.
    
    Args:
        model_path: Path to the model
        
    Returns:
        Configured tokenizer
    """
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    return tokenizer


def get_available_device() -> str:
    """
    Get the best available device for computation.
    
    Returns:
        Device string (cuda:X or cpu)
    """
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.current_device()}"
    else:
        return "cpu"


def load_feature_metadata() -> Dict[str, Any]:
    """
    Load feature metadata from data directory.
    
    Returns:
        Feature metadata dictionary
    """
    # This will be implemented when we add the data directory
    return {}


def validate_layer_indices(layers: List[int], max_layer: int = 32) -> List[int]:
    """
    Validate and filter layer indices.
    
    Args:
        layers: List of layer indices to validate
        max_layer: Maximum valid layer index
        
    Returns:
        List of valid layer indices
    """
    valid_layers = [l for l in layers if 0 <= l < max_layer]
    if not valid_layers:
        raise ValueError(f"No valid layer indices found in {layers}")
    return valid_layers


class ProgressLogger:
    """Simple progress logger for long-running operations."""
    
    def __init__(self, total_items: int, description: str = "Processing"):
        self.total_items = total_items
        self.description = description
        self.current = 0
    
    def update(self, increment: int = 1) -> None:
        """Update progress counter."""
        self.current += increment
        if self.current % 10 == 0 or self.current == self.total_items:
            print(f"{self.description}: {self.current}/{self.total_items}")
    
    def finish(self) -> None:
        """Mark processing as complete."""
        print(f"{self.description}: Complete!")


def format_feature_name(feature_path: str) -> str:
    """
    Extract and format feature name from file path.
    
    Args:
        feature_path: Path to feature file
        
    Returns:
        Formatted feature name
    """
    filename = os.path.basename(feature_path)
    # Remove extension and clean up
    name = os.path.splitext(filename)[0]
    return name.replace("_", " ").replace("-", " ").title()