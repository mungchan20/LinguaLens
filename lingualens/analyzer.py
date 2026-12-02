# 코드 리뷰

"""
Core linguistic feature analyzer using Sparse Autoencoders.

This module provides the main LinguisticAnalyzer class for analyzing
linguistic features in language models using SAE activations.
"""

import os
from typing import Dict, List, Any, Optional, Union

try:
    import torch
except ImportError:  # pragma: no cover - exercised in lightweight test envs
    torch = None

try:
    from opensae.transformer_with_sae import TransformerWithSae
    from opensae import OpenSae
except ImportError:  # pragma: no cover - exercised in lightweight test envs
    TransformerWithSae = Any
    OpenSae = None

from .metrics import compute_layer_stats, get_top_features_by_frc
from .utils import (
    load_text_data,
    save_json_results,
    setup_tokenizer,
    get_available_device,
    ProgressLogger,
)


class LinguisticAnalyzer:
    """
    Main analyzer for linguistic features using Sparse Autoencoders.
    
    This class provides functionality to analyze linguistic features in language models
    by computing PS, PN, and FRC metrics across different layers.
    """
    
    def __init__(
        self,
        model_path: str,
        sae_path_template: str = "/path/to/sae/layer_{:02d}",
        device: Optional[str] = None
    ):
        """
        Initialize the linguistic analyzer.
        
        Args:
            model_path: Path to the base language model
            sae_path_template: Template for SAE model paths with layer placeholder
            device: Device to use for computation (auto-detected if None)
        """
        self.model_path = model_path
        self.sae_path_template = sae_path_template
        self.device = device or get_available_device()
        self.tokenizer = setup_tokenizer(model_path)
        
        # Cache for loaded models
        self._model_cache = {}
    
    def _get_sae_model(self, layer_idx: int) -> Any:
        """
        Get or load SAE model for specific layer.
        
        Args:
            layer_idx: Layer index for SAE
            
        Returns:
            TransformerWithSae model for the specified layer
        """
        if layer_idx in self._model_cache:
            return self._model_cache[layer_idx]
        
        sae_path = self.sae_path_template.format(layer_idx)
        
        if not os.path.exists(sae_path):
            raise FileNotFoundError(f"SAE model not found: {sae_path}")
        if OpenSae is None:
            raise ImportError("opensae is required to load SAE models")
        
        # Load SAE and create wrapped model
        sae = OpenSae.from_pretrained(sae_path)
        model = TransformerWithSae(self.model_path, sae, self.device)
        
        # Cache the model
        self._model_cache[layer_idx] = model
        
        return model
    
    def analyze_feature(
        self,
        feature_file: str,
        layers: List[int],
        top_k: int = 10
    ) -> Dict[str, Any]:
        """
        Analyze a linguistic feature across multiple layers.
        
        Args:
            feature_file: Path to file containing feature examples
            layers: List of layer indices to analyze
            top_k: Number of top features to extract per layer
            
        Returns:
            Dictionary containing analysis results for each layer
        """
        # Load text data
        lines = load_text_data(feature_file)
        
        results = {
            "feature_file": feature_file,
            "total_examples": len(lines),
            "layers_analyzed": layers,
            "top_k": top_k,
            "layer_results": {},
            "unified_results": []
        }
        
        progress = ProgressLogger(len(layers), "Analyzing layers")
        
        for layer_idx in layers:
            try:
                layer_stats = self._analyze_single_layer(lines, layer_idx)
                
                if layer_stats:
                    # Get top features by FRC
                    top_features = get_top_features_by_frc(layer_stats, top_k)
                    
                    results["layer_results"][layer_idx] = {
                        "total_base_vectors": len(layer_stats),
                        "top_features": top_features,
                        "full_stats": layer_stats
                    }
                    
                    # Add to unified results
                    feature_name = os.path.splitext(os.path.basename(feature_file))[0]
                    for base_vector, frc_score in top_features[:3]:  # Top 3 for unified
                        stats = layer_stats[base_vector]
                        results["unified_results"].append({
                            "feature": feature_name,
                            "layer": layer_idx,
                            "base_vector": int(base_vector),
                            "ps": stats["ps"],
                            "pn": stats["pn"], 
                            "frc": stats["frc"],
                            "avg_max_activation": stats["avg_max_activation"]
                        })
                
                progress.update()
                
            except Exception as e:
                print(f"⚠️ Error analyzing layer {layer_idx}: {e}")
                results["layer_results"][layer_idx] = {"error": str(e)}
                progress.update()
        
        progress.finish()
        return results
    
    def _analyze_single_layer(self, lines: List[str], layer_idx: int) -> Dict[int, Dict[str, float]]:
        """
        Analyze feature for a single layer.
        
        Args:
            lines: List of text examples
            layer_idx: Layer index to analyze
            
        Returns:
            Dictionary of statistics for each base vector
        """
        # Get model for this layer
        model = self._get_sae_model(layer_idx)
        
        # Encode text
        encodings = self.tokenizer(
            lines, 
            return_tensors="pt", 
            padding=True, 
            truncation=True
        ).to(self.device)
        
        # Extract SAE activations
        structured_data = model.extract_data(encodings, self.tokenizer)
        
        # Compute statistics
        return compute_layer_stats(structured_data)
    
    def batch_analyze_features(
        self,
        feature_files: List[str],
        layers: List[int],
        output_dir: str,
        top_k: int = 10
    ) -> Dict[str, Any]:
        """
        Analyze multiple linguistic features in batch.
        
        Args:
            feature_files: List of paths to feature files
            layers: List of layer indices to analyze
            output_dir: Directory to save results
            top_k: Number of top features to extract per layer
            
        Returns:
            Summary of batch analysis results
        """
        os.makedirs(output_dir, exist_ok=True)
        
        batch_results = {
            "total_features": len(feature_files),
            "layers_analyzed": layers,
            "successful_analyses": 0,
            "failed_analyses": 0,
            "unified_results": [],
            "feature_summaries": {}
        }
        
        progress = ProgressLogger(len(feature_files), "Batch analysis")
        
        for feature_file in feature_files:
            try:
                # Analyze single feature
                feature_results = self.analyze_feature(feature_file, layers, top_k)
                
                # Save individual results
                feature_name = os.path.splitext(os.path.basename(feature_file))[0]
                output_file = os.path.join(output_dir, f"{feature_name}_analysis.json")
                
                save_json_results(feature_results, output_file)
                
                # Add to batch results
                batch_results["unified_results"].extend(feature_results["unified_results"])
                batch_results["feature_summaries"][feature_name] = {
                    "total_examples": feature_results["total_examples"],
                    "layers_completed": len([l for l in layers if l in feature_results["layer_results"] 
                                           and "error" not in feature_results["layer_results"][l]])
                }
                
                batch_results["successful_analyses"] += 1
                progress.update()
                
            except Exception as e:
                print(f"⚠️ Failed to analyze {feature_file}: {e}")
                batch_results["failed_analyses"] += 1
                progress.update()
        
        progress.finish()
        
        # Save batch summary
        summary_file = os.path.join(output_dir, "batch_summary.json")
        save_json_results(batch_results, summary_file)
        
        return batch_results
    
    def clear_cache(self):
        """Clear the model cache to free up memory."""
        self._model_cache.clear()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
