"""
Cross-layer analysis module for linguistic features.

This module provides functionality to analyze linguistic features
across multiple layers of the language model using SAE activations.
"""

import os
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

from .analyzer import LinguisticAnalyzer
from .metrics import get_top_features_by_frc
from .utils import save_json_results, ProgressLogger


class CrossLayerAnalyzer:
    """
    Analyzer for cross-layer linguistic feature analysis.
    
    This class extends the basic LinguisticAnalyzer to provide
    cross-layer comparison and evolution analysis.
    """
    
    def __init__(
        self,
        model_path: str,
        sae_path_template: str = "/path/to/sae/layer_{:02d}",
        device: Optional[str] = None
    ):
        """
        Initialize the cross-layer analyzer.
        
        Args:
            model_path: Path to the base language model
            sae_path_template: Template for SAE model paths with layer placeholder
            device: Device to use for computation (auto-detected if None)
        """
        self.analyzer = LinguisticAnalyzer(model_path, sae_path_template, device)
        self.model_path = model_path
        self.sae_path_template = sae_path_template
    
    def analyze_feature_evolution(
        self,
        feature_file: str,
        layers: List[int],
        top_k: int = 10
    ) -> Dict[str, Any]:
        """
        Analyze how a linguistic feature evolves across layers.
        
        Args:
            feature_file: Path to file containing feature examples
            layers: List of layer indices to analyze
            top_k: Number of top features to track per layer
            
        Returns:
            Dictionary containing cross-layer evolution analysis
        """
        print(f"Analyzing feature evolution across {len(layers)} layers...")
        
        # Get base analysis for all layers
        base_results = self.analyzer.analyze_feature(feature_file, layers, top_k)
        
        # Extract evolution data
        evolution_data = self._extract_evolution_data(base_results, layers)
        
        # Compute cross-layer statistics
        cross_layer_stats = self._compute_cross_layer_stats(evolution_data)
        
        results = {
            "feature_file": feature_file,
            "layers_analyzed": layers,
            "evolution_data": evolution_data,
            "cross_layer_stats": cross_layer_stats,
            "base_results": base_results
        }
        
        return results
    
    def _extract_evolution_data(
        self,
        base_results: Dict[str, Any],
        layers: List[int]
    ) -> Dict[str, Any]:
        """
        Extract evolution data from base analysis results.
        
        Args:
            base_results: Results from LinguisticAnalyzer
            layers: List of layer indices
            
        Returns:
            Evolution data dictionary
        """
        evolution_data = {
            "layer_progression": {},
            "base_vector_evolution": defaultdict(dict),
            "frc_evolution": {},
            "stability_analysis": {}
        }
        
        # Track top base vectors across layers
        for layer in layers:
            if layer in base_results["layer_results"] and "top_features" in base_results["layer_results"][layer]:
                top_features = base_results["layer_results"][layer]["top_features"]
                full_stats = base_results["layer_results"][layer]["full_stats"]
                
                evolution_data["layer_progression"][layer] = {
                    "top_base_vectors": [bv for bv, _ in top_features],
                    "top_frc_scores": [score for _, score in top_features],
                    "total_base_vectors": len(full_stats)
                }
                
                # Track individual base vector evolution
                for base_vec, frc_score in top_features:
                    if base_vec in full_stats:
                        evolution_data["base_vector_evolution"][base_vec][layer] = full_stats[base_vec]
        
        return evolution_data
    
    def _compute_cross_layer_stats(self, evolution_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compute cross-layer statistics.
        
        Args:
            evolution_data: Evolution data from _extract_evolution_data
            
        Returns:
            Cross-layer statistics dictionary
        """
        stats = {
            "layer_overlap": {},
            "persistence_analysis": {},
            "emergence_analysis": {},
            "peak_layers": {}
        }
        
        layers = sorted(evolution_data["layer_progression"].keys())
        
        # Compute layer-to-layer overlap
        for i in range(len(layers) - 1):
            layer1, layer2 = layers[i], layers[i + 1]
            
            if layer1 in evolution_data["layer_progression"] and layer2 in evolution_data["layer_progression"]:
                bv1 = set(evolution_data["layer_progression"][layer1]["top_base_vectors"])
                bv2 = set(evolution_data["layer_progression"][layer2]["top_base_vectors"])
                
                overlap = len(bv1 & bv2)
                union = len(bv1 | bv2)
                
                stats["layer_overlap"][f"{layer1}->{layer2}"] = {
                    "overlap_count": overlap,
                    "jaccard_similarity": overlap / union if union > 0 else 0.0,
                    "persistence_rate": overlap / len(bv1) if len(bv1) > 0 else 0.0
                }
        
        # Analyze base vector persistence
        for base_vec, layer_stats in evolution_data["base_vector_evolution"].items():
            layers_present = sorted(layer_stats.keys())
            frc_scores = [layer_stats[l]["frc"] for l in layers_present]
            
            stats["persistence_analysis"][base_vec] = {
                "layers_present": layers_present,
                "persistence_length": len(layers_present),
                "frc_scores": frc_scores,
                "max_frc": max(frc_scores) if frc_scores else 0.0,
                "avg_frc": sum(frc_scores) / len(frc_scores) if frc_scores else 0.0,
                "peak_layer": layers_present[frc_scores.index(max(frc_scores))] if frc_scores else None
            }
        
        return stats
    
    def compare_features_across_layers(
        self,
        feature_files: List[str],
        layers: List[int],
        output_dir: str,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Compare multiple linguistic features across layers.
        
        Args:
            feature_files: List of paths to feature files
            layers: List of layer indices to analyze
            output_dir: Directory to save results
            top_k: Number of top features to compare per layer
            
        Returns:
            Cross-feature comparison results
        """
        os.makedirs(output_dir, exist_ok=True)
        
        comparison_results = {
            "features": [os.path.splitext(os.path.basename(f))[0] for f in feature_files],
            "layers": layers,
            "feature_results": {},
            "cross_feature_analysis": {}
        }
        
        progress = ProgressLogger(len(feature_files), "Cross-layer feature comparison")
        
        # Analyze each feature
        for feature_file in feature_files:
            feature_name = os.path.splitext(os.path.basename(feature_file))[0]
            
            try:
                evolution_results = self.analyze_feature_evolution(feature_file, layers, top_k)
                comparison_results["feature_results"][feature_name] = evolution_results
                
                # Save individual feature results
                feature_output = os.path.join(output_dir, f"{feature_name}_evolution.json")
                save_json_results(evolution_results, feature_output)
                
                progress.update()
                
            except Exception as e:
                print(f"⚠️ Failed to analyze {feature_name}: {e}")
                progress.update()
        
        progress.finish()
        
        # Compute cross-feature analysis
        comparison_results["cross_feature_analysis"] = self._compute_cross_feature_stats(
            comparison_results["feature_results"], layers
        )
        
        # Save comparison summary
        summary_file = os.path.join(output_dir, "cross_layer_comparison.json")
        save_json_results(comparison_results, summary_file)
        
        return comparison_results
    
    def _compute_cross_feature_stats(
        self,
        feature_results: Dict[str, Dict],
        layers: List[int]
    ) -> Dict[str, Any]:
        """
        Compute statistics comparing features across layers.
        
        Args:
            feature_results: Results for each feature
            layers: List of layer indices
            
        Returns:
            Cross-feature statistics
        """
        cross_stats = {
            "layer_diversity": {},
            "feature_similarity": {},
            "layer_specialization": {}
        }
        
        # Analyze diversity at each layer
        for layer in layers:
            layer_base_vectors = set()
            feature_count = 0
            
            for feature_name, results in feature_results.items():
                if layer in results.get("evolution_data", {}).get("layer_progression", {}):
                    bvs = results["evolution_data"]["layer_progression"][layer]["top_base_vectors"]
                    layer_base_vectors.update(bvs)
                    feature_count += 1
            
            cross_stats["layer_diversity"][layer] = {
                "unique_base_vectors": len(layer_base_vectors),
                "features_present": feature_count,
                "avg_bv_per_feature": len(layer_base_vectors) / feature_count if feature_count > 0 else 0
            }
        
        return cross_stats
    
    def generate_evolution_plot(
        self,
        evolution_results: Dict[str, Any],
        output_path: str,
        metric: str = "frc"
    ) -> None:
        """
        Generate a plot showing feature evolution across layers.
        
        Args:
            evolution_results: Results from analyze_feature_evolution
            output_path: Path to save the plot
            metric: Metric to plot ("frc", "ps", "pn", or "avg_max_activation")
        """
        plt.figure(figsize=(12, 8))
        
        evolution_data = evolution_results["evolution_data"]
        layers = sorted(evolution_data["layer_progression"].keys())
        
        # Plot top base vectors evolution
        for base_vec, layer_stats in evolution_data["base_vector_evolution"].items():
            if len(layer_stats) >= 3:  # Only plot if present in multiple layers
                x_layers = sorted(layer_stats.keys())
                y_values = [layer_stats[l][metric] for l in x_layers]
                
                plt.plot(x_layers, y_values, marker='o', alpha=0.7, 
                        label=f'BV {base_vec}')
        
        plt.xlabel('Layer Index')
        plt.ylabel(f'{metric.upper()} Score')
        plt.title(f'Feature Evolution Across Layers - {metric.upper()}')
        plt.grid(True, alpha=0.3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Evolution plot saved to {output_path}")
    
    def clear_cache(self):
        """Clear the analyzer cache to free up memory."""
        self.analyzer.clear_cache()