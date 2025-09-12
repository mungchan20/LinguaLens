#!/usr/bin/env python3
"""
Basic linguistic feature analysis example.

This example demonstrates how to use LinguaLens for basic
linguistic feature analysis using SAE activations.
"""

import os
import sys

# Add the parent directory to the Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lingualens import LinguisticAnalyzer
from lingualens.utils import save_json_results


def main():
    # Configuration - Update these paths according to your setup
    model_path = "/path/to/your/llama-3.1-8b-model"  # Update with your model path
    feature_file = "data/features/english/1-past_tense-Morphology&Semantics.txt"
    layers_to_analyze = [0, 1, 8, 15, 24, 30]  # Representative layers  
    output_dir = "outputs/basic_analysis"
    
    # You can also import from a config file:
    # from config import MODEL_PATH, DEFAULT_ANALYSIS_LAYERS
    # model_path = MODEL_PATH
    # layers_to_analyze = DEFAULT_ANALYSIS_LAYERS
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("Starting basic linguistic feature analysis...")
    print(f"Analyzing feature: {feature_file}")
    print(f"Model: {model_path}")
    print(f"Layers: {layers_to_analyze}")
    
    # Initialize analyzer
    analyzer = LinguisticAnalyzer(
        model_path=model_path,
        device="cuda:0"  # Adjust device as needed
    )
    
    # Analyze the feature
    try:
        results = analyzer.analyze_feature(
            feature_file=feature_file,
            layers=layers_to_analyze,
            top_k=10
        )
        
        # Save results
        results_file = os.path.join(output_dir, "past_tense_analysis.json")
        save_json_results(results, results_file)
        
        print(f"\nAnalysis complete!")
        print(f"Results saved to: {results_file}")
        
        # Print summary
        print(f"\n Analysis Summary:")
        print(f"   - Total examples: {results['total_examples']}")
        print(f"   - Layers analyzed: {len(results['layers_analyzed'])}")
        print(f"   - Unified results: {len(results['unified_results'])}")
        
        # Show top results for each layer
        for layer_idx in layers_to_analyze:
            if layer_idx in results["layer_results"]:
                layer_result = results["layer_results"][layer_idx]
                if "top_features" in layer_result:
                    top_feature = layer_result["top_features"][0]  # Best feature
                    print(f"   - Layer {layer_idx:02d}: BV {top_feature[0]} (FRC: {top_feature[1]:.4f})")
        
        # Clear cache to free memory
        analyzer.clear_cache()
        
    except Exception as e:
        print(f"Analysis failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())