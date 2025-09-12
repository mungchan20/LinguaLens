#!/usr/bin/env python3
"""
Visualization demo example.

This example demonstrates how to generate HTML visualizations
for linguistic feature analysis using SAE activations.
"""

import os
import sys

# Add the parent directory to the Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lingualens import Visualizer


def main():
    # Configuration
    model_path = "/path/to/meta-llama-3.1-8b-instruct"  # Update with your model path
    feature_file = "data/features/english/88-metaphor-Semantics&Pragmatics.txt"
    layer_idx = 29  # Layer to analyze
    output_dir = "outputs/visualization_demo"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("Starting visualization demo...")
    print(f"Feature: {feature_file}")
    print(f"Model: {model_path}")
    print(f"Layer: {layer_idx}")
    
    # Initialize visualizer
    visualizer = Visualizer(
        model_path=model_path,
        device="cuda:0"  # Adjust device as needed
    )
    
    try:
        # Generate HTML visualization
        output_html = os.path.join(output_dir, "metaphor_visualization.html")
        
        results = visualizer.generate_html_report(
            feature_file=feature_file,
            layer_idx=layer_idx,
            output_html=output_html,
            top_k=15,
            analysis_mode="FRC"
        )
        
        print(f"\n✅ Visualization complete!")
        print(f"🌐 HTML report saved to: {output_html}")
        
        # Print analysis summary
        analysis = results["analysis_results"]
        print(f"\nAnalysis Summary:")
        print(f"   - Mode: {analysis['mode']}")
        print(f"   - Total examples: {results['total_examples']}")
        print(f"   - Base vectors visualized: {len(results['base_vectors_visualized'])}")
        
        if "top_k_results" in analysis:
            print(f"   - Top base vectors by FRC:")
            for i, (bv, score) in enumerate(analysis["top_k_results"][:5], 1):
                print(f"     {i}. BV {bv}: {score:.4f}")
        
        # Demonstrate cross-layer visualization
        print(f"\n🔄 Generating cross-layer comparison...")
        
        cross_layer_results = visualizer.compare_layers_visualization(
            feature_file=feature_file,
            layers=[15, 24, 29, 30],
            output_dir=os.path.join(output_dir, "cross_layer"),
            top_k=10
        )
        
        print(f"Cross-layer visualizations saved to: {output_dir}/cross_layer/")
        
        # Demonstrate batch visualization
        print(f"\nGenerating batch visualizations...")
        
        feature_files = [
            "data/features/english/1-past_tense-Morphology&Semantics.txt",
            "data/features/english/22-transitive_verb-Syntax.txt",
            "data/features/english/88-metaphor-Semantics&Pragmatics.txt"
        ]
        
        # Filter to existing files
        existing_files = [f for f in feature_files if os.path.exists(f)]
        
        if existing_files:
            batch_results = visualizer.batch_visualize(
                feature_files=existing_files,
                layer_idx=layer_idx,
                output_dir=os.path.join(output_dir, "batch"),
                top_k=10,
                analysis_mode="FRC"
            )
            
            print(f"Batch visualization summary:")
            print(f"   - Total features: {batch_results['total_features']}")
            print(f"   - Successful: {batch_results['successful_visualizations']}")
            print(f"   - Failed: {batch_results['failed_visualizations']}")
        
        print(f"\nOpen {output_html} in a web browser to view the visualization!")
        
    except Exception as e:
        print(f"Visualization failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())