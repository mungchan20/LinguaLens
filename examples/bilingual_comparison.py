#!/usr/bin/env python3
"""
Bilingual feature comparison example.

This example demonstrates how to compare linguistic features
between English and Chinese using vector similarity analysis.
"""

import os
import sys

# Add the parent directory to the Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lingualens import BilingualAnalyzer
import json


def main():
    # Configuration
    vector_data_dir = "data/vectors"  # Directory containing vector data
    output_dir = "outputs/bilingual_comparison"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("Starting bilingual feature comparison...")
    print(f"Vector data directory: {vector_data_dir}")
    
    # Initialize bilingual analyzer
    analyzer = BilingualAnalyzer(vector_data_dir=vector_data_dir)
    
    try:
        # Load default feature pairs
        feature_pairs = analyzer.load_default_feature_pairs()
        
        print(f"Analyzing {len(feature_pairs)} feature pairs...")
        
        # Analyze bilingual similarity
        results_file = os.path.join(output_dir, "bilingual_similarity.txt")
        results = analyzer.analyze_bilingual_feature_similarity(
            feature_pairs=feature_pairs,
            output_path=results_file
        )
        
        print(f"\nAnalysis complete!")
        print(f"Detailed results saved to: {results_file}")
        
        # Generate visualizations
        heatmap_file = os.path.join(output_dir, "similarity_heatmap.png")
        analyzer.generate_similarity_heatmap(results, heatmap_file)
        
        # Generate detailed report
        report_file = os.path.join(output_dir, "similarity_report.md")
        analyzer.export_similarity_report(results, report_file)
        
        # Print summary statistics
        print(f"\nSimilarity Summary:")
        overall = results["overall_statistics"]
        print(f"   - Mean similarity: {overall['mean_similarity']:.4f}")
        print(f"   - Standard deviation: {overall['std_similarity']:.4f}")
        print(f"   - Best performing layers: {overall['best_performing_layers']}")
        
        # Show top similar feature pairs
        sorted_pairs = sorted(
            results["pair_results"],
            key=lambda x: x["average_similarity"],
            reverse=True
        )
        
        print(f"\nTop 5 Most Similar Feature Pairs:")
        for i, pair in enumerate(sorted_pairs[:5], 1):
            eng_str = "/".join(pair["english_features"])
            cn_str = pair["chinese_feature"]
            sim = pair["average_similarity"]
            best_layer = pair["best_layer"]
            print(f"   {i}. {eng_str} ↔ {cn_str}")
            print(f"      Avg similarity: {sim:.4f} (Best: Layer {best_layer})")
        
        print(f"\nVisualizations saved:")
        print(f"   - Heatmap: {heatmap_file}")
        print(f"   - Report: {report_file}")
        
    except Exception as e:
        print(f"Analysis failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())