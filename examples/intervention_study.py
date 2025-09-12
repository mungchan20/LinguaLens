#!/usr/bin/env python3
"""
Intervention study example.

This example demonstrates how to perform linguistic feature
intervention experiments using SAE manipulations.
"""

import os
import sys

# Add the parent directory to the Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lingualens import Intervener


def main():
    # Configuration
    model_path = "/path/to/meta-llama-3.1-8b-instruct"  # Update with your model path
    sae_path = "/path/to/sae/layer_29"  # Update with your SAE checkpoint path
    output_dir = "outputs/intervention_study"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("Starting intervention study...")
    print(f"Model: {model_path}")
    print(f"SAE: {sae_path}")
    
    # Initialize intervener
    try:
        intervener = Intervener(
            model_path=model_path,
            sae_path=sae_path,
            device="cuda:0"  # Adjust device as needed
        )
        
        print("Models loaded successfully!")
        
    except Exception as e:
        print(f"Failed to load models: {e}")
        return 1
    
    # Define intervention experiments
    experiments = [
        {
            "name": "politeness_intervention",
            "prompt": "Could you please help me with this problem?",
            "intervention_indices": [156439],  # Example politeness feature
            "description": "Testing politeness feature intervention"
        },
        {
            "name": "causality_intervention", 
            "prompt": "The rain started, so people opened their umbrellas.",
            "intervention_indices": [223621],  # Example causality feature
            "description": "Testing causality feature intervention"
        }
    ]
    
    print(f"\nRunning {len(experiments)} intervention experiments...")
    
    for i, experiment in enumerate(experiments, 1):
        print(f"\n--- Experiment {i}: {experiment['name']} ---")
        print(f"Description: {experiment['description']}")
        print(f"Prompt: {experiment['prompt']}")
        print(f"Intervention indices: {experiment['intervention_indices']}")
        
        try:
            # Run intervention experiment
            output_file = os.path.join(output_dir, f"{experiment['name']}.txt")
            
            results = intervener.run_intervention_experiment(
                input_prompt=experiment["prompt"],
                intervention_indices=experiment["intervention_indices"],
                output_path=output_file,
                num_generations=5,  # Reduced for demo
                max_new_tokens=100,
                temperature=0.7,
                experiment_name=experiment["name"]
            )
            
            print(f"Experiment complete! Results saved to: {output_file}")
            
            # Show a quick preview of results
            conditions = results["conditions"]
            print(f"\nQuick preview:")
            print(f"   - Ablation examples: {len(conditions['ablation'])}")
            print(f"   - Enhancement examples: {len(conditions['enhancement'])}")
            print(f"   - Control examples: {len(conditions['control'])}")
            
            # Show first example of each condition
            if conditions["ablation"]:
                ablation_preview = conditions["ablation"][0][:100]
                print(f"   - Ablation preview: {ablation_preview}...")
            
            if conditions["enhancement"]:
                enhancement_preview = conditions["enhancement"][0][:100]
                print(f"   - Enhancement preview: {enhancement_preview}...")
            
        except Exception as e:
            print(f"Experiment {experiment['name']} failed: {e}")
            continue
    
    # Demonstrate quick intervention test
    print(f"\nRunning quick intervention test...")
    
    try:
        quick_results = intervener.quick_intervention_test(
            input_prompt="The weather is nice today because the sun is shining.",
            intervention_indices=[223621],  # Causality feature
            intervention_values=[0.0, 1.0, 5.0, 10.0]
        )
        
        print(f"Quick test complete!")
        print(f"\nQuick test results:")
        for value, output in quick_results.items():
            print(f"   - {value}: {output[:80]}...")
        
    except Exception as e:
        print(f"Quick test failed: {e}")
    
    print(f"\nAll intervention experiments complete!")
    print(f"Results saved in: {output_dir}")
    print(f"Tip: Compare the ablation, enhancement, and control outputs to see the effects!")
    
    return 0


if __name__ == "__main__":
    exit(main())