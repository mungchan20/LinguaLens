"""
Model intervention module for linguistic feature manipulation.

This module provides functionality to perform intervention experiments
on language models using SAE activations, including ablation and enhancement.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

try:
    import torch
except ImportError:  # pragma: no cover - exercised in lightweight test envs
    torch = None

try:
    from opensae.transformer_with_sae import TransformerWithSae, InterventionConfig
    from opensae import OpenSae
except ImportError:  # pragma: no cover - exercised in lightweight test envs
    TransformerWithSae = Any
    InterventionConfig = Any
    OpenSae = None

from .utils import save_json_results, setup_tokenizer, get_available_device, ProgressLogger


class Intervener:
    """
    Intervener for linguistic feature manipulation experiments.
    
    This class provides functionality to perform ablation and enhancement
    experiments on specific linguistic features using SAE interventions.
    """
    
    def __init__(
        self,
        model_path: str,
        sae_path: str,
        device: Optional[str] = None
    ):
        """
        Initialize the intervener.
        
        Args:
            model_path: Path to the base language model
            sae_path: Path to the SAE model for intervention
            device: Device to use for computation (auto-detected if None)
        """
        self.model_path = model_path
        self.sae_path = sae_path
        self.device = device or get_available_device()
        self.tokenizer = setup_tokenizer(model_path)
        
        # Load models
        self._load_models()
    
    def _load_models(self):
        """Load SAE and transformer models."""
        if not os.path.exists(self.sae_path):
            raise FileNotFoundError(f"SAE model not found: {self.sae_path}")
        if OpenSae is None:
            raise ImportError("opensae is required to run intervention experiments")
        
        print(f"Loading SAE from {self.sae_path}")
        sae = OpenSae.from_pretrained(self.sae_path)
        
        print(f"Loading transformer model from {self.model_path}")
        self.model = TransformerWithSae(self.model_path, sae, self.device)
        
        print("Models loaded successfully!")
    
    def run_intervention_experiment(
        self,
        input_prompt: str,
        intervention_indices: List[int],
        output_path: str,
        num_generations: int = 10,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        experiment_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Run a complete intervention experiment with ablation, enhancement, and control.
        
        Args:
            input_prompt: Input prompt for generation
            intervention_indices: List of base vector indices to intervene on
            output_path: Path to save experiment results
            num_generations: Number of generations per condition
            max_new_tokens: Maximum tokens to generate
            temperature: Generation temperature
            experiment_name: Optional experiment name
            
        Returns:
            Experiment results dictionary
        """
        experiment_results = {
            "experiment_name": experiment_name or "intervention_experiment",
            "input_prompt": input_prompt,
            "intervention_indices": intervention_indices,
            "num_generations": num_generations,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "conditions": {
                "ablation": [],
                "enhancement": [],
                "control": []
            }
        }
        
        # Create output directory
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Open output file for writing
        with open(output_file, "w", encoding="utf-8") as out_file:
            out_file.write(f"Experiment: {experiment_results['experiment_name']}\n\n")
            out_file.write(f"[INPUT PROMPT]: {input_prompt}\n\n")
            out_file.write(f"[INTERVENTION INDICES]: {intervention_indices}\n\n")
        
        progress = ProgressLogger(num_generations * 3, "Running intervention experiment")
        
        for generation in range(1, num_generations + 1):
            print(f"Starting generation {generation}...")
            
            inputs = self.tokenizer(input_prompt, return_tensors="pt").to(self.device)
            
            # Get baseline features for reference
            features, _ = self.model(return_features=True, **inputs)
            
            generation_results = {
                "generation": generation,
                "ablation": None,
                "enhancement": None, 
                "control": None
            }
            
            with open(output_file, "a", encoding="utf-8") as out_file:
                out_file.write(f"--- Generation {generation} ---\n")
                
                # Ablation: set intervention indices to 0
                ablation_config = InterventionConfig(
                    intervention=True,
                    intervention_mode="set",
                    intervention_indices=intervention_indices,
                    intervention_value=0.0,
                    prompt_only=False,
                )
                self.model.update_intervention_config(ablation_config)
                
                ablation_output = self._generate_with_intervention(
                    inputs, max_new_tokens, temperature
                )
                generation_results["ablation"] = ablation_output
                
                out_file.write("[Ablation (set value=0)]:\n")
                out_file.write(ablation_output + "\n\n")
                progress.update()
                
                # Enhancement: set intervention indices to higher value
                enhancement_config = InterventionConfig(
                    intervention=True,
                    intervention_mode="set",
                    intervention_indices=intervention_indices,
                    intervention_value=10.0,
                    prompt_only=False,
                )
                self.model.update_intervention_config(enhancement_config)
                
                enhancement_output = self._generate_with_intervention(
                    inputs, max_new_tokens, temperature
                )
                generation_results["enhancement"] = enhancement_output
                
                out_file.write("[Enhancement (set value=10)]:\n")
                out_file.write(enhancement_output + "\n\n")
                progress.update()
                
                # Control: multiply by 1 (no change)
                control_config = InterventionConfig(
                    intervention=True,
                    intervention_mode="multiply",
                    intervention_indices=intervention_indices,
                    intervention_value=1.0,
                    prompt_only=False,
                )
                self.model.update_intervention_config(control_config)
                
                control_output = self._generate_with_intervention(
                    inputs, max_new_tokens, temperature
                )
                generation_results["control"] = control_output
                
                out_file.write("[Control (multiply value=1)]:\n")
                out_file.write(control_output + "\n\n")
                progress.update()
            
            # Store results
            experiment_results["conditions"]["ablation"].append(ablation_output)
            experiment_results["conditions"]["enhancement"].append(enhancement_output)
            experiment_results["conditions"]["control"].append(control_output)
            
            print(f"Generation {generation} completed and written to {output_file}.")
        
        progress.finish()
        
        # Save structured results
        results_json_path = output_file.with_name(f"{output_file.stem}_results.json")
        save_json_results(experiment_results, str(results_json_path))
        
        print(f"\n✅ Experiment complete! Results saved to {output_file}")
        print(f"Structured results saved to {results_json_path}")
        
        return experiment_results
    
    def _generate_with_intervention(
        self,
        inputs: Dict[str, Any],
        max_new_tokens: int,
        temperature: float
    ) -> str:
        """
        Generate text with current intervention configuration.
        
        Args:
            inputs: Tokenized inputs
            max_new_tokens: Maximum new tokens to generate
            temperature: Generation temperature
            
        Returns:
            Generated text
        """
        try:
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True if temperature > 0 else False,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            output_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            return output_text
            
        except Exception as e:
            return f"[GENERATION ERROR]: {str(e)}"
    
    def batch_intervention_experiments(
        self,
        input_files: List[str],
        intervention_configs: List[Dict[str, Any]],
        output_dir: str,
        num_generations: int = 5
    ) -> Dict[str, Any]:
        """
        Run multiple intervention experiments in batch.
        
        Args:
            input_files: List of paths to input prompt files
            intervention_configs: List of intervention configuration dicts
            output_dir: Directory for output files
            num_generations: Number of generations per experiment
            
        Returns:
            Batch experiment results
        """
        os.makedirs(output_dir, exist_ok=True)
        
        batch_results = {
            "total_experiments": len(input_files) * len(intervention_configs),
            "successful_experiments": 0,
            "failed_experiments": 0,
            "experiment_summaries": {}
        }
        
        progress = ProgressLogger(
            len(input_files) * len(intervention_configs),
            "Batch intervention experiments"
        )
        
        for input_file in input_files:
            # Load input prompt
            with open(input_file, "r", encoding="utf-8") as f:
                input_prompt = f.read().strip()
            
            input_name = os.path.splitext(os.path.basename(input_file))[0]
            
            for config in intervention_configs:
                try:
                    experiment_name = f"{input_name}_{config['name']}"
                    output_path = os.path.join(output_dir, f"{experiment_name}.txt")
                    
                    results = self.run_intervention_experiment(
                        input_prompt=input_prompt,
                        intervention_indices=config["intervention_indices"],
                        output_path=output_path,
                        num_generations=num_generations,
                        max_new_tokens=config.get("max_new_tokens", 100),
                        temperature=config.get("temperature", 1.0),
                        experiment_name=experiment_name
                    )
                    
                    batch_results["experiment_summaries"][experiment_name] = {
                        "input_file": input_file,
                        "config": config,
                        "output_path": output_path,
                        "status": "success"
                    }
                    
                    batch_results["successful_experiments"] += 1
                    progress.update()
                    
                except Exception as e:
                    print(f"⚠️ Failed experiment {experiment_name}: {e}")
                    
                    batch_results["experiment_summaries"][experiment_name] = {
                        "input_file": input_file,
                        "config": config,
                        "status": "failed",
                        "error": str(e)
                    }
                    
                    batch_results["failed_experiments"] += 1
                    progress.update()
        
        progress.finish()
        
        # Save batch summary
        summary_path = os.path.join(output_dir, "batch_intervention_summary.json")
        from .utils import save_json_results
        save_json_results(batch_results, summary_path)
        
        print(f"\nBatch intervention complete! Summary saved to {summary_path}")
        
        return batch_results
    
    def quick_intervention_test(
        self,
        input_prompt: str,
        intervention_indices: List[int],
        intervention_values: List[float] = [0.0, 1.0, 5.0, 10.0]
    ) -> Dict[str, str]:
        """
        Quick test of different intervention values.
        
        Args:
            input_prompt: Input prompt for generation
            intervention_indices: Base vector indices to intervene on
            intervention_values: List of intervention values to test
            
        Returns:
            Dictionary mapping intervention values to generated outputs
        """
        results = {}
        
        inputs = self.tokenizer(input_prompt, return_tensors="pt").to(self.device)
        
        for value in intervention_values:
            config = InterventionConfig(
                intervention=True,
                intervention_mode="set",
                intervention_indices=intervention_indices,
                intervention_value=value,
                prompt_only=False,
            )
            
            self.model.update_intervention_config(config)
            
            output = self._generate_with_intervention(inputs, max_new_tokens=50, temperature=0.7)
            results[f"value_{value}"] = output
            
            print(f"Intervention value {value}: {output[:100]}...")
        
        return results
