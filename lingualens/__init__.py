"""
LinguaLens: A toolkit for linguistic feature analysis using Sparse Autoencoders

This library provides tools for analyzing linguistic features in large language models
using Sparse Autoencoders (SAEs), including feature extraction, cross-layer analysis,
bilingual comparison, visualization, and model intervention.
"""

__version__ = "0.1.0"
__author__ = "Yi Jing"

from .metrics import compute_ps_pn_frc, compute_layer_stats

__all__ = [
    "LinguisticAnalyzer",
    "CrossLayerAnalyzer", 
    "BilingualAnalyzer",
    "Visualizer",
    "Intervener",
    "compute_ps_pn_frc",
    "compute_layer_stats",
]


def __getattr__(name):
    if name == "LinguisticAnalyzer":
        from .analyzer import LinguisticAnalyzer

        return LinguisticAnalyzer
    if name == "CrossLayerAnalyzer":
        from .crosslayer import CrossLayerAnalyzer

        return CrossLayerAnalyzer
    if name == "BilingualAnalyzer":
        from .bilingual import BilingualAnalyzer

        return BilingualAnalyzer
    if name == "Visualizer":
        from .visualizer import Visualizer

        return Visualizer
    if name == "Intervener":
        from .intervener import Intervener

        return Intervener
    raise AttributeError(f"module 'lingualens' has no attribute {name!r}")
