"""
LinguaLens: A toolkit for linguistic feature analysis using Sparse Autoencoders

This library provides tools for analyzing linguistic features in large language models
using Sparse Autoencoders (SAEs), including feature extraction, cross-layer analysis,
bilingual comparison, visualization, and model intervention.
"""

__version__ = "0.1.0"
__author__ = "Yi Jing"

from .analyzer import LinguisticAnalyzer
from .crosslayer import CrossLayerAnalyzer  
from .bilingual import BilingualAnalyzer
from .visualizer import Visualizer
from .intervener import Intervener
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