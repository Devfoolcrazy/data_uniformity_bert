"""
Data Uniformity Visualization Package

This package provides tools for analyzing and visualizing the uniformity of text datasets
based on embedding representations.
"""

__version__ = "0.1.0"
__author__ = "Rély"
__email__ = "remy.lefebvre@ima.eu"

from .data_loader import DataLoader, TextDataset
from .embedder import Embedder
from .uniformity_analyzer import UniformityAnalyzer
from .visualizer import Visualizer

__all__ = ["DataLoader", "TextDataset", "Embedder", "UniformityAnalyzer", "Visualizer"]
