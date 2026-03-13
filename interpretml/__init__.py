"""
InterpretML-Toolkit
Model explainability framework integrating SHAP into ML architectures.
"""

from .explainer import ModelExplainer
from .gradcam import GradCAM
from .drift import DriftDetector
from .report import ReportGenerator
from .visualize import InterpretVisualizer

__version__ = "1.0.0"
__all__ = [
    "ModelExplainer",
    "GradCAM", 
    "DriftDetector",
    "ReportGenerator",
    "InterpretVisualizer",
]
