"""
HRM (Hierarchical Reasoning Model) and trainer.

Architecture inspired by Wang et al., "Hierarchical Reasoning Model"
(arXiv:2506.21734), implemented in a simplified fixed-step form.
"""

from .model import HRM
from .train import HRMTrainer

__all__ = ["HRM", "HRMTrainer"]
