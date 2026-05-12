"""
TRM (Tiny Recursive Model) and trainer.

Based on the simplified fixed-step recursion variant inspired by:
Jolicoeur-Martineau, "Less is More: Recursive Reasoning with Tiny Networks"
(arXiv:2510.04871).
"""

from .model import TRM
from .train import TRMTrainer

__all__ = ["TRM", "TRMTrainer"]
