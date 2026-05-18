"""
MPT: Multi-Perspective Transformer

A transformer-based feature generation framework that learns multiple
complementary perspectives over tabular data features.
"""

from .model import MPT
from .loss import MultiPerspectiveLoss, diversity_loss
from .data import SimpleDataset, preprocess, load_datasets

__all__ = [
    "MPT",
    "MultiPerspectiveLoss",
    "diversity_loss",
    "SimpleDataset",
    "preprocess",
    "load_datasets",
]
