"""Validation modules for JAMMA.

This package contains utilities for validating JAMMA output:
- tolerances: Configurable tolerance thresholds for different value types
- compare: Numerical comparison utilities with tolerance configuration
"""

from jamma.validation.compare import (
    AssocComparisonResult,
    AssocDataset,
    ComparisonResult,
    compare_arrays,
    compare_assoc_results,
    compare_kinship_matrices,
    load_assoc,
    load_gemma_assoc,
    load_gemma_kinship,
)
from jamma.validation.tolerances import LambdaBoundaryPolicy, ToleranceConfig

__all__ = [
    "AssocComparisonResult",
    "AssocDataset",
    "ComparisonResult",
    "LambdaBoundaryPolicy",
    "ToleranceConfig",
    "compare_arrays",
    "compare_assoc_results",
    "compare_kinship_matrices",
    "load_assoc",
    "load_gemma_assoc",
    "load_gemma_kinship",
]
