"""
Run decoder evaluations from Hydra configs, locally or on Modal.

Importing the package sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless
the environment sets it; torch reads it once, when it initializes CUDA.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
