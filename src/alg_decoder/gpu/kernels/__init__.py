"""
CUDA kernels of the GPU decoders (`cuda/*.cuh`), assembled into modules and
compiled at runtime by cupy, and the code that launches the loss sweep.

Importing any of these modules needs no GPU: cupy is imported where a module is
compiled or an array uploaded.
"""
