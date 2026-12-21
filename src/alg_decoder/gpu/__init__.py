"""
BP and relay BP on the GPU: the BP decoder (`bp`, `bp_graph`, `bp_schedule`),
the relay decoder (`relay`, `relay_graph`, `relay_chunks`), the split decoder
(`split`), the cascade stage over any of them (`stage`), and their CUDA
(`kernels/`).

Importing a module here does not require a GPU: cupy is imported guarded and
checked only when a decoder is built.
"""
