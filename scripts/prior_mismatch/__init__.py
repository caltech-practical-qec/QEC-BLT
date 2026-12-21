"""
The linear approximation DEM against the exact model of a shot, and what the
difference costs the decoder.

Per shot with known losses (`losses`), the study compares the shot's exact DEM
(`truth`) with the decoder's (`model`) class by class modulo a gauge (`gauge`,
`divergence`, `census`), and decodes the shot under per-shot priors (`oracle`,
`decode`, `fallback`), every arm scored on the same shots (`score`, `stats`).
The entry points run as modules from the repository root.
"""
