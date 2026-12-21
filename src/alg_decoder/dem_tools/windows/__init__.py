"""
Sliding-window decoding problems: a circuit's windows, window DEMs and kinds.

The windows are QEC-Atom's, over its units (`alg_decoder.problem.unit_layout`).
Each window commits the mechanisms whose earliest detector it holds and hands an
imprint to the next. `alg_decoder.window.AlgWindowDecoder` decodes on a template
plan (`alg_decoder.problem.window_problem`), one decoder per window kind.
"""
