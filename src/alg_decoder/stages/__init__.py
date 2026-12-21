"""
Stage kinds of a decoder cascade, and the one build that makes them runnable.

A stage is a kind (the algorithm) with its knobs and execution settings, as a
config states them (`config.StageConfig`); `build.build_stages` builds a
config's stages in cascade order, and `decoder.escalate` runs them.
"""
