"""
Run one factor graph's ladder sweeps through the C test entries.

The plain sweep (`ladder_sweep.c`) and the correlation-patched one
(`ladder_sweep_patched.c`) on a `loss.graph.FactorGraph`, every column live (no
shot view), with the pairs' message state kept across patched steps.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt


class GraphSweeps:
    """
    The kernel's view of one factor graph, every wire and column live.

    Attributes:
        graph: The factor graph (`loss.graph.FactorGraph`).
        patch: `patch_graph.shot_patch_graph`'s pair for its correlated pairs
            (None without), its message state carried across `patched` calls.

    """

    def __init__(self, g: Any, active: npt.ArrayLike | None = None) -> None:
        """
        Args:
            g: The factor graph.
            active: bool `[n_pair]` the active pairs; None: every pair.

        """
        from alg_decoder.cpu.kernels.ladder_graph import (
            GRAPH_ARRAYS,
            ladder_graph,
            sweep_scratch,
        )
        from alg_decoder.cpu.kernels.patch_graph import shot_patch_graph

        widths = (g.max_rounds, g.max_members, g.max_dummy)
        self.graph = g
        self._lg = ladder_graph({k: getattr(g, k) for k in GRAPH_ARRAYS}, *widths)
        self._scratch = sweep_scratch(*widths)
        self.patch = shot_patch_graph(g.corr, active) if g.corr is not None else None

    def plain(
        self, lam_chk: npt.ArrayLike, lam_lad: npt.ArrayLike | None = None
    ) -> npt.NDArray[np.float32]:
        """One plain sweep (`ladder_sweep_all`)."""
        from alg_decoder.cpu.kernels.checkserial_bp import ladder_sweep

        return ladder_sweep(self._lg, lam_chk, self._lad(lam_lad), self._scratch)

    def patched(
        self,
        lam_chk: npt.ArrayLike,
        lam_lad: npt.ArrayLike | None = None,
        *,
        with_patches: bool = True,
    ) -> npt.NDArray[np.float32]:
        """
        One flooding step of the patched sweep (`ladder_patch_sweep`); without
        patches, its plain statements.
        """
        from alg_decoder.cpu.kernels.checkserial_bp import ladder_patch_sweep

        return ladder_patch_sweep(
            self._lg,
            lam_chk,
            self._lad(lam_lad),
            self._scratch,
            self.patch if with_patches else None,
        )

    def _lad(self, lam_lad: npt.ArrayLike | None) -> npt.ArrayLike:
        return np.zeros(self.graph.num_mech, np.float32) if lam_lad is None else lam_lad


__all__ = ["GraphSweeps"]
