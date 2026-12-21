"""
The linear approximation DEM ("our model"), read off the decoder's `DemContext`.

The Pauli mechanisms are the lossless circuit's, at its priors. A loss opens
the gauge mechanisms (p = 1/2) of its loss LOCATION, on the WIRE of the
measurement that heralds it (`alg_decoder.dem_tools.circuit_to_map`). A shot's
locations are its first loss on each wire; its gauge is the span of their
mechanisms, and our model of the shot is the Pauli mechanisms modulo that span.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from typing import Any

import numpy as np
import numpy.typing as npt
import stim

from scripts.prior_mismatch.gauge import GaugeSpan


@dataclasses.dataclass(frozen=True)
class OurModel:
    """
    The decoder's model of one circuit.

    Attributes:
        sig: every mechanism's signature (`gauge`), the Pauli ones first, in
            the context's mechanism order.
        num_pauli: the number of Pauli mechanisms.
        pauli_p: float64 `[n_pauli]` their probabilities.
        target_loc: int64 `[n_slot]` each loss slot's location (-1: its atom
            is never measured afterwards).
        loc_meas: int64 `[n_loc]` each location's heralding measurement.
        loc_mechs: per location, its mechanisms (indices into `sig`).

    """

    sig: tuple[int, ...]
    num_pauli: int
    pauli_p: npt.NDArray[np.float64]
    target_loc: npt.NDArray[np.int64]
    loc_meas: npt.NDArray[np.int64]
    loc_mechs: tuple[tuple[int, ...], ...]

    @classmethod
    def of(cls, ctx: Any, circuit: stim.Circuit) -> OurModel:
        """
        Read our model of `circuit` from its `DemContext`.

        Args:
            ctx: the circuit's `alg_decoder.dem_tools.context.DemContext`.
            circuit: the noisy circuit the context was built from.

        Returns:
            The model.

        Raises:
            NotImplementedError: If a loss mechanism is not a gauge one.
            ValueError: If the context's locations are not the circuit's.

        """
        from alg_decoder.dem_tools import context as dem_context
        from alg_decoder.dem_tools.circuit_to_map import circuit as dem_circuit
        from alg_decoder.dem_tools.circuit_to_map import locations as dem_locations

        if (np.asarray(ctx.mech_kind) != dem_context.KIND_GAUGE).any() or (
            np.asarray(ctx.edge_probs) != dem_context.GAUGE_P
        ).any():
            raise NotImplementedError(
                "a loss mechanism that is not a gauge one (p = 1/2): the "
                "comparison carries only the gauge of a loss"
            )
        locs = dem_locations.locations(dem_circuit.read(circuit))
        if not np.array_equal(locs.loc_meas, np.asarray(ctx.loc_meas)):
            raise ValueError("the context's loss locations are not the circuit's")
        n_p, n_det = int(ctx.num_mech_pauli), int(ctx.num_detectors)
        H, L = ctx.H_csr.tocsc(), ctx.L_csr.tocsc()
        sig = []
        for j in range(H.shape[1]):
            s = 0
            for d in H.indices[H.indptr[j] : H.indptr[j + 1]]:
                s |= 1 << int(d)
            for k in L.indices[L.indptr[j] : L.indptr[j + 1]]:
                s |= 1 << (n_det + int(k))
            sig.append(s)
        start, end = np.asarray(ctx.loc_mech_start), np.asarray(ctx.loc_mech_end)
        edge = np.asarray(ctx.mech_of_edge, dtype=np.int64) + n_p
        return cls(
            sig=tuple(sig),
            num_pauli=n_p,
            pauli_p=np.asarray(ctx.pauli_p, dtype=np.float64),
            target_loc=np.asarray(locs.target_loc, dtype=np.int64),
            loc_meas=np.asarray(locs.loc_meas, dtype=np.int64),
            loc_mechs=tuple(
                tuple(edge[a:b].tolist()) for a, b in zip(start, end, strict=True)
            ),
        )

    def locations_of(self, lost_slots: npt.ArrayLike) -> npt.NDArray[np.int64]:
        """
        Give a shot's locations: its first loss on each wire.

        Args:
            lost_slots: the slots at which the shot loses an atom
                (`losses.LossSites.lost_slots`).

        Returns:
            The locations, sorted.

        """
        loc = self.target_loc[np.asarray(lost_slots, dtype=np.int64)]
        loc = np.unique(loc[loc >= 0])
        # a wire's locations are contiguous and in time order
        _, first = np.unique(self.loc_meas[loc], return_index=True)
        return loc[first]

    def lost_readouts(self, locs: npt.ArrayLike) -> npt.NDArray[np.int64]:
        """The measurements the locations `locs` lose, sorted."""
        return np.sort(self.loc_meas[np.asarray(locs, dtype=np.int64)])

    def gauge(self, locs: npt.ArrayLike) -> GaugeSpan:
        """The span of the mechanisms the locations `locs` open."""
        return GaugeSpan(
            self.sig[m] for k in np.asarray(locs).tolist() for m in self.loc_mechs[k]
        )

    def classes(self, span: GaugeSpan) -> dict[int, list[int]]:
        """
        Group the Pauli mechanisms by signature modulo `span`.

        Args:
            span: a shot's gauge.

        Returns:
            Reduced signature -> its Pauli mechanisms; the mechanisms in the
            gauge's span under 0.

        """
        out: dict[int, list[int]] = defaultdict(list)
        lead = span.lead_mask
        for j in range(self.num_pauli):
            s = self.sig[j]
            out[span.reduce(s) if s & lead else s].append(j)
        return out

    def merged(self, classes: dict[int, list[int]]) -> tuple[dict[int, float], float]:
        """
        Combine each class's mechanisms as independent events (`gauge.merge`'s
        result for our Pauli mechanisms, from `classes`).

        Args:
            classes: the Pauli mechanisms by reduced signature.

        Returns:
            Reduced signature -> probability, and the probability in the gauge's
            span.

        """
        out = {}
        for r, cols in classes.items():
            p = self.pauli_p[cols]
            out[r] = float(p[0]) if len(cols) == 1 else float(xor_all(p))
        return out, out.pop(0, 0.0)


def xor_all(p: npt.NDArray[np.float64]) -> float:
    """P(an odd number of independent events of probabilities `p` occur)."""
    return float((1.0 - np.prod(1.0 - 2.0 * p)) / 2.0)
