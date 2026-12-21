"""
The `DemMap`: everything the gates fix, built once per circuit structure.

`DemMap.context` turns it into a `DemContext` at any noise point under either
loss model. `save` and `load` keep it in one npz.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from alg_decoder.dem_tools.circuit_to_map.circuit import Noise
from alg_decoder.dem_tools.circuit_to_map.ladder import OPTIONAL, Ladder
from alg_decoder.dem_tools.circuit_to_map.locations import Locations
from alg_decoder.dem_tools.circuit_to_map.loss_mechanisms import LossMechanisms
from alg_decoder.dem_tools.circuit_to_map.pauli import PauliMap

if TYPE_CHECKING:
    import os

    import stim

    from alg_decoder.dem_tools.context import DemContext

FORMAT = "dem_map/2"  # /2: mechanism-named fields and the unheralded counts
_SPARSE = ("A", "H_P", "L_P", "H_loss", "L_loss")
#: Where `Locations`' counts are kept in a saved map: its `meta`.
_COUNTS = ("num_measurements", "num_unheralded", "num_unheralded_affecting")
#: The noise fields' names in a saved map.
_NOISE_KEYS = {"p_pauli": "p_pauli0", "p_I": "p_I0", "p_II": "p_II0"}


@dataclass(eq=False)
class DemMap:
    """
    One circuit structure's DEM map.

    Attributes:
        meta: `structure_hash` (`circuit.structure_hash`), `lost_readout`,
            `commute`, and `anti_commons` when on.
        pauli: The Pauli map.
        locations: The loss slots, locations and measurements.
        loss_mechanisms: The loss mechanisms and location -> mechanism edges.
        ladder: Every wire's procedural ladder.
        corr_loc: int32 `[n_pair, 2]`: each `II_ERROR` pair's two locations.
        erased: int64 `[n_erased]`: the readouts compiled with a conjugate reset.
        noise: The noise of the circuit the map was built from.

    """

    meta: dict[str, Any]
    pauli: PauliMap
    locations: Locations
    loss_mechanisms: LossMechanisms
    ladder: Ladder
    corr_loc: npt.NDArray[np.int32]
    erased: npt.NDArray[np.int64]
    noise: Noise

    def context(
        self,
        circuit: stim.Circuit | str | os.PathLike[str] | None = None,
        *,
        p_pauli: npt.ArrayLike | None = None,
        p_I: npt.ArrayLike | None = None,
        p_II: npt.ArrayLike | None = None,
        model: str = "ladder",
    ) -> DemContext:
        """
        Build the context at a noise point (`map_to_context.map_to_context`).

        Args:
            circuit: A circuit with the map's structure (checked by structure
                hash) whose noise to use; None to use the arrays below.
            p_pauli: Per Pauli component, its disjoint probability; None: the
                map's own.
            p_I: Per `I_ERROR` target, its loss probability; None: the map's
                own.
            p_II: Per `II_ERROR` pair, its pair-loss probability; None: the
                map's own.
            model: The loss model, "ladder" or "linear".

        Returns:
            The context, stamped with `circuit`'s sha256 when `circuit` is
            given.

        """
        from alg_decoder.dem_tools.map_to_context import map_to_context

        return map_to_context(
            self, circuit, p_pauli=p_pauli, p_I=p_I, p_II=p_II, model=model
        )

    def arrays(self) -> dict[str, Any]:
        """
        Collect every array of the map under its saved name.

        Returns:
            The parts' fields side by side, sparse matrices included; the noise
            as `p_pauli0` / `p_I0` / `p_II0`.

        """
        out: dict[str, Any] = {}
        out.update(self.pauli._asdict())
        out.update(self.locations.arrays())
        out.update(self.loss_mechanisms._asdict())
        # an empty optional ladder field is left out (`ladder.OPTIONAL`)
        out.update(
            (k, v)
            for k, v in self.ladder._asdict().items()
            if k not in OPTIONAL or len(v)
        )
        out["corr_loc"] = self.corr_loc
        out["erased"] = self.erased
        for field, key in _NOISE_KEYS.items():
            out[key] = getattr(self.noise, field)
        return out

    def save(self, path: str | os.PathLike[str]) -> None:
        """
        Save the map in one compressed npz (format `FORMAT`).

        Sparse matrices are stored as CSC parts (`A` as CSR), the location
        counts in `meta`.

        Args:
            path: The file to write.

        """
        meta = dict(self.meta)
        for k in _COUNTS:
            meta[k] = int(getattr(self.locations, k))
        out: dict[str, Any] = {
            "format": np.array(FORMAT),
            "meta": np.array(json.dumps(meta)),
        }
        for k, v in self.arrays().items():
            if k in _SPARSE:
                v = v.tocsc() if k != "A" else v.tocsr()
                for part in ("data", "indices", "indptr", "shape"):
                    out[f"{k}__{part}"] = np.asarray(getattr(v, part))
            else:
                out[k] = np.asarray(v)
        np.savez_compressed(path, **out)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> DemMap:
        """
        Load a map saved by `save`.

        Args:
            path: The npz file.

        Returns:
            The map.

        Raises:
            ValueError: If the file is not a `FORMAT` file or its fields are not
                a `DemMap`'s.

        """
        with np.load(path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        if str(d.pop("format")) != FORMAT:
            raise ValueError(f"{path} is not a {FORMAT} file")
        meta = json.loads(str(d.pop("meta")))
        for k in _SPARSE:
            parts = [d.pop(f"{k}__{p}") for p in ("data", "indices", "indptr", "shape")]
            kind = sp.csr_matrix if k == "A" else sp.csc_matrix
            d[k] = kind(tuple(parts[:3]), shape=tuple(parts[3]))

        location_arrays = [f for f in Locations._fields if f not in _COUNTS]
        expected = (
            set(PauliMap._fields)
            | set(location_arrays)
            | set(LossMechanisms._fields)
            | (set(Ladder._fields) - set(OPTIONAL))
            | {"corr_loc", "erased"}
            | set(_NOISE_KEYS.values())
        )
        missing = sorted(expected - set(d))
        unknown = sorted(set(d) - expected - set(OPTIONAL))
        if missing or unknown:
            raise ValueError(
                f"{path} does not hold a DemMap's fields (missing {missing}, "
                f"unknown {unknown}): it was saved by other code; rebuild the map"
            )

        counts: dict[str, Any] = {k: int(meta.pop(k)) for k in _COUNTS}
        return cls(
            meta=meta,
            pauli=PauliMap(**{f: d[f] for f in PauliMap._fields}),
            locations=Locations(**{f: d[f] for f in location_arrays}, **counts),
            loss_mechanisms=LossMechanisms(**{f: d[f] for f in LossMechanisms._fields}),
            ladder=Ladder(**{f: d[f] for f in Ladder._fields if f in d}),
            corr_loc=d["corr_loc"],
            erased=d["erased"],
            noise=Noise(**{f: d[k] for f, k in _NOISE_KEYS.items()}),
        )
