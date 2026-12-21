"""
Compile one loss DEM per location, the expensive step of stage 1.

Per location: splice the loss into the noiseless circuit (`splice`), compile
its stim DEM, give its gauge (p = 1/2) errors a basis consistent along the
wire (`_canonical_gauge`), and prepend a baseline error (p = 1) if the
all-zero reference moves. Noise-independent.
"""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Iterable
from multiprocessing import Pool
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt
import stim

from alg_decoder.dem_tools.circuit_to_map.splice import Splicer
from alg_decoder.dem_tools.context import BASELINE_P
from alg_decoder.dem_tools.context import GAUGE_P as GAUGE

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.locations import Locations

    #: An error's (sorted detectors, sorted observables).
    Signature = tuple[tuple[int, ...], tuple[int, ...]]
    #: One row of a location's loss DEM: an error's signature and probability.
    Row = tuple[Signature, float]

#: How a loss DEM models a lost measurement, which the data record as 0. The
#: model is the basis a lost readout is reset in before compiling:
#:
#: - `"erase_determined"` (default): the conjugate basis (an erasure) for the
#:   readouts the detectors determine (`erased_readouts`), the measured basis
#:   elsewhere. A determined readout reset in the measured basis would show
#:   every Pauli fault that reached it shifted by its flip, which no
#:   mechanism explains; erased, the flip is a gauge error.
#: - `"zeroed"`: the measured basis everywhere.
LOST_READOUT = ("erase_determined", "zeroed")
DEFAULT_LOST_READOUT = "erase_determined"


def erased_readouts(flat: stim.Circuit) -> frozenset[int]:
    """
    Find the measurements that are a GF(2) parity of detectors.

    Args:
        flat: Flattened circuit, SWAPs relabeled.

    Returns:
        The determined measurements' indices.

    """
    rows: dict[int, int]
    n_meas, rows = 0, {}

    def reduce(v: int) -> int:
        while v and v.bit_length() - 1 in rows:
            v ^= rows[v.bit_length() - 1]
        return v

    for ins in flat:
        if ins.name == "DETECTOR":
            v = 0
            for t in ins.targets_copy():
                if t.is_measurement_record_target:
                    v ^= 1 << (n_meas + t.value)
            if v := reduce(v):
                rows[v.bit_length() - 1] = v
        elif stim.gate_data(ins.name).produces_measurements:
            n_meas += len(ins.target_groups())
    return frozenset(m for m in range(n_meas) if not reduce(1 << m))


class _Worker(NamedTuple):
    """
    The per-process state of `_compile_wire` (`_init_worker`).

    Attributes:
        splicer: The circuit's single-loss splicer.
        num_detectors: Number of detectors.
        num_observables: Number of observables.
        ref_dets: bool `[num_detectors]`: detector values of all-zero
            measurements, no loss.
        ref_obs: bool `[num_observables]`: observable values of the same.

    """

    splicer: Splicer
    num_detectors: int
    num_observables: int
    ref_dets: npt.NDArray[np.bool_]
    ref_obs: npt.NDArray[np.bool_]


_W: _Worker | None = None  # this process's, set by `_init_worker`


def _zeros(circuit: stim.Circuit, separate: bool) -> Any:
    """
    Convert all-zero measurements to detector (and, with `separate`,
    observable) values, as stim's converter returns them.
    """
    shots = np.zeros((1, circuit.num_measurements), bool)
    m2d = circuit.compile_m2d_converter()
    return m2d.convert(measurements=shots, separate_observables=separate)


def _init_worker(flat: stim.Circuit) -> None:
    global _W
    dets, obs = _zeros(flat, True)
    _W = _Worker(
        Splicer(flat), flat.num_detectors, flat.num_observables, dets[0], obs[0]
    )


def _canonical_gauge(
    listing: list[tuple[int, float]], carried: list[int]
) -> tuple[list[tuple[int, float]], list[int]]:
    """
    Rebase a location's gauge errors onto a basis consistent along the wire.

    `listing` is `[(vector, p)]`, vectors as int bitmasks over detectors then
    observables. stim lists an arbitrary basis of the gauge span; the ladder
    needs one gauge error to keep its signature across consecutive locations,
    so that it becomes one mechanism. The basis therefore prefers the previous
    location's vectors (`carried`) that still lie in this span, then extends
    with this location's own vectors, newest first. (An RREF basis would not
    do: neighboring spans differ, and their RREF bases need not share a
    vector.)

    Returns:
        The rows (non-gauge and kept gauge rows in stim's order, then the
        inherited vectors stim did not list) and the basis, to carry on.

    """

    # echelon table over GF(2), leading bit -> row; used only for span tests
    def reduce(table: dict[int, int], v: int) -> int:
        """`v` minus its component in the table's span: 0 iff in the span."""
        while v and v.bit_length() - 1 in table:
            v ^= table[v.bit_length() - 1]
        return v

    def add(table: dict[int, int], v: int) -> bool:
        """Extend the table by `v` if independent; returns whether it was."""
        v = reduce(table, v)
        if v:
            table[v.bit_length() - 1] = v
        return bool(v)

    def is_gauge(p: float) -> bool:
        return abs(p - GAUGE) < 1e-9

    gauge = [v for v, p in listing if is_gauge(p)]
    own_span: dict[int, int] = {}
    for v in gauge:
        add(own_span, v)

    kept_span: dict[int, int]
    keep: list[int]
    kept_span, keep = {}, []
    for v in carried:  # 1. inherit
        if reduce(own_span, v) == 0 and add(kept_span, v):
            keep.append(v)
    for v in reversed(gauge):  # 2. extend
        if add(kept_span, v):
            keep.append(v)
    for v in gauge:  # 3. check
        if reduce(kept_span, v):
            raise AssertionError("canonical_gauge: a generator left the kept span")

    rows: list[tuple[int, float]]
    emitted: set[int]
    kept, rows, emitted = set(keep), [], set()  # 4. emit
    for v, p in listing:
        if not is_gauge(p):
            rows.append((v, p))
        elif v in kept and v not in emitted:
            rows.append((v, GAUGE))
            emitted.add(v)
    for v in keep:
        if v not in emitted:
            rows.append((v, GAUGE))
            emitted.add(v)
    return rows, keep


def _split_index(d: int, num_detectors: int, obs: list[int]) -> int:
    """
    Map detector `d` of the spliced circuit to a bit index.

    The splice turned the observables into detectors at the ids `obs`; such a
    detector maps to `num_detectors` + its observable index, any other to its
    original detector index.
    """
    if d in obs:
        return num_detectors + obs.index(d)
    return d - sum(1 for o in obs if o < d)


def _compile_wire(
    task: tuple[int, int, list[int], bool],
) -> tuple[int, list[list[Row]]]:
    """
    Compile the loss DEMs of one measurement's locations, in time order.

    `task` is `(measurement, atom, its locations' layers, whether its readout
    reads 0)`. Returns the measurement and, per location, its rows
    `[((dets, obs), p)]` with p rounded to float32, baseline error first.
    """
    m, q, layers, zero = task
    w = cast(_Worker, _W)  # set by `_init_worker` before any call
    num_detectors, num_observables, obs = (
        w.num_detectors,
        w.num_observables,
        w.splicer.obs,
    )
    carried: list[int]
    out: list[list[Row]]
    carried, out = [], []
    for layer in layers:
        circ = w.splicer.build(int(layer), q, zero)
        full = _zeros(circ, False)[0]
        shift = np.concatenate(
            [np.delete(full, obs) ^ w.ref_dets, full[obs] ^ w.ref_obs]
        )
        rows = [(_mask(np.nonzero(shift)[0]), BASELINE_P)] if shift.any() else []
        listing: list[tuple[int, float]] = []
        dem = circ.detector_error_model(
            allow_gauge_detectors=True, approximate_disjoint_errors=True
        )
        for ins in dem.flattened():
            if ins.type != "error" or ins.args_copy()[0] == 0.0:
                continue
            ids = [t.val for t in ins.targets_copy() if t.is_relative_detector_id()]
            bits = [_split_index(d, num_detectors, obs) for d in ids]
            listing.append((_mask(bits), ins.args_copy()[0]))
        canon, carried = _canonical_gauge(listing, carried)
        # sparse: a bitmask over thousands of detectors would be ~1 kB a row
        out.append(
            [
                (_sig(v, num_detectors, num_observables), float(np.float32(p)))
                for v, p in rows + canon
            ]
        )
    return m, out


def _mask(bits: Iterable[int | np.integer[Any]]) -> int:
    v = 0
    for b in bits:
        v ^= 1 << int(b)
    return v


def _sig(v: int, num_detectors: int, num_observables: int) -> Signature:
    """Convert a bitmask to (sorted detectors, sorted observables)."""
    bits: list[int] = []
    while v:
        bits.append((v & -v).bit_length() - 1)
        v &= v - 1
    dets = tuple(b for b in bits if b < num_detectors)
    return dets, tuple(
        b - num_detectors
        for b in bits[len(dets) :]
        if b < num_detectors + num_observables
    )


def loss_dems(
    flat: stim.Circuit,
    locs: Locations,
    lost_readout: str = DEFAULT_LOST_READOUT,
    n_workers: int | None = None,
) -> tuple[list[list[Row]], npt.NDArray[np.int64]]:
    """
    Compile every location's loss DEM, a worker per wire.

    Args:
        flat: Flattened circuit, SWAPs relabeled.
        locs: Its locations.
        lost_readout: The lost-readout model, one of `LOST_READOUT`.
        n_workers: Processes for the wires; None or 0 uses every core. One
            worker (or fewer than two wires) compiles in this process.

    Returns:
        `(rows, erased)`: every location's rows `[((dets, obs), p)]`, and int64
        `[n_erased]`, the erased readouts in ascending order (empty under
        "zeroed").

    Raises:
        ValueError: If `lost_readout` is not one of `LOST_READOUT`.

    """
    if lost_readout not in LOST_READOUT:
        raise ValueError(f"lost_readout {lost_readout!r}: one of {LOST_READOUT}")
    erase = erased_readouts(flat) if lost_readout == "erase_determined" else frozenset()
    by_meas: dict[int, list[int]] = defaultdict(list)
    for li, m in enumerate(locs.loc_meas):
        by_meas[int(m)].append(li)
    tasks = [
        (
            m,
            int(locs.loc_qubit[ls[0]]),
            locs.loc_layer[ls].tolist(),
            m not in erase,
        )
        for m, ls in by_meas.items()
    ]
    rows: list[Any] = [None] * len(locs.loc_meas)
    n_workers = n_workers or os.cpu_count() or 1
    if n_workers == 1 or len(tasks) < 2:
        _init_worker(flat)
        results = list(map(_compile_wire, tasks))
    else:
        with Pool(n_workers, initializer=_init_worker, initargs=(flat,)) as pool:
            results = list(pool.imap_unordered(_compile_wire, tasks, chunksize=1))
    for m, per_loc in results:
        for li, r in zip(by_meas[m], per_loc):
            rows[li] = r
    return rows, np.asarray(sorted(erase), np.int64)
