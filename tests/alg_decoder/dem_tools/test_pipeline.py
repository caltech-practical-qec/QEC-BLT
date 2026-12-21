"""
The whole pipeline on Steane r3 with correlated loss: a map reused at another
noise point, loss slots against stim, a context saved and loaded without stim,
its stamps and twin pairs, and the builders' defaults.
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
import stim
from small_loss_circuits import steane_memory

from alg_decoder.dem_tools import build_map, cross_check_stim, store
from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap
from alg_decoder.dem_tools.context import (
    check_circuit,
    circuit_sha256,
    derive_twin_pairs,
)

REPO = Path(__file__).resolve().parents[3]


def _same(x: Any, y: Any) -> bool:
    if sp.issparse(x):
        return bool(x.shape == y.shape and (x != y).nnz == 0)
    if isinstance(x, np.ndarray):
        return bool(x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y))
    return bool(x == y)


@pytest.fixture(scope="module")
def circuit() -> stim.Circuit:
    return steane_memory(rounds=3, p3=5e-4)


@pytest.fixture(scope="module")
def maps(circuit: stim.Circuit) -> dict[bool, DemMap]:
    return {c: build_map(circuit, commute=c, n_workers=1) for c in (False, True)}


def test_a_map_serves_another_noise_point() -> None:
    a = steane_memory(rounds=3, p=1e-3, p3=5e-4, dep=1e-3)
    b = steane_memory(rounds=3, p=3e-3, p3=1e-3, dep=2e-3)
    via_map = build_map(a, n_workers=1).context(b)
    scratch = build_map(b, n_workers=1).context()
    # only `via_map` was given a circuit to stamp
    assert via_map.circuit_sha256 == circuit_sha256(b)
    assert all(
        _same(getattr(via_map, f.name), getattr(scratch, f.name))
        for f in dataclasses.fields(scratch)
        if f.name != "circuit_sha256"
    )


def test_a_map_refuses_a_circuit_with_another_observable(
    maps: dict[bool, DemMap], circuit: stim.Circuit
) -> None:
    """
    Only the noise probabilities may differ: a circuit whose record goes to
    another observable has another L, so the map refuses it.
    """
    text = str(circuit)
    assert text.count("OBSERVABLE_INCLUDE(0)") == 1
    other = stim.Circuit(text.replace("OBSERVABLE_INCLUDE(0)", "OBSERVABLE_INCLUDE(1)"))
    with pytest.raises(ValueError, match="build a map for it"):
        maps[False].context(other)


@pytest.mark.parametrize("commute", [False, True])
def test_every_slot_is_what_stim_compiles(
    maps: dict[bool, DemMap], circuit: stim.Circuit, commute: bool
) -> None:
    m = maps[commute]
    slots = range(len(m.locations.target_loc))
    assert cross_check_stim(m, m.context(), circuit, slots=slots) == 0


def test_the_general_context_is_self_contained(
    maps: dict[bool, DemMap], circuit: stim.Circuit, tmp_path: Path
) -> None:
    """
    Saved with `store`, and loaded in a fresh process with no map, circuit or
    other file, and without stim: the map's own context.
    """
    g = maps[True].context()
    store.save_context(tmp_path / "c.npz", g, circuit, note="x")
    back = store.load_dem_context(tmp_path / "c.npz", circuit, note="x")
    # built without a circuit, it is loaded stamped with the one it was saved with
    assert g.circuit_sha256 is None
    assert back.circuit_sha256 == circuit_sha256(circuit)
    assert all(
        _same(getattr(g, f.name), getattr(back, f.name))
        for f in dataclasses.fields(g)
        if f.name != "circuit_sha256"
    )
    code = (
        "import sys, numpy as np\n"
        "from alg_decoder.dem_tools.store import load_dem_context\n"
        f"c = load_dem_context({str(tmp_path / 'c.npz')!r})\n"
        "assert 'stim' not in sys.modules\n"
        "np.savez(sys.argv[1], member_p=c.member_p, corr_logF=c.corr_logF, "
        "round_ptr=c.round_ptr, cond_llr=c.cond_llr)\n"
    )
    # from `src/`, so `alg_decoder.dem_tools` imports installed or not
    subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "o.npz")],
        check=True,
        cwd=REPO / "src",
    )
    out = np.load(tmp_path / "o.npz")
    for k in ("member_p", "corr_logF", "round_ptr", "cond_llr"):
        assert np.array_equal(out[k], getattr(g, k))


def test_a_context_is_stamped_and_carries_its_twins(
    maps: dict[bool, DemMap], circuit: stim.Circuit
) -> None:
    """
    Built from a circuit, a context carries that circuit's sha256, its map's
    lost-readout model and its twin pairs; `check_circuit` refuses another
    circuit, and a context with no circuit stamp.
    """
    g = maps[True].context(circuit)
    assert g.circuit_sha256 == circuit_sha256(circuit)
    assert g.lost_readout == maps[True].meta["lost_readout"] == "erase_determined"
    assert g.twin_pairs is not None and len(g.twin_pairs)
    assert np.array_equal(g.twin_pairs, derive_twin_pairs(g))
    check_circuit(g, circuit)
    with pytest.raises(ValueError, match="a DEM describes one circuit"):
        check_circuit(g, steane_memory(rounds=4, p3=5e-4))
    with pytest.raises(ValueError, match="no circuit sha256"):
        check_circuit(maps[True].context(), circuit)


def test_a_file_without_twin_pairs_loads_with_them_derived(
    maps: dict[bool, DemMap], circuit: stim.Circuit, tmp_path: Path
) -> None:
    """
    A file without `ctx_twin_pairs` loads with them derived, equal to saved ones.
    """
    g = maps[True].context(circuit)
    store.save_context(tmp_path / "c.npz", g, circuit)
    with np.load(tmp_path / "c.npz") as z:
        arrays = {k: z[k] for k in z.files}
    assert np.array_equal(arrays.pop("ctx_twin_pairs"), g.twin_pairs)
    np.savez_compressed(tmp_path / "old.npz", **arrays)
    back = store.load_dem_context(tmp_path / "old.npz", circuit)
    assert back.twin_pairs is not None and back.twin_pairs.dtype == np.int64
    assert np.array_equal(back.twin_pairs, g.twin_pairs)


def test_a_context_is_saved_only_with_its_own_stamps(
    maps: dict[bool, DemMap], circuit: stim.Circuit, tmp_path: Path
) -> None:
    """The file's stamps are the context's: another circuit or model is refused."""
    g = maps[True].context(circuit)
    with pytest.raises(ValueError, match="another circuit"):
        store.save_context(tmp_path / "c.npz", g, steane_memory(rounds=4, p3=5e-4))
    with pytest.raises(ValueError, match="lost_readout stamp"):
        store.save_context(tmp_path / "c.npz", g, circuit, lost_readout="zeroed")


def test_every_builder_defaults_to_the_one_lost_readout_model() -> None:
    """
    Every DEM builder's default `lost_readout` equals
    `loss_dems.DEFAULT_LOST_READOUT`, also where it is written as a literal.
    """
    import inspect

    from alg_decoder.dem_tools import stim_to_context
    from alg_decoder.dem_tools.circuit_to_map import circuit_to_map, loss_dems

    for builder in (stim_to_context, circuit_to_map, loss_dems.loss_dems):
        default = inspect.signature(builder).parameters["lost_readout"].default
        assert default == loss_dems.DEFAULT_LOST_READOUT, builder.__qualname__
    assert loss_dems.DEFAULT_LOST_READOUT in loss_dems.LOST_READOUT


def test_a_map_built_with_no_commute_option_is_the_commuted_one(
    circuit: stim.Circuit, maps: dict[bool, DemMap]
) -> None:
    """
    The default merges a qubit's loss slots between barriers.

    `alg_decoder.problem.dem_map` passes no `commute`, so this default fixes the
    cached maps' locations; Steane r3 has fewer locations merged than not.
    """
    import inspect

    from alg_decoder.dem_tools import stim_to_context

    m = build_map(circuit, n_workers=1)
    assert m.meta["commute"] is True
    assert len(maps[True].locations.loc_meas) < len(maps[False].locations.loc_meas)
    for f in maps[True].locations._fields:
        assert _same(getattr(m.locations, f), getattr(maps[True].locations, f)), f
    assert inspect.signature(stim_to_context).parameters["commute"].default is True
