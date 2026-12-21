"""
Restricting a DEM to a window (`windows.context.restrict`): the identity case,
the cover, the indices and the folded mass. A wrong remap would put a loss prior
on another mechanism with no error, so each is checked directly.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from window_layouts import dem_dir, dem_n_data, dem_of, dem_plan, loss_point

from alg_decoder.dem_tools.context import DemContext
from alg_decoder.dem_tools.windows.plan import WindowPlan

#: Two committed circuits: gross144 r04 with one-bit teleportation every 2
#: rounds (three units), and r12 with Knill's every 4 (four).
DEMS = {
    "onebit2": dem_dir(loss_point(4, 2)),
    "knill4": dem_dir(loss_point(12, gadget="knill")),
}


@pytest.fixture(scope="module")
def parts() -> dict[str, dict[str, Any]]:
    from alg_decoder.dem_tools.circuit_meas import flat_circuit, seam_meas

    out = {}
    for name, d in DEMS.items():
        p = f"{d}/noisy_circuit.stim"
        out[name] = dict(
            name=name,
            dir=d,
            dem=dem_of(d),
            n_seams=len(seam_meas(flat_circuit(p), dem_n_data(d))),
        )
    return out


#: The windows at c1/b1, in units: onebit2 has three, knill4 four (QEC-Atom's
#: layout of r12).
C1B1 = {"onebit2": ((0, 1, 2), (1, 3, 3)), "knill4": ((0, 1, 2), (1, 4, 4))}


def _plan(s: dict[str, Any], *, whole: bool = False) -> WindowPlan:
    """A real `WindowPlan`: c1/b1, or one window over every unit."""
    n = s["n_seams"]
    if whole:
        return dem_plan(
            s["dir"], commit=n, buffer=0, windows=((0, n, n),), dem=s["dem"]
        )
    return dem_plan(s["dir"], commit=1, buffer=1, windows=C1B1[s["name"]], dem=s["dem"])


def _one_round(dem: DemContext) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    """Which wires have one round, and each wire's first round's members."""
    first = np.asarray(dem.round_ptr)[:-1]
    one = np.diff(np.asarray(dem.round_ptr)) == 1
    members = np.zeros(first.size, dtype=np.int64)
    members[one] = np.diff(np.asarray(dem.member_ptr))[first[one]]
    return one, members


def _chains_and_groups(
    dem: DemContext,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """
    The measurements of a DEM's chains (wires of two or more rounds) and of
    its one-round wires with members (the ladders and the groups).
    """
    one, members = _one_round(dem)
    meas = np.asarray(dem.wire_meas)
    return meas[np.diff(np.asarray(dem.round_ptr)) >= 2], meas[one & (members > 0)]


@pytest.mark.parametrize("name", ["onebit2", "knill4"])
def test_a_single_window_is_the_whole_dem(
    parts: dict[str, dict[str, Any]], name: str
) -> None:
    """
    One window over everything must be the untouched DEM, byte for byte.
    """
    s = parts[name]
    dem = s["dem"]
    plan = _plan(s, whole=True)
    (wc,) = plan.window_ctxs
    for f in dataclasses.fields(DemContext):
        if f.name in ("H_csr", "L_csr", "circuit_sha256"):
            continue
        a, b = getattr(wc, f.name), getattr(dem, f.name)
        assert np.array_equal(np.asarray(a), np.asarray(b)), f.name
    assert (wc.H_csr != dem.H_csr).nnz == 0 and (wc.L_csr != dem.L_csr).nnz == 0
    assert wc.circuit_sha256 is None  # a window is no circuit's DEM


@pytest.mark.parametrize(
    "name, chains, groups, split",
    # measured on the committed DEMs
    [
        ("onebit2", [288, 288], [504, 432], 288),
        ("knill4", [576, 576], [1080, 1296], 288),
    ],
)
def test_every_wire_with_a_ladder_is_inferred(
    parts: dict[str, dict[str, Any]],
    name: str,
    chains: list[int],
    groups: list[int],
    split: int,
) -> None:
    """
    Every wire with a ladder (a chain, or a one-round wire with members) is in
    some window.

    A chain split across the interior seam is in both windows holding a part.
    """
    s = parts[name]
    per = [_chains_and_groups(wc) for wc in _plan(s).window_ctxs]
    assert [c.size for c, _ in per] == chains
    assert [g.size for _, g in per] == groups
    want_c, want_g = _chains_and_groups(s["dem"])
    lm = np.concatenate([c for c, _ in per])
    am = np.concatenate([g for _, g in per])
    assert np.array_equal(np.unique(lm), np.unique(want_c))
    assert np.array_equal(np.unique(am), np.unique(want_g))
    assert lm.size - np.unique(lm).size == split


@pytest.mark.parametrize("name", ["onebit2", "knill4"])
def test_remapped_indices_land_inside_the_window(
    parts: dict[str, dict[str, Any]], name: str
) -> None:
    """
    Every index a window holds names something the window holds.

    An in-range but wrong index would not crash, so a member's locations are
    checked to lie in its own round.
    """
    s = parts[name]
    for wc in _plan(s).window_ctxs:
        n_loss, n_loc = wc.num_mech_loss, len(wc.loc_meas)
        for f in ("common_mech", "member_mechs", "all_mech", "mech_of_edge"):
            a = np.asarray(getattr(wc, f))
            assert a.size == 0 or (a.min() >= 0 and a.max() < n_loss), f
        assert np.asarray(wc.loc_mech_end)[-1] == len(wc.mech_of_edge)
        lo, hi = np.asarray(wc.round_lo), np.asarray(wc.round_hi)
        assert lo[0] == 0 and hi[-1] == n_loc and np.array_equal(lo[1:], hi[:-1])
        member_round = np.repeat(np.arange(lo.size), np.diff(wc.member_ptr))
        loc_round = np.repeat(member_round, np.diff(wc.member_loc_ptr))
        locs = np.asarray(wc.member_locs)
        assert ((locs >= lo[loc_round]) & (locs < hi[loc_round])).all()
        assert (np.asarray(wc.common_round) < lo.size).all()
        ends = np.asarray(wc.corr_wire)
        assert ends.size == 0 or (ends.min() >= 0 and ends.max() < len(wc.wire_meas))
        loc = np.asarray(wc.corr_loc)
        assert ((loc >= 0) & (loc < n_loc)).all()


def _spans(ptr: npt.ArrayLike, at: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """The entries `ptr[i] .. ptr[i + 1] - 1` of every i in `at`, concatenated."""
    p, at = np.asarray(ptr, dtype=np.int64), np.asarray(at, dtype=np.int64)
    return np.concatenate(
        [np.zeros(0, np.int64)] + [np.arange(p[i], p[i + 1]) for i in at]
    )


@pytest.mark.parametrize("name", ["onebit2", "knill4"])
def test_every_window_holds_the_whole_dem_s_values_at_its_own_indices(
    parts: dict[str, dict[str, Any]], name: str
) -> None:
    """
    Each c1/b1 window holds the whole DEM's values at its own indices.

    The single-window test cannot catch a slice by the wrong index set.
    """
    s = parts[name]
    dem = s["dem"]
    n_P = int(dem.num_mech_pauli)
    wire_meas = np.asarray(dem.wire_meas)
    order = np.argsort(wire_meas, kind="stable")
    assert np.unique(wire_meas).size == wire_meas.size  # a wire by its measurement
    round_ptr = np.asarray(dem.round_ptr)
    plan = _plan(s)
    for g, wc in zip(plan.graphs, plan.window_ctxs, strict=True):
        cols = np.asarray(g.mechs, dtype=np.int64)
        pauli, loss = cols[cols < n_P], cols[cols >= n_P] - n_P
        wires = order[np.searchsorted(wire_meas[order], wc.wire_meas)]
        assert np.array_equal(wire_meas[wires], wc.wire_meas)
        rounds = _spans(round_ptr, wires)
        assert np.array_equal(np.diff(wc.round_ptr), np.diff(round_ptr)[wires])
        locs = np.concatenate(
            [np.zeros(0, np.int64)]
            + [np.arange(dem.round_lo[r], dem.round_hi[r]) for r in rounds]
        )
        cells = _spans(dem.cell_ptr, rounds)
        for at, fields in (
            (pauli, ("pauli_p", "pauli_llr")),
            (loss, ("cond_llr", "mech_meas", "mech_kind")),
            (wires, ("wire_pre_prior",)),
            (rounds, ("round_prior", "round_P")),
            (locs, ("loc_meas", "loc_slot", "loc_prior", "loc_hazard", "loc_share")),
            (cells, ("cell_prior",)),
        ):
            for f in fields:
                want = np.asarray(getattr(dem, f))[at]
                got = np.asarray(getattr(wc, f))
                assert np.array_equal(got, want), f"window {g.spec.index}: {f}"


@pytest.mark.parametrize("name", ["onebit2", "knill4"])
def test_a_dropped_member_s_mass_moves_to_its_round_s_empty_mass(
    parts: dict[str, dict[str, Any]], name: str
) -> None:
    """
    A member absent from a window moves its `member_p` into `round_p_empty`.

    Every round a window keeps holds its whole mass.
    """
    s = parts[name]
    dem = s["dem"]

    def mass(c: DemContext) -> dict[tuple[int, int], float]:
        """A round's empty mass plus its members', by (wire measurement, round)."""
        out = {}
        member_p = np.asarray(c.member_p)
        for w, m in enumerate(np.asarray(c.wire_meas).tolist()):
            for k, r in enumerate(range(c.round_ptr[w], c.round_ptr[w + 1])):
                total = member_p[c.member_ptr[r] : c.member_ptr[r + 1]].sum()
                out[(m, k)] = float(c.round_p_empty[r]) + float(total)
        return out

    whole = mass(dem)
    dropped = 0
    for wc in _plan(s).window_ctxs:
        for key, total in mass(wc).items():
            assert total == pytest.approx(whole[key], abs=1e-12), key
        dropped += len(dem.member_p) - len(wc.member_p)
    assert dropped > 0


@pytest.mark.parametrize("name", ["onebit2", "knill4"])
def test_a_window_keeps_a_memberless_wire_by_its_all_round_mechanisms(
    parts: dict[str, dict[str, Any]], name: str
) -> None:
    """
    A window keeps a memberless one-round wire only with an all-round mechanism.

    Each such wire on a correlated pair has its pairs in some window.
    """
    s = parts[name]
    dem = s["dem"]

    def memberless(c: DemContext) -> npt.NDArray[np.int64]:
        one, members = _one_round(c)
        return np.flatnonzero(one & (members == 0))

    on_pair = set(np.asarray(dem.corr_wire).ravel().tolist())
    want = {int(dem.wire_meas[w]) for w in memberless(dem) if int(w) in on_pair}
    assert want
    paired: set[int] = set()
    for wc in _plan(s).window_ctxs:
        here = memberless(wc)
        meas = np.asarray(wc.wire_meas)[here]
        assert np.isin(meas, np.asarray(wc.all_meas)).all()
        ends = set(np.asarray(wc.corr_wire).ravel().tolist())
        paired |= {int(m) for w, m in zip(here, meas) if int(w) in ends}
    assert paired == want


def test_a_dummy_member_cut_by_a_window_is_refused() -> None:
    """
    `restrict` refuses a dummy member a window holds only part of.

    A dummy wholly absent is folded into its round's empty mass.
    """
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    sys.path.append(str(Path(__file__).resolve().parents[3]))
    from ladder_dems import Round, general_dem, plain

    from alg_decoder.dem_tools.windows.context import restrict

    names: list[str] = []
    dem = general_dem(
        [
            [
                Round(0.6, [plain(0.4, "a")]),
                Round(0.4, [plain(0.3, "d"), (0.3, [("b", 0.6), ("c", 0.5)])]),
            ]
        ],
        names=names,
    )
    n_P = dem.num_mech_pauli
    col = {name: n_P + i for i, name in enumerate(names)}

    def window(held: list[str]) -> SimpleNamespace:
        mechs = np.asarray(sorted([*range(n_P), *(col[m] for m in held)]))
        return SimpleNamespace(
            mechs=mechs,
            H=dem.H_csr[:, mechs],
            L=dem.L_csr[:, mechs],
            spec=SimpleNamespace(window=(0, 9), index=3),
        )

    later = np.zeros(dem.num_mech, dtype=bool)
    later[[col["b"], col["c"]]] = True
    with pytest.raises(ValueError, match=r"window 3: member 1 of round 1 of wire 0"):
        restrict(dem, window(["a", "d", "b", "all0"]), later=later)  # c is not
    folded = restrict(dem, window(["a", "d", "all0"]), later=later)
    assert folded.num_mech_loss == 3 and len(folded.member_p) == 2
    assert folded.round_p_empty[1] == pytest.approx(dem.round_p_empty[1] + 0.3)
