"""
Small lossy memories for the prior-mismatch study's tests.

Both carry the study's loss channels (`I_ERROR` after resets and gates, an
`II_ERROR` after each two-qubit gate's `I_ERROR`). On `surface` a lost atom
randomizes its checks, so the support and coverage checks hold; on `repetition`
it randomizes nothing, so the exact model gets classes ours lacks.
"""

from __future__ import annotations

import pytest
import stim


def surface(basis: str, p: float = 0.01, loss: float = 0.02) -> stim.Circuit:
    """Build stim's rotated surface code memory with loss after every gate."""
    base = stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis}",
        distance=3,
        rounds=3,
        after_clifford_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    ).flattened()
    out = stim.Circuit()
    for ins in base:
        out.append(ins)
        targets = [t.value for t in ins.targets_copy()]
        if ins.name in ("R", "RX", "MR", "H"):
            out.append("I_ERROR", targets, loss)
        elif ins.name == "CX":
            out.append("I_ERROR", targets, loss / 2)
            out.append("II_ERROR", targets, loss / 2)
    return out


def repetition(p: float = 0.01, loss: float = 0.02) -> stim.Circuit:
    """Data 0, 2, 4 and ancillas 1, 3; the ancillas reset every round."""
    c = stim.Circuit()
    c.append("R", [0, 2, 4])
    c.append("X_ERROR", [0, 2, 4], p)
    c.append("I_ERROR", [0, 2, 4], loss)
    for r in range(3):
        c.append("R", [1, 3])
        c.append("X_ERROR", [1, 3], p)
        c.append("I_ERROR", [1, 3], loss)
        for pairs in ([0, 1, 2, 3], [2, 1, 4, 3]):
            c.append("CX", pairs)
            c.append("DEPOLARIZE2", pairs, p)
            c.append("I_ERROR", pairs, loss / 2)
            c.append("II_ERROR", pairs, loss / 2)
        c.append("M", [1, 3], p)
        for k in (2, 1):
            recs = [stim.target_rec(-k)] + ([stim.target_rec(-k - 2)] if r else [])
            c.append("DETECTOR", recs)
    c.append("M", [0, 2, 4], p)
    for a, b, anc in ((-3, -2, -5), (-2, -1, -4)):
        c.append(
            "DETECTOR", [stim.target_rec(a), stim.target_rec(b), stim.target_rec(anc)]
        )
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
    return c


def build(circuit: stim.Circuit):
    """`(Point, DemContext)` of a circuit."""
    from alg_decoder import dem_tools
    from scripts.prior_mismatch import census, losses, model, truth

    ctx = dem_tools.stim_to_context(circuit)
    point = census.Point(
        losses.LossSites.of(circuit),
        truth.Detectors.of(circuit),
        model.OurModel.of(ctx, circuit),
    )
    return point, ctx


@pytest.fixture(scope="session", params=["z", "x"])
def surface_point(request):
    """`(circuit, Point, DemContext)` of the surface code memory, X and Z."""
    circuit = surface(request.param)
    return (circuit, *build(circuit))


@pytest.fixture(scope="session")
def repetition_point():
    """`(circuit, Point, DemContext)` of the repetition code."""
    circuit = repetition()
    return (circuit, *build(circuit))
