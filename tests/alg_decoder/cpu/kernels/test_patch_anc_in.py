"""
`patch.h::patch_atoms_in` (every atom at one q) against a float64 reference.

A group's locations are exclusive candidates for where the atom was lost, so a
member that two locations enable weighs their sum. A C shim compiles `patch.h`,
which the CPU kernel and the GPU sweep both include.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

_KERNELS = Path(__file__).resolve().parents[4] / "src/alg_decoder/cpu/kernels"
#: float32 logs and log1p against float64
TOL = 1e-5

_SHIM = r"""
#include <stddef.h>
#include "patch.h"
int anc_in(int n_patch, const float *logF, const unsigned char *active,
           const int *atom_ptr, const float *atom_share, const int *atom_member,
           const int *ep_ptr, const int *ep_id, const int *ep_atom, float *msg,
           int n_mem, float gauge_p, float *lw, float *lp, float *lpe)
{
    PatchGraph pg = {0};
    pg.n_patch = n_patch; pg.logF = logF; pg.active = active;
    pg.anc_atom_ptr = atom_ptr; pg.anc_atom_share = atom_share;
    pg.anc_atom_member = atom_member; pg.anc_ep_ptr = ep_ptr; pg.anc_ep_id = ep_id;
    pg.anc_ep_atom = ep_atom; pg.msg = msg; pg.st = 1;
    /* every atom fires its member at gauge_p */
    float q[MAX_ANC_ATOMS];
    for (int t = 0; t < atom_ptr[1] - atom_ptr[0]; t++) q[t] = gauge_p;
    pg.anc_atom_q = q - atom_ptr[0];
    return patch_atoms_in(&pg, 0, n_mem, lw, lp, lpe);
}
"""


@pytest.fixture(scope="module")
def anc_in(tmp_path_factory: pytest.TempPathFactory) -> ctypes._NamedFuncPointer:
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler")
    tmp = tmp_path_factory.mktemp("patch_anc_in")
    (tmp / "shim.c").write_text(_SHIM)
    lib = tmp / "libshim.so"
    subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", f"-I{_KERNELS}", "-o", str(lib),
         str(tmp / "shim.c"), "-lm"],
        check=True,
    )  # fmt: skip
    fn = ctypes.CDLL(str(lib)).anc_in
    fn.restype = ctypes.c_int
    return fn


def _p(a: npt.NDArray[np.generic]) -> ctypes.c_void_p:
    return ctypes.c_void_p(a.ctypes.data)


def _reference(
    share: list[float],
    member: list[int],
    eps: list[tuple[int, int]],
    msg: npt.NDArray[np.float64],
    n_mem: int,
    q: float,
) -> tuple[npt.NDArray[np.float64], float]:
    """
    The group's member and empty log weights in float64: location t weighs
    share_t times the product of the active endpoints' messages (before up to
    their atom, at on it); a member's weight sums its locations' times q, the
    empty weight the rest (times 1 - q at a member's location).
    """
    lw = np.zeros(len(share))
    for pid, atom in eps:
        lw[:atom] += msg[pid, 0]
        lw[atom] += msg[pid, 1]
    w = np.asarray(share) * np.exp(lw)
    lp = np.full(n_mem, -np.inf)
    empty = 0.0
    for t, m in enumerate(member):
        if m >= 0:
            lp[m] = np.logaddexp(lp[m], np.log(w[t] * q))
            empty += w[t] * (1 - q)
        else:
            empty += w[t]
    return lp, float(np.log(empty))


@pytest.mark.parametrize(
    "member",
    [
        [0, -1, 1, -1],  # each member on one location
        [0, 1, 0, -1],  # member 0 on two locations
        [1, 1, 1, 0],  # member 1 on three
    ],
)
def test_a_members_weight_sums_its_locations(
    anc_in: ctypes._NamedFuncPointer, member: list[int]
) -> None:
    rng = np.random.default_rng(len(member) + sum(member))
    share = rng.dirichlet(np.ones(len(member))).astype(np.float32)
    n_mem, q = max(member) + 1, 0.3
    # two active patches, endpoints (side 0) on atoms 1 and 3
    eps = [(0, 1), (2, 3)]
    n_patch = 2
    msg = rng.normal(size=(2 * n_patch, 3)).astype(np.float32)
    msg[:, 2] = 0.0  # "after" is the reference state
    i32 = np.int32
    lw = np.zeros(len(member), np.float32)
    lp = np.full(n_mem, 7.0, np.float32)
    lpe = np.zeros(1, np.float32)
    args = (
        np.zeros(9 * n_patch, np.float32),
        np.ones(n_patch, np.uint8),
        np.array([0, len(member)], i32),
        share,
        np.array(member, i32),
        np.array([0, len(eps)], i32),
        np.array([pid for pid, _ in eps], i32),
        np.array([atom for _, atom in eps], i32),
        np.ascontiguousarray(msg.reshape(-1)),
    )
    ret = anc_in(n_patch, *map(_p, args), n_mem, ctypes.c_float(q),
                 _p(lw), _p(lp), _p(lpe))  # fmt: skip
    assert ret == 1
    want_lp, want_lpe = _reference(
        share.tolist(), member, eps, msg.astype(np.float64), n_mem, q
    )
    np.testing.assert_allclose(lp, want_lp, rtol=TOL, atol=TOL)
    np.testing.assert_allclose(lpe[0], want_lpe, rtol=TOL, atol=TOL)


def test_no_active_patch_leaves_the_weights(anc_in: ctypes._NamedFuncPointer) -> None:
    i32 = np.int32
    lp = np.full(2, 7.0, np.float32)
    lpe = np.full(1, 7.0, np.float32)
    args = (
        np.zeros(9, np.float32),
        np.zeros(1, np.uint8),
        np.array([0, 3], i32),
        np.full(3, 1 / 3, np.float32),
        np.array([0, 0, 1], i32),
        np.array([0, 1], i32),
        np.array([0], i32),
        np.array([1], i32),
        np.zeros(6, np.float32),
    )
    ret = anc_in(1, *map(_p, args), 2, ctypes.c_float(0.3),
                 _p(np.zeros(3, np.float32)), _p(lp), _p(lpe))  # fmt: skip
    assert ret == 0
    assert (lp == 7.0).all() and lpe[0] == 7.0
