"""
`ml_decoder.models.common.irreps`: irreps loaded from the group dumps beside a code.

They match sha256 pins of the irreps the models were trained with, are unitary
representations, exist for every shipped config's code, and come back unitary for
a non-abelian group (S3) dumped in a non-unitary basis. Needs no GAP.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from ml_fixtures import code_path
from qec_atom.codes import CSSCode
from qec_atom.codes.group_algebra import GroupAlgebra

from ml_decoder.models.common.irreps import (
    group_dump_dir,
    load_irreps,
    unitarize_irrep,
)
from ml_decoder.models.common.lp_structure.code_layout import (
    load_lp_arrays,
    physical_cayley_table,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "src" / "ml_decoder" / "configs"
#: Irrep count, sha256 of the labels (comma-joined, in order) and of the values
#: (complex128 `[n_irreps, group_order]`) on each code's physical Cayley table, as
#: the models were trained with
PINS = {
    "gross_144_12_12.npz": (
        38,
        "bd121f8fd0b4b8f71a2b3de74318a3d183aedd783ff932450da0ed42459aca05",
        "33adf1a7ee270ca3b50c65eeb7672bfa2eb166b36e5f99aad1ae065169f79353",
    ),
    "two_gross_288_12_18.npz": (
        74,
        "0d9c8723636a47558f24d2d8578543fcecd1fec181396ed08d51f27496424490",
        "c4d67097ab7a17176ab8b1dec8ad28b1ffcdc6e79ef9ac69dd4737eb0b83c1e9",
    ),
}
ATOL = 1e-12
#: A non-unitary change of basis for the 2-dimensional irrep of S3.
SKEW = np.array([[1.0, 2.0], [0.0, 1.0]])
S3_DUMP = "symmetricgroup_3__sorted.npz"


def _table(name: str) -> np.ndarray:
    path = code_path(name)
    return physical_cayley_table(load_lp_arrays(path, CSSCode.load(path)))


def _shipped_irreps(name: str) -> dict[str, np.ndarray]:
    return load_irreps(_table(name), group_dump_dir(code_path(name)))


def _s3() -> tuple[np.ndarray, list[np.ndarray]]:
    """
    S3 as the permutations of (0, 1, 2) in lexicographic order, with
    `table[g, h] = index(g h)` and `(g h)(i) = g(h(i))`, and its trivial, sign and
    2-dimensional irreps, all unitary (the last in an orthonormal basis of the
    sum-zero plane).
    """
    perms = list(itertools.permutations(range(3)))
    index = {p: i for i, p in enumerate(perms)}
    table = np.array(
        [[index[tuple(g[h[i]] for i in range(3))] for h in perms] for g in perms],
        dtype=np.uint32,
    )
    matrices = np.zeros((6, 3, 3))
    for k, p in enumerate(perms):
        matrices[k, list(p), range(3)] = 1.0
    plane = np.array([[1.0, -1.0, 0.0], [1.0, 1.0, -2.0]])
    plane /= np.linalg.norm(plane, axis=1, keepdims=True)
    standard = np.einsum("ri,gij,cj->grc", plane, matrices, plane)
    trivial = np.ones((6, 1, 1))
    sign = np.linalg.det(matrices).reshape(6, 1, 1)
    return table, [trivial, sign, standard.astype(np.complex128)]


def _skewed(rho: np.ndarray) -> np.ndarray:
    return np.einsum("ij,gjk,kl->gil", SKEW, rho, np.linalg.inv(SKEW))


def _assert_representation(rho: np.ndarray, table: np.ndarray) -> None:
    products = np.einsum("gij,hjk->ghik", rho, rho)
    assert np.abs(rho[table.astype(np.int64)] - products).max() < 1e-10


def _assert_unitary(rho: np.ndarray) -> None:
    eye = np.eye(rho.shape[1])
    gram = np.einsum("gij,gkj->gik", rho, rho.conj())
    assert np.abs(gram - eye).max() < 1e-10


def _save_s3(directory: Path, *, irreps: bool = True, mgs: bool = True) -> Path:
    table, (trivial, sign, standard) = _s3()
    group = GroupAlgebra(
        table,
        "SymmetricGroup(3)",
        irreps=[trivial, sign, _skewed(standard)] if irreps else None,
        minimal_generating_set=[1, 3] if mgs else None,
    )
    return group.save(directory / S3_DUMP)


@pytest.mark.parametrize("name", sorted(PINS))
def test_the_irreps_are_those_the_checkpoints_were_built_with(name):
    # Arrange
    count, labels_sha, values_sha = PINS[name]
    table = _table(name)
    # Act
    irreps = _shipped_irreps(name)
    # Assert
    assert len(irreps) == count
    assert all(m.dtype == np.complex128 for m in irreps.values())
    assert all(m.shape == (len(table), 1, 1) for m in irreps.values())
    labels = ",".join(irreps).encode()
    values = np.stack([m[:, 0, 0] for m in irreps.values()])
    assert hashlib.sha256(labels).hexdigest() == labels_sha
    assert hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest() == (
        values_sha
    )


@pytest.mark.parametrize("name", sorted(PINS))
def test_every_irrep_is_a_unitary_representation_of_the_table(name):
    # Arrange
    table = _table(name).astype(np.int64)
    # Act
    irreps = _shipped_irreps(name)
    # Assert
    for label, mat in irreps.items():
        rho = mat[:, 0, 0]
        assert np.abs(np.abs(rho) - 1.0).max() < ATOL, label
        assert np.abs(rho[table] - rho[:, None] * rho[None, :]).max() < ATOL, label


def test_every_shipped_config_code_has_irreps():
    # Arrange
    names = {
        Path(json.loads(p.read_text())["code_path"]).name
        for p in CONFIG_DIR.glob("*.json")
    }
    assert names
    for name in sorted(names):
        # Act
        irreps = _shipped_irreps(name)
        # Assert
        assert irreps, name


def test_a_group_without_a_group_dump_is_refused_naming_the_directory(tmp_path):
    # Arrange
    cyclic_3 = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]], dtype=np.uint32)
    # Act / Assert
    with pytest.raises(ValueError, match=r"scripts/group_dump\.g") as info:
        load_irreps(cyclic_3, tmp_path)
    assert "scripts/pack_group_dump.py" in str(info.value)
    assert str(tmp_path) in str(info.value)


def test_a_non_abelian_dump_gives_unitary_matrix_irreps(tmp_path):
    # Arrange
    _save_s3(tmp_path)
    table = _s3()[0]
    # Act
    irreps = load_irreps(table, tmp_path)
    # Assert
    assert sorted(m.shape[1] for m in irreps.values()) == [1, 1, 2]
    for rho in irreps.values():
        assert rho.dtype == np.complex128
        assert rho.shape[0] == 6
        _assert_unitary(rho)
        _assert_representation(rho, table)


@pytest.mark.parametrize(
    "missing", [{"irreps": False}, {"mgs": False}], ids=["irreps", "mgs"]
)
def test_a_dump_without_irreps_or_a_minimal_generating_set_is_refused(
    tmp_path, missing
):
    # Arrange
    _save_s3(tmp_path, **missing)
    # Act / Assert
    with pytest.raises(ValueError, match="no irreps or no minimal generating set"):
        load_irreps(_s3()[0], tmp_path)


def test_unitarize_makes_a_skewed_irrep_unitary_keeping_law_and_character():
    # Arrange
    table, (_, _, standard) = _s3()
    skewed = _skewed(standard)
    # Act
    unitary = unitarize_irrep(skewed)
    # Assert
    _assert_unitary(unitary)
    _assert_representation(unitary, table)
    traces = np.trace(unitary, axis1=1, axis2=2)
    assert np.abs(traces - np.trace(skewed, axis1=1, axis2=2)).max() < 1e-10


def test_unitarize_returns_a_unitary_irrep_unchanged():
    # Arrange
    standard = _s3()[1][2]
    # Act / Assert
    assert unitarize_irrep(standard) is standard


def test_unitarize_refuses_a_singular_family():
    # Arrange
    rank_one = np.zeros((6, 2, 2), dtype=np.complex128)
    rank_one[:, 0, 0] = 1.0
    # Act / Assert
    with pytest.raises(ValueError, match="singular"):
        unitarize_irrep(rank_one)


def test_the_group_dumps_of_a_code_file_are_beside_its_codes_directory():
    # Act / Assert
    assert group_dump_dir("data/codes/x.npz") == Path("data/groups")
    assert group_dump_dir(Path("/a/b/codes/x.npz")) == Path("/a/b/groups")
