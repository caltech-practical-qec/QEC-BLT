"""The row bit-packing the driver and the containers exchange shots in."""

from __future__ import annotations

import numpy as np
import pytest

from alg_decoder.protocol import pack_rows, unpack_rows


@pytest.mark.parametrize(
    "n_shots, n", [(1, 1), (3, 7), (5, 64), (4, 129), (0, 5), (2, 0)]
)
def test_rows_round_trip(n_shots: int, n: int) -> None:
    bits = (np.random.default_rng(n_shots * 131 + n).random((n_shots, n)) < 0.5).astype(
        np.uint8
    )
    assert np.array_equal(unpack_rows(pack_rows(bits), n_shots, n), bits)


def test_layout_is_little_endian_per_row() -> None:
    # the layout is the wire format: bit j of a row is bit j % 8 of byte j // 8
    bits = np.zeros((2, 9), dtype=np.uint8)
    bits[0, 0] = bits[1, 8] = 1
    assert pack_rows(bits) == bytes([1, 0, 0, 1])
