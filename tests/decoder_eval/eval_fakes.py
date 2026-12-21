"""
Fake decoders, a fake device and in-memory sources for the `decoder_eval` tests.

A fake decides `accepted`, `obs` and `next_imprint` of a row from a hash of the row's
detector bits, its incoming imprint, its lookback flags and its seed, so a row decodes
the same in any batch and `sequential` computes the expected result of every stream.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from qec_atom.data import InputData, TargetData
from qec_atom.data.window_data import WindowKind

from decoder_eval.protocol import LookbackWindowInputData

Bits = npt.NDArray[np.bool_]
ALL = frozenset(WindowKind)
N_OBS = 3
DET_WIDTH = 40
LOOKBACK_WIDTH = 6
#: 256 hash bits split as obs, imprint, accept byte
_ACCEPT_BYTE = 31


class FakeOOM(RuntimeError):
    """The fake device's out-of-memory error."""


@dataclasses.dataclass
class FakeDevice:
    """A device whose usage the fake decoders add to and remove from."""

    used: int = 0

    def used_bytes(self) -> int:
        return self.used


class _Fake:
    """Residency and call counting shared by both fakes."""

    def __init__(
        self,
        seed: int,
        rate: float,
        device: FakeDevice | None = None,
        footprint: int = 0,
        capacity: int | None = None,
        n_obs: int = N_OBS,
    ) -> None:
        self.seed, self.rate, self.n_obs = seed, rate, n_obs
        self.device = device or FakeDevice()
        self.footprint, self.capacity = footprint, capacity
        self.loaded = False
        self.loads = self.unloads = 0
        self.widths: list[int] = []
        self.rows_seen: list[tuple[int, int]] = []
        self.oom_on_predict = 0

    def load(self) -> None:
        self.loads += 1
        if self.loaded:
            return
        if self.capacity is not None and (
            self.device.used + self.footprint > self.capacity
        ):
            raise FakeOOM("fake device full")
        self.device.used += self.footprint
        self.loaded = True

    def unload(self) -> None:
        self.unloads += 1
        if self.loaded:
            self.device.used -= self.footprint
            self.loaded = False

    def _enter(self, inputs: InputData) -> None:
        assert self.loaded, "predict before load"
        if self.oom_on_predict:
            self.oom_on_predict -= 1
            raise FakeOOM("fake device full in predict")
        self.widths.append(len(inputs))
        self.rows_seen += [
            (info["id"], info["window"]) for info in inputs.info if "id" in info
        ]

    def _hash(self, *parts: Bits) -> npt.NDArray[np.uint8]:
        h = hashlib.blake2b(digest_size=32)
        for part in parts:
            h.update(np.packbits(part).tobytes())
            h.update(len(part).to_bytes(4, "little"))
        h.update(bytes([self.seed]))
        return np.frombuffer(h.digest(), dtype=np.uint8)


class FakeWindowDecoder(_Fake):
    """A `WindowDecoder` that decides from a hash of the row."""

    def __init__(
        self,
        seed: int,
        rate: float,
        imprint_width: int,
        kinds: frozenset[WindowKind] = ALL,
        **kw: object,
    ) -> None:
        super().__init__(seed, rate, **kw)  # type: ignore[arg-type]
        self.imprint_width, self.kinds = imprint_width, kinds
        self.imprints_seen: dict[tuple[int, int], Bits] = {}

    def decide(
        self, det: Bits, imprint: Bits | None, before: Bits | None, kind: WindowKind
    ) -> tuple[Bits, Bits, bool]:
        """Decode one row: obs, next imprint, accepted."""
        empty = np.zeros(0, dtype=bool)
        digest = self._hash(
            det,
            empty if imprint is None else imprint,
            empty if before is None else before,
        )
        bits = np.unpackbits(digest).astype(bool)
        width = 0 if kind is WindowKind.EPILOGUE else self.imprint_width
        nxt = bits[self.n_obs : self.n_obs + width]
        return bits[: self.n_obs], nxt, bool(digest[_ACCEPT_BYTE] / 255 < self.rate)

    def predict(
        self, inputs: LookbackWindowInputData
    ) -> tuple[Bits, Bits, Bits, float]:
        if inputs.kind not in self.kinds:
            raise ValueError(f"kind {inputs.kind} not decoded")
        self._enter(inputs)
        n = len(inputs)
        if inputs.imprint is not None:
            for r, info in enumerate(inputs.info):
                if "id" in info:
                    key = (info["id"], info["window"])
                    self.imprints_seen[key] = np.asarray(inputs.imprint[r]).copy()
        rows = [
            self.decide(
                np.asarray(inputs.det_values[r]),
                None if inputs.imprint is None else np.asarray(inputs.imprint[r]),
                None
                if inputs.meas_lost_before is None
                else np.asarray(inputs.meas_lost_before[r]),
                inputs.kind,
            )
            for r in range(n)
        ]
        width = 0 if inputs.kind is WindowKind.EPILOGUE else self.imprint_width
        obs = np.array([r[0] for r in rows]).reshape(n, self.n_obs)
        nxt = np.array([r[1] for r in rows]).reshape(n, width)
        acc = np.array([r[2] for r in rows], dtype=bool)
        return obs, nxt, acc, 0.001 * (self.seed + 1)


class FakeFullShotDecoder(_Fake):
    """A `FullShotDecoder` that decides from a hash of the row."""

    def decide(self, det: Bits) -> tuple[Bits, bool]:
        digest = self._hash(det)
        bits = np.unpackbits(digest).astype(bool)
        return bits[: self.n_obs], bool(digest[_ACCEPT_BYTE] / 255 < self.rate)

    def predict(self, inputs: InputData) -> tuple[Bits, Bits, float]:
        self._enter(inputs)
        rows = [self.decide(np.asarray(d)) for d in inputs.det_values]
        obs = np.array([r[0] for r in rows]).reshape(len(rows), self.n_obs)
        return obs, np.array([r[1] for r in rows], dtype=bool), 0.002


def _bits(seed: Sequence[int], width: int, p: float = 0.5) -> Bits:
    return np.random.default_rng(list(seed)).random(width) < p


class FakeStreams:
    """In-memory streams: random bits per (stream id, window), lossy."""

    def __init__(self, num_windows: int, imprint_width: int = 5) -> None:
        self.kinds = (
            [WindowKind.PROLOGUE]
            + [WindowKind.BODY] * (num_windows - 2)
            + [WindowKind.EPILOGUE]
        )
        self.imprint_width = imprint_width
        self.n_obs = N_OBS
        self.reads = 0

    @property
    def num_windows(self) -> int:
        return len(self.kinds)

    def kind(self, window: int) -> WindowKind:
        return self.kinds[window]

    def row(self, i: int, w: int) -> LookbackWindowInputData:
        kind = self.kinds[w]
        before = None
        if kind is not WindowKind.PROLOGUE:
            before = _bits([i, w, 2], LOOKBACK_WIDTH, 0.2).reshape(1, -1)
        return LookbackWindowInputData(
            meas_lost=_bits([i, w, 1], 8, 0.1).reshape(1, -1),
            det_values=_bits([i, w], DET_WIDTH).reshape(1, -1),
            det_dirty=_bits([i, w, 3], DET_WIDTH, 0.1).reshape(1, -1),
            info=[{"id": int(i), "window": int(w)}],
            kind=kind,
            meas_lost_before=before,
        )

    def read_rows(
        self, ids: Sequence[int], windows: Sequence[int]
    ) -> LookbackWindowInputData:
        self.reads += 1
        rows = [self.row(int(i), int(w)) for i, w in zip(ids, windows, strict=True)]
        return LookbackWindowInputData.collate(rows)

    def targets(self, ids: Sequence[int]) -> Bits:
        return np.stack([_bits([int(i), 99], N_OBS) for i in ids])


class FakeShots:
    """In-memory full shots, indexed like an `LmdbDataset`."""

    def __init__(self, size: int) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, i: int) -> tuple[InputData, TargetData]:
        inputs = InputData(
            meas_lost=None,
            det_values=_bits([i], DET_WIDTH).reshape(1, -1),
            det_dirty=None,
            info=[{"id": int(i), "window": 0}],
        )
        return inputs, TargetData(obs=_bits([i, 99], N_OBS).reshape(1, -1), info=[{}])


def sequential(
    cascade: dict[WindowKind, list[tuple[int, FakeWindowDecoder]]],
    streams: FakeStreams,
    ids: Sequence[int],
) -> tuple[Bits, npt.NDArray[np.int8], Bits]:
    """
    The reference: each stream alone, window by window, entry by entry.

    Returns `pred [n, n_obs]`, `accept [n, n_windows]` (entry index or -1) and the
    final imprint `[n, imprint_width]`.
    """
    n = len(ids)
    pred = np.zeros((n, streams.n_obs), dtype=bool)
    accept = np.full((n, streams.num_windows), -1, dtype=np.int8)
    final = np.zeros((n, streams.imprint_width), dtype=bool)
    for r, i in enumerate(ids):
        imp = None
        for w, kind in enumerate(streams.kinds):
            row = streams.row(int(i), w)
            for k, (index, dec) in enumerate(cascade[kind]):
                o, nx, ok = dec.decide(
                    row.det_values[0],
                    imp,
                    None if row.meas_lost_before is None else row.meas_lost_before[0],
                    kind,
                )
                if ok:
                    accept[r, w] = index
                if ok or k == len(cascade[kind]) - 1:
                    pred[r] ^= o
                    if nx.size:
                        imp = final[r] = nx
                    break
    return pred, accept, final
