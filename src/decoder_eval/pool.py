"""
Residency of a cascade's decoders: which ones hold device memory, under a byte budget.

The pool loads a decoder right before its launch and, under a `DeviceBudget`, unloads
the least recently used other decoders to make room. It learns each decoder's
footprint from the device usage around its first load, and when a load or a decode
runs out of memory it unloads one more decoder and tries again.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from types import TracebackType
from typing import Protocol, TypeVar

__all__ = ["DeviceBudget", "Pool", "Resident"]

log = logging.getLogger(__name__)

T = TypeVar("T")


class Resident(Protocol):
    """What the pool needs of a decoder: `load` and `unload`, both idempotent."""

    def load(self) -> None:
        """Allocate the decoder's device state."""
        ...

    def unload(self) -> None:
        """Free the decoder's device state."""
        ...


@dataclasses.dataclass(frozen=True)
class DeviceBudget:
    """
    A device byte budget, framework-neutral: the caller supplies the probes.

    Attributes:
        used_bytes: Returns the device memory in use, in bytes.
        limit_bytes: The most device memory the cascade's decoders may hold.
        out_of_memory: The frameworks' out-of-memory exception types; a load or a
            decode that raises one is retried after another decoder is unloaded.

    """

    used_bytes: Callable[[], int]
    limit_bytes: int
    out_of_memory: tuple[type[BaseException], ...] = ()


class Pool:
    """
    The loaded decoders of one run, in least recently used order.

    With `budget=None` a decoder loads on first use and stays loaded until `close`.
    Use the pool as a context manager so every decoder is unloaded however the run
    ends.
    """

    def __init__(
        self, decoders: Mapping[str, Resident], budget: DeviceBudget | None
    ) -> None:
        """
        Hold the decoders by name; nothing is loaded yet.

        Args:
            decoders: The decoders, by entry name.
            budget: The device budget, or None for no unloading.

        """
        self._decoders = dict(decoders)
        self._budget = budget
        self._loaded: OrderedDict[str, None] = OrderedDict()
        self._footprint = dict.fromkeys(self._decoders, 0)

    @property
    def loaded(self) -> tuple[str, ...]:
        """The loaded entries, least recently used first."""
        return tuple(self._loaded)

    def footprint(self, name: str) -> int:
        """The device bytes entry `name` was seen to take, 0 before its first load."""
        return self._footprint[name]

    def run(self, name: str, call: Callable[[], T]) -> tuple[T, bool, float]:
        """
        Make entry `name` resident and run `call`, its decode.

        Args:
            name: The entry about to decode.
            call: The decode; stateless, so a retry after out of memory is safe.

        Returns:
            What `call` returned; whether the entry was loaded for this call (a
            cold launch); and the seconds its load took.

        Raises:
            BaseException: One of `budget.out_of_memory` when no other entry is
                left to unload; anything else `load` or `call` raises.

        """
        oom = self._budget.out_of_memory if self._budget is not None else ()
        cold, load_seconds, before = False, 0.0, 0
        while True:
            try:
                if name not in self._loaded:
                    before = self._make_room(name)
                    start = time.perf_counter()
                    self._load(name)
                    load_seconds += time.perf_counter() - start
                    self._loaded[name] = None
                    cold = True
                self._loaded.move_to_end(name)
                out = call()
                break
            except oom:
                if not self._unload_other(name):
                    raise
                log.info("out of memory in %s; retrying", name)
        if cold and self._budget is not None:
            self._learn(name, before)
        return out, cold, load_seconds

    def close(self) -> None:
        """Unload every loaded entry, least recently used first. Idempotent."""
        while self._loaded:
            name, _ = self._loaded.popitem(last=False)
            self._decoders[name].unload()

    def __enter__(self) -> Pool:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()

    def _load(self, name: str) -> None:
        """Load `name`; a load that fails is unloaded, so no partial state stays."""
        decoder = self._decoders[name]
        try:
            decoder.load()
        except BaseException:
            decoder.unload()
            raise

    def _make_room(self, name: str) -> int:
        """Unload others until `name`'s known footprint fits; return the usage."""
        if self._budget is None:
            return 0
        budget = self._budget
        room = budget.limit_bytes - self._footprint[name]
        while budget.used_bytes() > room and self._unload_other(name):
            pass
        return budget.used_bytes()

    def _learn(self, name: str, before: int) -> None:
        """Record `name`'s footprint, then unload others while over the budget."""
        assert self._budget is not None
        budget = self._budget
        grown = budget.used_bytes() - before
        self._footprint[name] = max(self._footprint[name], grown)
        while budget.used_bytes() > budget.limit_bytes and self._unload_other(name):
            pass

    def _unload_other(self, name: str) -> bool:
        """Unload the least recently used entry but `name`; False if there is none."""
        victim = next((other for other in self._loaded if other != name), None)
        if victim is None:
            return False
        del self._loaded[victim]
        self._decoders[victim].unload()
        log.info("unloaded %s to make room for %s", victim, name)
        return True
