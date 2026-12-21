"""
The census: per shot with known losses, our model against the exact one.

`Point` holds one circuit's loss sites, detectors and our model. The run stops
if our locations' lost readouts differ from the loss writer's, if a shot's
noiseless data shift, or if the two models differ with no loss (`Point.anchor`).
Two results are recorded per shot: SUPPORT (no missing Pauli mechanism, `n_new`
0) and COVERAGE (no missing gauge vector, `gauge_inside`).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import stim

from scripts.prior_mismatch import divergence, gauge, points, truth
from scripts.prior_mismatch.losses import LossEvents, LossSites
from scripts.prior_mismatch.model import OurModel


@dataclasses.dataclass(frozen=True)
class Shot:
    """
    One shot's losses in both models, before any comparison.

    Attributes:
        events: the loss events.
        locs: int64 our locations of them (`OurModel.locations_of`).
        meas_lost: bool `[n_meas]` the lost measurements.
        exact: the exact model's mechanisms.
        span: our gauge of the shot.
        classes: our Pauli mechanisms by signature modulo `span`.

    """

    events: LossEvents
    locs: npt.NDArray[np.int64]
    meas_lost: npt.NDArray[np.bool_]
    exact: list[gauge.Mechanism]
    span: gauge.GaugeSpan
    classes: dict[int, list[int]]


@dataclasses.dataclass(frozen=True)
class Point:
    """
    One circuit: its loss sites, its detectors and our model of it.

    Attributes:
        sites: the circuit's loss sites.
        detectors: its detectors and observables.
        model: our model, from the circuit's `DemContext`.

    """

    sites: LossSites
    detectors: truth.Detectors
    model: OurModel

    @classmethod
    def load(cls, dem_dir: Path | str) -> Point:
        """
        Load a point from its directory (`noisy_circuit.stim`).

        Args:
            dem_dir: the directory.

        Returns:
            The point.

        """
        d = Path(dem_dir)
        circuit = stim.Circuit.from_file(str(d / "noisy_circuit.stim"))
        return cls(
            LossSites.of(circuit),
            truth.Detectors.of(circuit),
            OurModel.of(points.load_context(d), circuit),
        )

    def models(self, events: LossEvents) -> Shot:
        """
        Build both models of one shot's losses, with the per-shot checks.

        Args:
            events: the shot's loss events.

        Returns:
            The `Shot`.

        Raises:
            AssertionError: If our locations' lost readouts are not the loss
                writer's, or the shot's noiseless data shift.

        """
        locs = self.model.locations_of(self.sites.lost_slots(events))
        text, meas_lost = self.sites.write(events)
        if not np.array_equal(
            np.flatnonzero(meas_lost), self.model.lost_readouts(locs)
        ):
            raise AssertionError(
                "the readouts our locations lose are not the loss writer's"
            )
        exact = truth.exact_mechanisms(text, meas_lost, self.detectors)
        shift = truth.reference_shift(text, meas_lost, self.detectors)
        if shift not in gauge.GaugeSpan(gauge.gauge_of(exact)):
            raise AssertionError("the shot's noiseless data shift: a baseline")
        span = self.model.gauge(locs)
        return Shot(events, locs, meas_lost, exact, span, self.model.classes(span))

    def shift(self, shot: Shot) -> gauge.Shift:
        """The exact model of `shot` against ours, modulo our gauge."""
        return gauge.diff(
            gauge.merge(shot.exact, shot.span),
            self.model.merged(shot.classes),
            shot.span.rank,
        )

    def record(self, shot: Shot, rng: np.random.Generator) -> dict[str, Any]:
        """
        Measure one shot.

        Args:
            shot: the shot's models.
            rng: the generator of the total-variation samples.

        Returns:
            `divergence.of`'s record, and: `n_events` (atoms the events lose),
            `n_lost` (lost readouts: the lost atoms the data see), `gauge_rank`
            (ours), `exact_gauge_rank`, `gauge_inside` (coverage).

        """
        exact_gauge = gauge.GaugeSpan(gauge.gauge_of(shot.exact))
        return {
            "n_events": int(len(shot.events.slots) + 2 * len(shot.events.pairs)),
            "n_lost": int(len(shot.locs)),
            "gauge_rank": shot.span.rank,
            "exact_gauge_rank": exact_gauge.rank,
            "gauge_inside": all(v in shot.span for v in exact_gauge.basis.values()),
            **divergence.of(self.shift(shot), rng),
        }

    def anchor(self) -> None:
        """
        Check the identity case: with no loss the two models agree.

        Raises:
            AssertionError: If a class differs.

        """
        s = self.shift(self.models(LossEvents.none()))
        if s.new or s.vanished or s.changed:
            raise AssertionError(
                f"with no loss the models differ: {len(s.new)} new, "
                f"{len(s.vanished)} vanished, {len(s.changed)} changed classes"
            )


def shot_rng(seed: int, *key: int) -> np.random.Generator:
    """The generator of one shot's draw, from the run's seed and the shot's key."""
    return np.random.default_rng([seed, *key])
