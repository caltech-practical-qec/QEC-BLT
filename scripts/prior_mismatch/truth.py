"""
The exact DEM of one shot's losses.

The data record a lost measurement as 0, which is the same as leaving its
record out of every parity it enters. The shot's exact model is therefore the
DEM of the loss writer's circuit (gates on lost atoms cancelled, a
conjugate-basis reset before each lost measurement) with the original
detectors and observables put back, each without its lost records.
Signatures are `gauge`'s: one bit per detector, then observable k at bit
`num_detectors + k`.

The DEM's flips are against the loss-applied circuit's noiseless record, the
data's against the original circuit's. `reference_shift` is the difference
(the baseline shift); it must lie in the exact model's gauge span.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict

import numpy as np
import numpy.typing as npt
import stim

from scripts.prior_mismatch import gauge


@dataclasses.dataclass(frozen=True)
class Detectors:
    """
    A circuit's detectors, then its observables, as measurement records.

    Attributes:
        records: per detector, then per observable: its measurements'
            absolute indices.
        num_detectors: the circuit's detectors.
        num_observables: its observables.
        num_measurements: its measurements.
        reference: bool `[n_meas]` its noiseless reference record.

    """

    records: tuple[tuple[int, ...], ...]
    num_detectors: int
    num_observables: int
    num_measurements: int
    reference: npt.NDArray[np.bool_]

    @classmethod
    def of(cls, circuit: stim.Circuit) -> Detectors:
        """
        Read the detectors and observables of `circuit`.

        Args:
            circuit: the noisy circuit.

        Returns:
            Its `Detectors`.

        Raises:
            ValueError: If a detector or observable has a target that is not
                a measurement record.

        """
        dets: list[tuple[int, ...]] = []
        obs: dict[int, list[int]] = defaultdict(list)
        n_meas = 0
        for ins in circuit.flattened():
            if ins.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
                targets = ins.targets_copy()
                if not all(t.is_measurement_record_target for t in targets):
                    raise ValueError(f"{ins.name} with a non-record target")
                recs = [n_meas + t.value for t in targets]
                if ins.name == "DETECTOR":
                    dets.append(tuple(recs))
                else:
                    obs[int(ins.gate_args_copy()[0])] += recs
            elif stim.gate_data(ins.name).produces_measurements:
                n_meas += len(ins.target_groups())
        if sorted(obs) != list(range(circuit.num_observables)):
            raise ValueError("an observable has no OBSERVABLE_INCLUDE")
        records = dets + [tuple(obs[k]) for k in range(circuit.num_observables)]
        return cls(
            records=tuple(records),
            num_detectors=len(dets),
            num_observables=circuit.num_observables,
            num_measurements=n_meas,
            reference=np.asarray(circuit.reference_sample(), dtype=bool),
        )

    def circuit(self, text: str, meas_lost: npt.NDArray[np.bool_]) -> stim.Circuit:
        """
        Put the detectors back on a shot's loss-applied circuit, each without
        its lost records, the observables as detectors.

        Args:
            text: the loss writer's text.
            meas_lost: bool `[n_meas]` the shot's lost measurements.

        Returns:
            The circuit.

        Raises:
            ValueError: If the text has another number of measurements.

        """
        out = stim.Circuit(text)
        n = self.num_measurements
        if out.num_measurements != n or len(meas_lost) != n:
            raise ValueError(
                f"a loss-applied circuit with {out.num_measurements} measurements "
                f"for detectors over {n}"
            )
        for recs in self.records:
            out.append(
                "DETECTOR", [stim.target_rec(r - n) for r in recs if not meas_lost[r]]
            )
        return out

    def signature(self, record: npt.NDArray[np.bool_]) -> int:
        """The detectors and observables a measurement record's set bits flip."""
        sig = 0
        for d, recs in enumerate(self.records):
            if sum(bool(record[r]) for r in recs) % 2:
                sig |= 1 << d
        return sig


def exact_mechanisms(
    text: str, meas_lost: npt.NDArray[np.bool_], detectors: Detectors
) -> list[gauge.Mechanism]:
    """
    Compile the exact model of one shot's losses.

    Args:
        text: the shot's loss-applied circuit (`losses.LossSites.write`).
        meas_lost: bool `[n_meas]` its lost measurements.
        detectors: the original circuit's detectors.

    Returns:
        Its mechanisms, the gauge ones (p = 1/2) among them.

    """
    return gauge.mechanisms(detectors.circuit(text, meas_lost))


def reference_shift(
    text: str, meas_lost: npt.NDArray[np.bool_], detectors: Detectors
) -> int:
    """
    Give the signature by which the shot's noiseless data differ from zero:
    one noiseless record of the loss-applied circuit against the original
    circuit's reference, lost records zeroed.

    A noiseless record is the shift plus a random element of the exact model's
    gauge span, so the shot has no baseline shift exactly when the returned
    signature lies in that span.

    Args:
        text: the shot's loss-applied circuit.
        meas_lost: bool `[n_meas]` its lost measurements.
        detectors: the original circuit's detectors.

    Returns:
        The signature.

    """
    record = np.asarray(
        stim.Circuit(text).without_noise().reference_sample(), dtype=bool
    )
    return detectors.signature((record ^ detectors.reference) & ~meas_lost)
