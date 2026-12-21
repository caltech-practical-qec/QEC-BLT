"""
`loss.loss_model.LossModel` and the window plan's copy of its options.

The DEM tools import nothing of the decoder core, so the window plan lists the
loss model's options itself; the two lists must agree.
"""

from __future__ import annotations

import dataclasses

import pytest

from alg_decoder.dem_tools.windows.plan import LOSS_MODEL_OPTIONS, loss_model_options
from alg_decoder.loss.loss_model import LossModel


def test_the_window_plan_knows_every_loss_model_option() -> None:
    """
    The plan's options are `LossModel`'s fields, all bools off by default,
    and the plan reads a model's dict form as `LossModel` does.
    """
    fields = dataclasses.fields(LossModel)
    assert tuple(f.name for f in fields) == LOSS_MODEL_OPTIONS
    assert all(f.default is False for f in fields)
    assert loss_model_options(LossModel().as_dict()) == {}
    for name in LOSS_MODEL_OPTIONS:
        on = LossModel.of({name: True})
        assert loss_model_options(on.as_dict()) == on.as_dict() == {name: True}


@pytest.mark.parametrize(
    ("spec", "error"),
    [({"no_such_option": True}, ValueError), ({LOSS_MODEL_OPTIONS[0]: 1}, TypeError)],
)
def test_the_plan_and_the_loss_model_refuse_alike(
    spec: dict[str, object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        LossModel.of(spec)
    with pytest.raises(error):
        loss_model_options(spec)
