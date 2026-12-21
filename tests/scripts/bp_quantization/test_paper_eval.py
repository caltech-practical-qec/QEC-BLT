"""Each fixed-point BLT-n cascade shares the shipped BLT-n's ML pre-filter keys."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deploy"))

from deploy_conf import composed  # noqa: E402
from deploy_fakes import install  # noqa: E402

from deploy import keys  # noqa: E402

CONF = Path(__file__).resolve().parents[3] / "scripts" / "bp_quantization" / "conf"
DATA = "data=gross144_prod_onebit4_r12_dep1e-3_lossy_X"


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)


@pytest.mark.usefixtures("fakes")
@pytest.mark.parametrize("ms", [1, 2, 4, 8])
def test_the_fixed_cascade_keeps_the_ml_keys_and_one_key_a_stage(ms: int) -> None:
    # Act
    shipped = keys.entry_keys(
        composed([f"cascade=ml5_relay{ms}ms_ml_full_shot_lossy", DATA])
    )
    fixed = keys.entry_keys(
        composed([f"cascade=ml5_relay{ms}ms_fixed5_ml_full_shot_lossy", DATA], CONF)
    )
    # Assert: ML5, the config's stages in order, the final ML; the ML entries as
    # shipped, so reuse takes the pre-filter from a shipped BLT-n run
    assert len(fixed) == len(shipped)
    assert fixed[0] == shipped[0] and fixed[-1] == shipped[-1]
    assert [key["stage"] for key in fixed[1:-1]] == [
        key["stages"][0] for key in shipped[1:-1]
    ]
    assert all(key["bits"] == 5 and key["step"] == 0.75 for key in fixed[1:-1])
    assert not [key for key in fixed[1:-1] if key in shipped[1:-1]]
