"""`deploy.checkpoints`: which checkpoint files a Modal run uploads."""

from __future__ import annotations

from pathlib import Path

import pytest

from deploy.checkpoints import Action, describe, plan


def _local(tmp_path: Path, **sizes: int) -> Path:
    for name, size in sizes.items():
        (tmp_path / f"{name}.pt").write_bytes(b"\0" * size)
    return tmp_path


def test_a_file_on_the_volume_with_the_same_size_is_present(tmp_path: Path) -> None:
    local = _local(tmp_path, a=4)
    (file,) = plan(["checkpoints/a.pt"], local, {"a.pt": 4})
    assert (file.name, file.size, file.action) == ("a.pt", 4, Action.PRESENT)


def test_a_missing_file_is_uploaded_and_a_resized_one_replaced(tmp_path: Path) -> None:
    local = _local(tmp_path, a=4, b=4)
    files = plan(["checkpoints/a.pt", "checkpoints/b.pt"], local, {"b.pt": 3})
    assert [f.action for f in files] == [Action.UPLOAD, Action.REPLACE]
    assert files[0].local == local / "a.pt"


def test_locally_missing_files_are_all_named(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="x.pt.*y.pt"):
        plan(["checkpoints/x.pt", "checkpoints/y.pt"], tmp_path, {})


def test_a_path_outside_checkpoints_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not under checkpoints"):
        plan(["models/a.pt"], tmp_path, {})


def test_the_plan_lines_name_each_file_its_size_and_action(tmp_path: Path) -> None:
    local = _local(tmp_path, a=4, b=7)
    text = describe(plan(["checkpoints/a.pt", "checkpoints/b.pt"], local, {"a.pt": 4}))
    assert "a.pt (4 bytes): already on the Volume" in text
    assert "b.pt (7 bytes): will be uploaded" in text
    assert "none" in describe([])
