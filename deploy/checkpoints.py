"""
Compare the checkpoint files a Modal run needs with the checkpoint Volume.

The Volume is mounted at `checkpoints/` in the containers, so a config path
`checkpoints/<name>` is `<name>` on the Volume. `modal_app` lists and uploads.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path

__all__ = ["Action", "CheckpointFile", "VOLUME_DIR", "describe", "plan"]

#: the directory of the config paths that the Volume stands for
VOLUME_DIR = "checkpoints"


class Action(str, Enum):
    """What `submit` does with one file."""

    UPLOAD = "will be uploaded"
    REPLACE = "differs in size on the Volume, will be replaced"
    PRESENT = "already on the Volume"


@dataclasses.dataclass(frozen=True)
class CheckpointFile:
    """
    One file a run needs.

    Attributes:
        name: Its path on the Volume (below `checkpoints/`).
        local: The local file.
        size: Its local size in bytes.
        action: Upload, replace or leave it.

    """

    name: str
    local: Path
    size: int
    action: Action


def plan(
    paths: Sequence[str], local_dir: Path, present: Mapping[str, int]
) -> list[CheckpointFile]:
    """
    Compare the needed files with the Volume's: same name and size is present.

    Args:
        paths: Repository-relative paths the ML configs name (`build.ml_files`).
        local_dir: The local `checkpoints/` directory, resolved.
        present: `{name: size}` of the files on the Volume.

    Returns:
        One `CheckpointFile` per path, in order.

    Raises:
        ValueError: On a path outside `checkpoints/`.
        FileNotFoundError: Naming every needed file missing locally.

    """
    files, missing = [], []
    for path in paths:
        parts = Path(path).parts
        if parts[0] != VOLUME_DIR or len(parts) < 2:
            raise ValueError(f"{path} is not under {VOLUME_DIR}/")
        name = str(Path(*parts[1:]))
        local = local_dir / name
        if not local.is_file():
            missing.append(str(local))
            continue
        size = local.stat().st_size
        if present.get(name) == size:
            action = Action.PRESENT
        else:
            action = Action.REPLACE if name in present else Action.UPLOAD
        files.append(CheckpointFile(name, local, size, action))
    if missing:
        raise FileNotFoundError(f"checkpoint files missing locally: {missing}")
    return files


def describe(files: Sequence[CheckpointFile]) -> str:
    """The plan's lines on the checkpoint files: name, size and action."""
    if not files:
        return "  checkpoint files: none (no ML entry)\n"
    lines = [f"    {f.name} ({f.size} bytes): {f.action.value}\n" for f in files]
    return "  checkpoint files on the checkpoint Volume:\n" + "".join(lines)
