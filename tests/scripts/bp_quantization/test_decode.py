"""What a record of the message-quantization study names of its writer (`decode`)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.bp_quantization import decode, shots


def _git(top: Path, *args: str) -> str:
    who = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    done = subprocess.run(
        ["git", "-C", str(top), *who, *args], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A git tree with a package under `src/` and a file outside it, committed."""
    top = tmp_path / "tree"
    (top / "src" / "pkg").mkdir(parents=True)
    (top / "src" / "pkg" / "__init__.py").write_text("x = 1\n")
    (top / "README.md").write_text("notes\n")
    (top / ".gitignore").write_text("*.so\n")
    _git(top, "init", "-q")
    _git(top, "add", ".")
    _git(top, "commit", "-q", "-m", "one")
    return top


def test_decoder_tree_names_the_commit_and_a_clean_src(tree: Path) -> None:
    module = tree / "src" / "pkg" / "__init__.py"
    head = _git(tree, "rev-parse", "HEAD")
    assert decode.decoder_tree(module) == {"commit": head, "dirty": False}
    # outside src/ and ignored files: not the decoder's code
    (tree / "README.md").write_text("more notes\n")
    (tree / "src" / "pkg" / "built.so").write_text("")
    assert decode.decoder_tree(module) == {"commit": head, "dirty": False}


@pytest.mark.parametrize("change", ["edit", "new file"])
def test_decoder_tree_says_when_src_has_uncommitted_changes(
    tree: Path, change: str
) -> None:
    module = tree / "src" / "pkg" / "__init__.py"
    if change == "edit":
        module.write_text("x = 2\n")
    else:
        (tree / "src" / "pkg" / "more.py").write_text("y = 1\n")
    assert decode.decoder_tree(module)["dirty"] is True


def test_decoder_tree_refuses_a_module_outside_git(tmp_path: Path) -> None:
    module = tmp_path / "loose" / "mod.py"
    module.parent.mkdir()
    module.write_text("")
    with pytest.raises(RuntimeError, match="not in a git tree"):
        decode.decoder_tree(module)


def test_others_names_every_record_another_writer_made(tmp_path: Path) -> None:
    mine = {"commit": "a" * 40, "dirty": False, "decoder_digest": "d" * 64}
    metas = {
        "p1": [mine, mine, {**mine, "commit": "b" * 40}, mine, None],
        "p2": [mine, {**mine, "dirty": True}],
        "p3": [mine],
    }
    folders = []
    for point, row in metas.items():
        folder = shots.record_dir(tmp_path / point, "arm")
        folder.mkdir(parents=True)
        folders.append(folder)
        for i, meta in enumerate(row):
            extra = {} if meta is None else {"meta": np.array(json.dumps(meta))}
            np.savez(folder / f"block_{i:05d}.npz", pred=np.zeros(1), **extra)
    # every record of every point is read, not the first only
    assert decode.others(folders, shots.identity(mine)) == [
        "p1 block_00002, block_00004",
        "p2 block_00001",
    ]
    assert decode.others(folders[2:], shots.identity(mine)) == []
    assert decode.others([tmp_path / "empty"], shots.identity(mine)) == []
