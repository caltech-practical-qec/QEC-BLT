"""
Decoder configs that only the tests use, in `tests/configs/`.

They exercise parts of the decoder that no shipped config
(`src/alg_decoder/configs/`) uses: the lossless decode, many stages of each
kind, and CPU strategies under the `correlation_patches` loss model.
"""

from __future__ import annotations

from pathlib import Path

from alg_decoder import config

CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def names() -> list[str]:
    """Return the test-only configs' names, sorted."""
    return sorted(p.stem for p in CONFIG_DIR.glob("*.json"))


def named(name: str) -> config.Config:
    """
    Read a test-only config, or a shipped one if no test-only config has the name.

    Args:
        name: the config's name (`tests/configs/<name>.json`, else a shipped name).

    Returns:
        The config.

    """
    path = CONFIG_DIR / f"{name}.json"
    return config.load(path) if path.is_file() else config.named(name)
