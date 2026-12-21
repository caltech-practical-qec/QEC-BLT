"""
The root README.md states the Modal image's versions as `deploy/modal_app.py` has
them: Python, conda packages and channels, torch wheel and index, pinned wheels and
the CPU kernel build line. They are read from the module's syntax tree, so `modal`
is not imported.
"""

from __future__ import annotations

import ast
import dataclasses
import re
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parents[2]
MODAL_APP = ROOT / "deploy" / "modal_app.py"
README = ROOT / "README.md"
#: a pinned requirement, `name==version` or `name[extras]==version`
PIN = re.compile(r"([A-Za-z0-9][A-Za-z0-9_.\-]*)(?:\[[^\]]*\])?==([^\s\"'`\\]+)")
#: a fenced code block of a Markdown file, its body
FENCE = re.compile(r"^```[^\n]*\n(.*?)^```", re.M | re.S)


@dataclasses.dataclass(frozen=True)
class Image:
    """The Modal image's versions, as `deploy/modal_app.py` writes them."""

    python: str
    conda: list[str]
    channels: list[str]
    torch: str
    torch_index: str
    wheels: list[str]
    kernel_build: str

    @property
    def pinned(self) -> list[str]:
        """Every pinned pip requirement: the torch wheel and the others."""
        return [self.torch, *self.wheels]


def _calls(tree: ast.Module, method: str) -> list[ast.Call]:
    """Every call of `<anything>.<method>(...)` in the module."""
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == method
    ]


def image(path: Path = MODAL_APP) -> Image:
    """
    Read the Modal image's versions from a `modal_app.py`, without importing it.

    Args:
        path: The module's source.

    Returns:
        Its Python version, conda packages and channels, torch wheel and index,
        pinned wheels and CPU kernel build line.

    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    consts: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    (base,) = _calls(tree, "micromamba")
    (python,) = [
        ast.literal_eval(k.value) for k in base.keywords if k.arg == "python_version"
    ]
    conda = [
        ast.literal_eval(a)
        for call in _calls(tree, "micromamba_install")
        for a in call.args
    ]
    channels = [
        channel
        for call in _calls(tree, "micromamba_install")
        for k in call.keywords
        if k.arg == "channels"
        for channel in ast.literal_eval(k.value)
    ]
    return Image(
        python=str(python),
        conda=[str(c) for c in conda],
        channels=[str(c) for c in channels],
        torch=str(consts["TORCH_WHEEL"]),
        torch_index=str(consts["TORCH_INDEX"]),
        wheels=[str(w) for w in cast("list[object]", consts["WHEELS"])],
        kernel_build=str(consts["KERNEL_BUILD"]),
    )


def _text(node: ast.expr) -> str:
    """The literal parts of a string or f-string, joined; "" for anything else."""
    if isinstance(node, ast.Constant):
        return str(node.value)
    if isinstance(node, ast.JoinedStr):
        return "".join(str(v.value) for v in node.values if isinstance(v, ast.Constant))
    return ""


def pins(text: str) -> dict[str, set[str]]:
    """Every version a text pins each package at, by lower-case name."""
    out: dict[str, set[str]] = {}
    for name, version in PIN.findall(text):
        out.setdefault(name.lower(), set()).add(version)
    return out


def test_the_image_versions_are_read() -> None:
    img = image()
    assert img.python and img.wheels
    assert img.torch.startswith("torch==") and img.torch_index.startswith("https://")
    assert "-march=" in img.kernel_build


def test_the_readme_states_every_pinned_wheel_of_the_image() -> None:
    img, readme = image(), README.read_text(encoding="utf-8")
    missing = [w for w in img.pinned if w not in readme]
    assert not missing, f"README.md does not state {missing} (deploy/modal_app.py)"
    assert img.torch_index in readme, f"README.md does not state {img.torch_index}"


def test_the_readme_pins_no_package_at_another_version_than_the_image() -> None:
    want = pins(" ".join(image().pinned))
    stated = pins(README.read_text(encoding="utf-8"))
    differ = {n: stated[n] for n in want if n in stated and stated[n] != want[n]}
    assert not differ, f"README.md pins {differ}; the image pins {want}"


def test_the_readme_states_the_image_python_conda_packages_and_kernel_build() -> None:
    img, readme = image(), README.read_text(encoding="utf-8")
    missing = [c for c in img.conda if c not in readme]
    assert not missing, f"README.md does not state {missing} (deploy/modal_app.py)"
    # the conda line (`python=3.11`) and the prose (`Python 3.11`): every mention
    # gives the image's version
    for form in ("python=", "Python "):
        found = set(re.findall(rf"\b{re.escape(form)}(\d[\w.]*\d)", readme))
        assert found == {img.python}, f"README.md: {form!r} {sorted(found)}"
    assert img.kernel_build in readme, f"README.md does not state {img.kernel_build!r}"
    for channel in img.channels:
        assert f"from {channel}" in readme, f"README.md does not state {channel}"
    # the prose's `(x86-64-v3, AVX2 and FMA, ...)` names the build line's target
    (march,) = re.findall(r"-march=(\S+)", img.kernel_build)
    assert f"(`{march}`" in readme, f"README.md's prose does not name {march}"


def test_the_readme_block_of_the_image_wheels_pins_nothing_else() -> None:
    img = image()
    blocks = [
        b
        for b in FENCE.findall(README.read_text(encoding="utf-8"))
        if all(w in b for w in img.wheels)
    ]
    assert len(blocks) == 1, f"{len(blocks)} README.md blocks hold the image's wheels"
    want, stated = pins(" ".join(img.pinned)), pins(blocks[0])
    extra = {n: v for n, v in stated.items() if want.get(n) != v}
    assert not extra, f"the README.md block pins {extra}, which the image does not"


def test_the_readme_wheel_block_takes_torch_from_the_image_index() -> None:
    img = image()
    (block,) = [
        b
        for b in FENCE.findall(README.read_text(encoding="utf-8"))
        if all(w in b for w in img.wheels)
    ]
    line = f"pip install {img.torch} --index-url {img.torch_index}"
    assert line in block, f"the README.md block of the image wheels lacks {line!r}"


def test_the_image_pip_installs_only_the_torch_wheel_wheels_and_qec_atom() -> None:
    tree = ast.parse(MODAL_APP.read_text(encoding="utf-8"))
    installs = [
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and "pip" in node.func.attr
    ]
    assert installs == ["pip_install", "pip_install"], installs
    args = [ast.unparse(a) for c in _calls(tree, "pip_install") for a in c.args]
    assert sorted(args) == ["*WHEELS", "TORCH_WHEEL"], args
    commands = [_text(a) for c in _calls(tree, "run_commands") for a in c.args]
    pip = [c for c in commands if "pip" in c]
    assert pip == ["pip install -e /QEC-Atom"], pip
