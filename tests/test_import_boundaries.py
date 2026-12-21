"""
The import rules between and inside the packages, checked on the source text.

    alg_decoder  core (`decoder`, `config`, `stages`, `gpu`, `cpu`, `loss`, leaf
                 modules): itself, numpy, scipy, cupy, gurobipy and
                 `alg_decoder.dem_tools.context` only.
                 `dem_tools/`: nothing else of the package, no decoder_eval, no
                 QEC-Atom. Adapters (`problem`, `window`, `full_shot`): the whole
                 package, QEC-Atom and stim; never decoder_eval.
    ml_decoder   itself, QEC-Atom, numpy, scipy, torch.
    decoder_eval itself, QEC-Atom, numpy.
    deploy       only `deploy/build.py` imports a decoder package; only
                 `deploy/modal_app.py` in the repository imports `modal`.

Every import form is scanned: nested in functions, under `if TYPE_CHECKING:`,
relative, and `importlib.import_module` on a literal. Inside the decoder the
areas import one way only (`LAYERS`).
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
#: package -> its directory
PACKAGES = {
    "alg_decoder": ROOT / "src" / "alg_decoder",
    "decoder_eval": ROOT / "src" / "decoder_eval",
    "ml_decoder": ROOT / "src" / "ml_decoder",
    "deploy": ROOT / "deploy",
}
#: the DEM tools, a subpackage of the decoder
DEM_TOOLS = "alg_decoder.dem_tools"
#: the one module of `dem_tools` the core reads, also a layer target
CONTEXT = f"{DEM_TOOLS}.context"
#: the decoder's top-level modules that build decoders from QEC-Atom's contexts
ADAPTERS = {"problem", "window", "full_shot"}
#: what the core may import besides the standard library: these modules and
#: their submodules (`numpy` and `numpy.typing`; of `dem_tools` only `CONTEXT`
#: and the names in it, `decoder_import_ok`)
DECODER_LIBS = {"alg_decoder", "numpy", "scipy", "cupy", "cupyx", "gurobipy"}
#: what the adapters may import besides the standard library
ADAPTER_LIBS = DECODER_LIBS | {"qec_atom", "stim"}
#: the one deploy module that imports the decoder packages
DEPLOY_BUILD = Path("deploy") / "build.py"
#: the one module that imports `modal`
MODAL_APP = Path("deploy") / "modal_app.py"
DECODER_PACKAGES = {"alg_decoder", "ml_decoder"}
#: what the ML decoders may import besides the standard library
ML_DECODER_LIBS = {"ml_decoder", "qec_atom", "numpy", "scipy", "torch"}
#: what the evaluation package may import besides the standard library
DECODER_EVAL_LIBS = {"decoder_eval", "qec_atom", "numpy"}
#: what the DEM tools may not import (of `alg_decoder`, everything but themselves)
DEM_TOOLS_FORBIDDEN = {
    "decoder_eval",
    "qec_atom",
    "modal",
}


def _module_of(path: Path, pkg_dir: Path) -> list[str]:
    """Dotted parts of the module at `path` in the package at `pkg_dir`."""
    parts = list(path.relative_to(pkg_dir.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return parts


def imported_modules(path: Path, pkg_dir: Path) -> Iterator[tuple[int, str]]:
    """
    Scan one source file for every module it imports.

    Args:
        path: The source file.
        pkg_dir: The directory of the package `path` is in, which resolves
            relative imports.

    Yields:
        `(lineno, dotted module)` for every import statement (each alias of a
        `from` import joined to its module) and every `import_module` call on
        a literal.

    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    pkg = _module_of(path, pkg_dir)
    if path.name != "__init__.py":
        pkg = pkg[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg[: len(pkg) - (node.level - 1)]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            # every alias, joined to its module: `from pkg import sub` names
            # the submodule in the alias
            for alias in node.names:
                yield node.lineno, f"{mod}.{alias.name}"
        elif (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", getattr(node.func, "id", None))
            == "import_module"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            yield node.lineno, node.args[0].value


def _scan(
    pkg_dir: Path,
    ok: Callable[[str], bool],
    keep: Callable[[Path], bool] = lambda rel: True,
) -> list[str]:
    """
    `file:line imports module` for every imported dotted module `ok(module)`
    refuses, in the files whose path below `pkg_dir` `keep` accepts.
    """
    bad: list[str] = []
    for path in sorted(pkg_dir.rglob("*.py")):
        if not keep(path.relative_to(pkg_dir)):
            continue
        for lineno, mod in imported_modules(path, pkg_dir):
            if not ok(mod):
                bad.append(f"{path.relative_to(pkg_dir.parent)}:{lineno} imports {mod}")
    return bad


def decoder_import_ok(mod: str) -> bool:
    """
    Whether the decoder may import the dotted module `mod`.

    Args:
        mod: The dotted module (`imported_modules`).

    Returns:
        True if `mod` is in the standard library, is `CONTEXT` or inside it,
        or is a module of `DECODER_LIBS` or inside one but not of `dem_tools`.

    """
    return _import_ok(mod, DECODER_LIBS)


def _within(mod: str, lib: str) -> bool:
    """Whether the dotted module `mod` is `lib` or inside it."""
    return mod == lib or mod.startswith(lib + ".")


def _import_ok(mod: str, libs: set[str]) -> bool:
    """`decoder_import_ok` over the libraries `libs`."""
    if mod.split(".")[0] in sys.stdlib_module_names or _within(mod, CONTEXT):
        return True
    if _within(mod, DEM_TOOLS):
        return False
    return any(_within(mod, lib) for lib in libs)


def _in_core(rel: Path) -> bool:
    """Whether the file at `rel` below the decoder's directory is in its core."""
    is_adapter = len(rel.parts) == 1 and rel.stem in ADAPTERS
    return rel.parts[0] != "dem_tools" and not is_adapter


def decoder_violations(pkg_dir: Path = PACKAGES["alg_decoder"]) -> list[str]:
    """
    List the core's imports of anything but itself, the standard library,
    `CONTEXT` and `DECODER_LIBS`.

    Args:
        pkg_dir: The decoder package's directory.

    Returns:
        `file:line imports module` for each such import.

    """
    return _scan(pkg_dir, decoder_import_ok, _in_core)


def adapter_violations(pkg_dir: Path = PACKAGES["alg_decoder"]) -> list[str]:
    """
    List the adapters' imports of anything but the package, the standard
    library and `ADAPTER_LIBS`.

    Args:
        pkg_dir: The decoder package's directory.

    Returns:
        `file:line imports module` for each such import.

    """

    def ok(mod: str) -> bool:
        return _within(mod, DEM_TOOLS) or _import_ok(mod, ADAPTER_LIBS)

    def keep(rel: Path) -> bool:
        return len(rel.parts) == 1 and rel.stem in ADAPTERS

    return _scan(pkg_dir, ok, keep)


def ml_decoder_violations(pkg_dir: Path = PACKAGES["ml_decoder"]) -> list[str]:
    """
    List the ML decoders' imports outside `ML_DECODER_LIBS` and the standard library.

    Args:
        pkg_dir: The ML decoders' package directory.

    Returns:
        `file:line imports module` for each such import.

    """
    allowed = set(sys.stdlib_module_names) | ML_DECODER_LIBS
    return _scan(pkg_dir, lambda mod: mod.split(".")[0] in allowed)


def dem_tools_import_ok(mod: str) -> bool:
    """
    Whether the DEM tools may import the dotted module `mod`.

    Args:
        mod: The dotted module (`imported_modules`).

    Returns:
        False if `mod` is of `alg_decoder` outside `dem_tools`, or of
        `DEM_TOOLS_FORBIDDEN`.

    """
    top = mod.split(".")[0]
    if top == "alg_decoder":
        return _within(mod, DEM_TOOLS)
    return top not in DEM_TOOLS_FORBIDDEN


def dem_tools_violations(pkg_dir: Path = PACKAGES["alg_decoder"]) -> list[str]:
    """
    List the DEM tools' imports of the rest of the decoder or of
    `DEM_TOOLS_FORBIDDEN`.

    Args:
        pkg_dir: The decoder package's directory, which holds `dem_tools/`.

    Returns:
        `file:line imports module` for each such import.

    """
    return _scan(pkg_dir, dem_tools_import_ok, lambda rel: rel.parts[0] == "dem_tools")


def decoder_eval_violations(pkg_dir: Path = PACKAGES["decoder_eval"]) -> list[str]:
    """
    List the evaluation package's imports outside `DECODER_EVAL_LIBS` and the
    standard library.

    Args:
        pkg_dir: The evaluation package's directory.

    Returns:
        `file:line imports module` for each such import.

    """
    allowed = set(sys.stdlib_module_names) | DECODER_EVAL_LIBS
    return _scan(pkg_dir, lambda mod: mod.split(".")[0] in allowed)


def _scan_files(pkg_dir: Path, refused: Callable[[Path, str], bool]) -> list[str]:
    """`file:line imports module` for every import `refused(relative path, module)`."""
    bad: list[str] = []
    for path in sorted(pkg_dir.rglob("*.py")):
        rel = path.relative_to(pkg_dir.parent)
        for lineno, mod in imported_modules(path, pkg_dir):
            if refused(rel, mod):
                bad.append(f"{rel}:{lineno} imports {mod}")
    return bad


def deploy_decoder_violations(pkg_dir: Path = PACKAGES["deploy"]) -> list[str]:
    """
    List the deploy modules other than `deploy/build.py` that import a decoder
    package.

    Args:
        pkg_dir: The deploy package's directory.

    Returns:
        `file:line imports module` for each such import.

    """
    return _scan_files(
        pkg_dir,
        lambda rel, mod: rel != DEPLOY_BUILD and mod.split(".")[0] in DECODER_PACKAGES,
    )


#: top-level directories of the repository that are not its code (`build`: the copy
#: of the packages that `pip install .` leaves in a checkout)
NOT_SCANNED = {"QEC-Atom", "build", "checkpoints", "data", "runs"}


def _repository_files(root: Path) -> Iterator[Path]:
    """Every Python file of the repository at `root` but `NOT_SCANNED` and dot dirs."""
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).parts
        if parts[0] in NOT_SCANNED or any(p.startswith(".") for p in parts):
            continue
        yield path


def modal_violations(root: Path = ROOT) -> list[str]:
    """
    List the imports of `modal` anywhere in the repository but
    `deploy/modal_app.py`: its packages, tests and scripts.

    Args:
        root: The repository's root.

    Returns:
        `file:line imports module` for each such import.

    """
    bad: list[str] = []
    for path in _repository_files(root):
        rel = path.relative_to(root)
        for lineno, mod in imported_modules(path, root / rel.parts[0]):
            if rel != MODAL_APP and mod.split(".")[0] == "modal":
                bad.append(f"{rel}:{lineno} imports {mod}")
    return bad


def test_only_deploy_build_imports_the_decoder_packages() -> None:
    bad = deploy_decoder_violations()
    assert not bad, (
        "deploy/build.py is the only deploy module that imports alg_decoder or "
        "ml_decoder:\n  " + "\n  ".join(bad)
    )


def test_only_deploy_modal_app_imports_modal() -> None:
    bad = modal_violations()
    assert not bad, "modal is imported in deploy/modal_app.py only:\n  " + "\n  ".join(
        bad
    )


def test_the_deploy_scans_refuse_decoders_and_modal_elsewhere(tmp_path: Path) -> None:
    pkg = tmp_path / "deploy"
    pkg.mkdir()
    (pkg / "build.py").write_text(
        "from alg_decoder import config\nimport ml_decoder.window\n", encoding="utf-8"
    )
    (pkg / "modal_app.py").write_text("import modal\n", encoding="utf-8")
    (pkg / "jobs.py").write_text(
        "def f():\n    from ml_decoder.config import WindowConfig\n    import modal\n",
        encoding="utf-8",
    )
    assert deploy_decoder_violations(pkg) == [
        "deploy/jobs.py:2 imports ml_decoder.config.WindowConfig"
    ]
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("import modal.app\n")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "y.py").write_text("import modal\n")
    assert modal_violations(tmp_path) == [
        "deploy/jobs.py:3 imports modal",
        "tests/test_x.py:1 imports modal.app",
    ]


def test_the_decoder_imports_only_itself_and_its_libraries() -> None:
    bad = decoder_violations()
    assert not bad, (
        "the alg_decoder core imports only itself, the standard library, "
        f"{CONTEXT} and {sorted(DECODER_LIBS - {'alg_decoder'})}:\n  "
        + "\n  ".join(bad)
    )


def test_the_adapters_import_only_the_decoder_qec_atom_and_stim() -> None:
    bad = adapter_violations()
    assert not bad, (
        "alg_decoder's adapters import only the package, the standard library and "
        f"{sorted(ADAPTER_LIBS - {'alg_decoder'})}:\n  " + "\n  ".join(bad)
    )


def test_the_ml_decoders_import_only_themselves_qec_atom_and_their_libraries() -> None:
    bad = ml_decoder_violations()
    assert not bad, (
        "ml_decoder imports only itself, the standard library and "
        f"{sorted(ML_DECODER_LIBS - {'ml_decoder'})}:\n  " + "\n  ".join(bad)
    )


def test_decoder_eval_imports_only_itself_qec_atom_and_numpy() -> None:
    bad = decoder_eval_violations()
    assert not bad, (
        "decoder_eval imports only itself, the standard library and "
        f"{sorted(DECODER_EVAL_LIBS - {'decoder_eval'})}:\n  " + "\n  ".join(bad)
    )


def test_the_decoder_eval_scan_refuses_frameworks_and_decoders(tmp_path: Path) -> None:
    pkg = tmp_path / "decoder_eval"
    pkg.mkdir()
    (pkg / "mod.py").write_text(
        "import numpy\n"
        "from qec_atom.data import InputData\n"
        "def f():\n"
        "    import torch\n"
        "    import cupy\n"
        "    from alg_decoder import decoder\n"
        "    from ml_decoder.window import MLWindowDecoder\n",
        encoding="utf-8",
    )
    found = decoder_eval_violations(pkg)
    assert len(found) == 4, found


def test_the_dem_tools_import_neither_the_decoder_nor_the_driver_nor_qec_atom() -> None:
    bad = dem_tools_violations()
    assert not bad, (
        f"dem_tools imports none of {sorted(DEM_TOOLS_FORBIDDEN)}:\n  "
        + "\n  ".join(bad)
    )


def test_the_scanner_catches_nested_relative_and_importlib(tmp_path: Path) -> None:
    """Every import form the packages use is detected."""
    pkg = tmp_path / "alg_decoder"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "sub" / "mod.py").write_text(
        "import numpy\n"
        "def f():\n"
        "    from alg_decoder.dem_tools.windows import plan\n"
        "    from ..ok import fine\n"
        "    import importlib\n"
        "    importlib.import_module('decoder_eval.data')\n"
        "    import stim\n"
        "    from qec_atom import codes\n",
        encoding="utf-8",
    )
    found = decoder_violations(pkg)
    assert len(found) == 4, found
    for needle in ("dem_tools", "decoder_eval.data", "stim", "qec_atom"):
        assert any(needle in v for v in found), (needle, found)
    dem = pkg / "dem_tools"
    dem.mkdir()
    (dem / "mod.py").write_text(
        "import stim\n"
        "def f():\n"
        "    from alg_decoder import decoder\n"
        "    from alg_decoder.dem_tools import store\n"
        "    from ..loss import graph\n"
        "    from decoder_eval import data\n"
        "    from qec_atom import codes\n",
        encoding="utf-8",
    )
    found = dem_tools_violations(pkg)
    assert len(found) == 4, found
    needles = ("alg_decoder.decoder", "alg_decoder.loss", "decoder_eval", "qec_atom")
    for needle in needles:
        assert any(needle in v for v in found), (needle, found)
    (pkg / "window.py").write_text(
        "import stim\nimport qec_atom\nfrom alg_decoder.dem_tools import store\n"
        "def f():\n    import decoder_eval.protocol\n    import torch\n",
        encoding="utf-8",
    )
    found = adapter_violations(pkg)
    assert len(found) == 2, found
    assert any("decoder_eval" in v for v in found) and any("torch" in v for v in found)


def test_the_decoder_may_import_dem_tools_context_and_nothing_else_of_it(
    tmp_path: Path,
) -> None:
    """
    `dem_tools.context` passes in every import form; the rest of `dem_tools` fails.
    """
    pkg = tmp_path / "alg_decoder"
    pkg.mkdir()
    (pkg / "ok.py").write_text(
        "import alg_decoder.dem_tools.context\n"
        "from alg_decoder.dem_tools import context\n"
        "from alg_decoder.dem_tools.context import DemContext\n",
        encoding="utf-8",
    )
    assert decoder_violations(pkg) == []
    (pkg / "bad.py").write_text(
        "import alg_decoder.dem_tools\n"
        "from alg_decoder.dem_tools import store\n"
        "from alg_decoder.dem_tools.store import load\n"
        "import alg_decoder.dem_tools.circuit_to_map\n"
        "from alg_decoder.dem_tools.context_extra import x\n",
        encoding="utf-8",
    )
    found = decoder_violations(pkg)
    assert len(found) == 5, found
    for needle in ("store", "circuit_to_map", "context_extra"):
        assert any(needle in v for v in found), (needle, found)


def test_the_ml_decoders_satisfy_the_protocols_without_importing_decoder_eval(
    tmp_path: Path,
) -> None:
    """
    `ml_decoder` imports nothing of `decoder_eval`, in any import form.
    """
    pkg = tmp_path / "ml_decoder"
    pkg.mkdir()
    (pkg / "mod.py").write_text(
        "import torch\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from decoder_eval.protocol import FullShotDecoder\n"
        "def f():\n"
        "    import decoder_eval\n"
        "    import importlib\n"
        "    importlib.import_module('decoder_eval.protocol')\n",
        encoding="utf-8",
    )

    found = ml_decoder_violations(pkg)

    assert len(found) == 3, found
    assert all("decoder_eval" in v for v in found), found
    assert not [v for v in ml_decoder_violations() if "decoder_eval" in v]


# Layers inside the decoder, bottom up: the input contract; the loss mechanisms
# (`loss/`); each hardware's kernels; BP and relay BP on each hardware (`gpu/`,
# `cpu/`); the stage kinds; the configuration; the decoder. A kernel imports
# nothing of the decoder but the contract; its caller passes in what it needs of
# the loss mechanisms. `dem_tools.context` is read from `loss/` up, never by a
# kernel or the contract. `dem_tools/` stands apart, and the adapters sit on top.

#: area -> the decoder areas it may import (besides itself), and whether it may
#: read `dem_tools.context` (`CONTEXT`). Top-level modules are areas named by
#: their stem; a hardware's kernels (`gpu/kernels/`, `cpu/kernels/`) are an area
#: of their own below the code that launches them; `dem_tools/` is one area.
LAYERS = {
    "contract": set(),
    "protocol": set(),
    "flops": set(),
    "device": set(),
    "gurobi_lock": set(),
    "ip": {"gurobi_lock"},
    "loss": {"contract", CONTEXT},
    "gpu.kernels": {"contract"},
    "cpu.kernels": set(),
    "gpu": {"contract", "loss", "gpu.kernels", "protocol", CONTEXT},
    "cpu": {"contract", "loss", "cpu.kernels", "flops", "protocol", CONTEXT},
    "stages": {
        "contract",
        "loss",
        "gpu",
        "gpu.kernels",
        "cpu",
        "cpu.kernels",
        "ip",
        "protocol",
        CONTEXT,
    },
    "config": {"loss", "stages"},
    "decoder": {"config", "contract", "stages", "loss", "protocol", CONTEXT},
    "dem_tools": {CONTEXT},
    # the latency model: a config's stages on the kernels' layered schedule
    "schedule_cost": {"config", "flops", "gpu", "gpu.kernels", "loss"},
}
#: every area of the decoder, which the adapters may import
_ALL_AREAS = {*LAYERS, CONTEXT, *ADAPTERS}
LAYERS.update({adapter: _ALL_AREAS for adapter in ADAPTERS})
#: the areas that have a kernels sub-area
_KERNEL_AREAS = {"gpu", "cpu"}


def _area_of(parts: Sequence[str]) -> str:
    """The area of a module, from its dotted parts below the package."""
    if parts[0] in _KERNEL_AREAS and len(parts) > 1 and parts[1] == "kernels":
        return f"{parts[0]}.kernels"
    return parts[0]


def layer_violations(pkg_dir: Path = PACKAGES["alg_decoder"]) -> list[str]:
    """
    List the decoder's imports against its layer order (`LAYERS`).

    Args:
        pkg_dir: The decoder package's directory.

    Returns:
        `file:line (area) imports module` for each such import.

    """
    bad: list[str] = []
    for path in sorted(pkg_dir.rglob("*.py")):
        rel = path.relative_to(pkg_dir)
        if len(rel.parts) == 1:
            area = rel.stem
        else:
            area = _area_of(rel.parts[:-1] + (rel.stem,))
        if area == "__init__":
            continue
        for lineno, mod in imported_modules(path, pkg_dir):
            parts = mod.split(".")
            if mod == CONTEXT or mod.startswith(CONTEXT + "."):
                target = CONTEXT
            elif parts[0] != pkg_dir.name or len(parts) < 2:
                continue
            else:
                target = _area_of(parts[1:])
            if target == area:
                continue
            if target not in LAYERS.get(area, set()):
                bad.append(f"{rel}:{lineno} ({area}) imports {mod}")
    return bad


def test_the_decoder_areas_import_only_downward() -> None:
    bad = layer_violations()
    assert not bad, (
        "an import against the decoder's layer order (LAYERS):\n  " + "\n  ".join(bad)
    )


def test_the_layer_scan_catches_package_and_relative_imports(tmp_path: Path) -> None:
    """
    The layer scan catches an area named only in the alias of a `from` import.
    """
    pkg = tmp_path / "alg_decoder"
    (pkg / "loss").mkdir(parents=True)
    (pkg / "loss" / "mod.py").write_text(
        "def f():\n    from alg_decoder import stages\n    from .. import decoder\n",
        encoding="utf-8",
    )
    (pkg / "gpu" / "kernels").mkdir(parents=True)
    (pkg / "gpu" / "kernels" / "k.py").write_text(
        "from alg_decoder.gpu import bp\nfrom alg_decoder.loss import masking\n"
        "from alg_decoder.dem_tools.context import DemContext\n",
        encoding="utf-8",
    )
    found = layer_violations(pkg)
    assert len(found) == 5, found
    assert any("stages" in v for v in found) and any("decoder" in v for v in found)
    # a kernel may not import the code that launches it, nor the loss mechanisms,
    # nor the DEM's context (plain arrays come in)
    assert any("gpu/kernels/k.py" in v and "alg_decoder.gpu" in v for v in found)
    assert any("gpu/kernels/k.py" in v and "alg_decoder.loss" in v for v in found)
    assert any(
        "gpu/kernels/k.py" in v and "alg_decoder.dem_tools.context" in v for v in found
    )


def test_the_layer_scan_keeps_dem_tools_apart_and_the_adapters_on_top(
    tmp_path: Path,
) -> None:
    """
    The core reads `dem_tools.context` only; `dem_tools` reads nothing of the
    core; an adapter reads anything; the core never reads an adapter.
    """
    pkg = tmp_path / "alg_decoder"
    (pkg / "loss").mkdir(parents=True)
    (pkg / "loss" / "mod.py").write_text(
        "from alg_decoder.dem_tools.context import DemContext\n"
        "from alg_decoder.dem_tools.windows import plan\n"
        "from alg_decoder import window\n",
        encoding="utf-8",
    )
    (pkg / "dem_tools" / "windows").mkdir(parents=True)
    (pkg / "dem_tools" / "windows" / "plan.py").write_text(
        "from alg_decoder.dem_tools.context import DemContext\n"
        "from alg_decoder.dem_tools.circuit_to_map import dem_map\n"
        "from alg_decoder.loss import graph\n",
        encoding="utf-8",
    )
    (pkg / "problem.py").write_text(
        "from alg_decoder.dem_tools.windows import plan\n"
        "from alg_decoder import decoder, config, window\n",
        encoding="utf-8",
    )
    found = layer_violations(pkg)
    assert len(found) == 3, found
    assert any("loss/mod.py" in v and "dem_tools.windows" in v for v in found)
    assert any("loss/mod.py" in v and "alg_decoder.window" in v for v in found)
    assert any("plan.py" in v and "alg_decoder.loss" in v for v in found)


def test_the_decode_time_modules_import_without_stim() -> None:
    """
    Loading a built DEM and decoding it does not import stim.

    `dem_tools.store`, `DemContext`, the decoder and its factor graph need
    scipy only; stim is needed only to build circuits and DEM maps.
    """
    import subprocess

    code = (
        "import sys\n"
        "sys.modules['stim'] = None\n"
        "import alg_decoder.dem_tools.store\n"
        "import alg_decoder.dem_tools.context\n"
        "import alg_decoder.decoder\n"
        "import alg_decoder.loss.graph\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT / "src"
    )
    assert r.returncode == 0, r.stderr
