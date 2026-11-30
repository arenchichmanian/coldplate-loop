"""Smoke test for the scripts: each one parses, and every name it imports from coldplate_loop still exists.

The scripts do their work at import time, so they are read with ast rather than imported. This catches a
refactor that renames or moves a function a script uses (e.g. studies.bracketed_root, coldplate.zukauskas_Nu)
without running any study. cfd/pinfin_cell/run_case.py is included; it needs OpenFOAM only to run, not to parse.
"""

import ast
import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "scripts").glob("*.py")) + [ROOT / "cfd" / "pinfin_cell" / "run_case.py"]


def package_imports(tree: ast.AST):
    """(module, name) for every `from coldplate_loop[.x] import name` and (module, None) for `import coldplate_loop.x`."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.split(".")[0] == "coldplate_loop":
            for alias in node.names:
                yield node.module, alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "coldplate_loop":
                    yield alias.name, None


def test_scripts_found():
    assert len(SCRIPTS) > 10 and all(p.exists() for p in SCRIPTS)


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_script_parses_and_imports_resolve(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for module, name in package_imports(tree):
        if module == "coldplate_loop.rom_neural":
            pytest.importorskip("torch", minversion="2.3")
        mod = importlib.import_module(module)
        if name is None or name == "*":
            continue
        if not hasattr(mod, name):   # `from coldplate_loop import published` imports a submodule
            importlib.import_module(f"{module}.{name}")
