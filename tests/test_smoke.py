"""Environment smoke test: the package and every runtime dependency import."""

import importlib

import compass


def test_package_imports() -> None:
    assert compass.__doc__ is not None


def test_runtime_dependencies_import() -> None:
    for module in ["networkx", "numpy", "scipy", "pandas", "matplotlib", "osmnx", "pyvis"]:
        importlib.import_module(module)
