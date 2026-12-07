"""The dependency rules of ARCHITECTURE.md, checked by parsing the imports.

A wrong-way import fails here instead of in review. A new module must be
given a layer below before this passes, which is the moment to read
ARCHITECTURE.md. Code that was consolidated into one home is held there.
"""

from __future__ import annotations

import ast
from functools import cache
from pathlib import Path

import pytest

import laserttm
from laserttm import runtools

PKG = Path(laserttm.__file__).parent

LAYERS = {
    **dict.fromkeys(("schema", "config", "units"), 1),            # contract
    **dict.fromkeys(("physics", "materials", "kernels"), 2),      # domain
    **dict.fromkeys(("reporting", "plotting", "progress"), 3),    # output
    **dict.fromkeys(("surface_point", "depth_profile", "radial_profile",
                     "single_pulse", "scanning_beam",
                     "inversion_quantifier"), 4),                 # solvers
    **dict.fromkeys(("runtools", "cli", "mcp_server", "__init__"), 5),
}
SOLVERS = {m for m, layer in LAYERS.items() if layer == 4}
HEAVY = {"numpy", "scipy", "numba", "matplotlib"}


@cache
def _tree(module: str) -> ast.Module:
    return ast.parse((PKG / f"{module}.py").read_text(encoding="utf-8"))


def _imports(module: str) -> list[tuple[str, bool]]:
    """(imported name, at import time) for each import in a module.

    Package modules come back bare ("physics"); third-party ones by their
    top-level package ("numpy"). Imports inside a function are deferred.
    """
    tree = _tree(module)
    found: list[tuple[str, bool]] = []

    def visit(node: ast.AST, deferred: bool) -> None:
        for child in ast.iter_child_nodes(node):
            inner = deferred or isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            if isinstance(child, ast.Import):
                for alias in child.names:
                    parts = alias.name.split(".")
                    name = parts[1] if parts[0] == "laserttm" and len(parts) > 1 else parts[0]
                    found.append((name, not inner))
            elif isinstance(child, ast.ImportFrom):
                if child.level or (child.module or "").startswith("laserttm"):
                    base = (child.module or "").removeprefix("laserttm").lstrip(".")
                    names = [base.split(".")[0]] if base else [a.name for a in child.names]
                else:
                    names = [child.module.split(".")[0]]
                found.extend((n, not inner) for n in names)
            visit(child, inner)

    visit(tree, False)
    return found


def _package_imports(module: str) -> list[tuple[str, bool]]:
    return [(n, eager) for n, eager in _imports(module) if n in LAYERS]


def test_every_module_has_a_layer():
    modules = {p.stem for p in PKG.glob("*.py")}
    assert modules == set(LAYERS), (
        "give the new module a layer in LAYERS and in ARCHITECTURE.md: "
        f"{sorted(modules ^ set(LAYERS))}")


def test_imports_point_down_or_sideways():
    # schema may reach the preset table and the shared formulas lazily.
    allowed_up = {("schema", "materials"), ("schema", "physics")}
    wrong = [(m, n) for m in LAYERS for n, eager in _package_imports(m)
             if LAYERS[n] > LAYERS[m]
             and (eager or (m, n) not in allowed_up)]
    assert wrong == []


def test_contract_loads_no_numeric_stack():
    heavy = [(m, n) for m in LAYERS if LAYERS[m] == 1
             for n, eager in _imports(m) if eager and n in HEAVY]
    assert heavy == []


def test_kernels_import_nothing_from_the_package():
    assert _package_imports("kernels") == []


def test_solvers_do_not_import_each_other():
    pairs = {(m, n) for m in SOLVERS for n, _ in _package_imports(m) if n in SOLVERS}
    assert pairs <= {("inversion_quantifier", "depth_profile")}


def test_solvers_load_plotting_only_when_plotting():
    eager = [m for m in SOLVERS if ("plotting", True) in _package_imports(m)]
    assert eager == []


def test_front_ends_reach_solvers_only_through_the_registry():
    direct = [(m, n) for m in LAYERS if LAYERS[m] == 5
              for n, _ in _package_imports(m) if n in SOLVERS]
    assert direct == []


def test_solver_tables_agree():
    registry = {attr: module for module, attr, _ in runtools._REGISTRY.values()}
    assert laserttm._SOLVER_EXPORTS == registry
    assert set(registry) <= set(laserttm.__all__)
    assert set(registry.values()) == SOLVERS


def _numpy_trapezoid(node: ast.AST) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr in ("trapz", "trapezoid")
            and isinstance(node.value, ast.Name) and node.value.id == "np")


def _literal(text: str):
    return lambda node: isinstance(node, ast.Constant) and node.value == text


# What was consolidated into one home, and that home. A second copy fails.
ONE_HOME = {
    "the trapezoid shim (use physics.trapezoid)": ({"physics"}, _numpy_trapezoid),
    "the results envelope (use reporting.results_envelope)": (
        {"reporting", "inversion_quantifier", "schema"}, _literal("contractVersion")),
    "the Ndiff notice (use physics.coast_steps_diagnostics)": (
        {"physics"}, _literal("coast_steps_raised")),
    "the storeHistory figure notice (use reporting.plot_switches)": (
        {"reporting"}, _literal("  storeHistory=False: time-history figures disabled.")),
}


@pytest.mark.parametrize("what", ONE_HOME)
def test_consolidated_code_keeps_one_home(what):
    homes, matches = ONE_HOME[what]
    found = {m for m in LAYERS if any(matches(n) for n in ast.walk(_tree(m)))}
    assert found <= homes, f"{what}: also found in {sorted(found - homes)}"
