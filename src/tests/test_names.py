"""What one module takes from another is there.  A branch for a card alone is not run
where there is no card, and a name that nobody has stays in it unseen."""

import ast
import importlib
import pathlib

import mrlang
import pytest

ROOT = pathlib.Path(mrlang.__file__).parent


def _imported(tree, name: str, package: str):
    """The modules of mrlang that a file calls by a name, and what it asks them for."""
    modules, missing = {}, []
    for n in ast.walk(tree):
        if not isinstance(n, ast.ImportFrom) or not n.level:
            continue
        base = ".".join(package.split(".")[: len(package.split(".")) - n.level + 1])
        base += f".{n.module}" if n.module else ""
        for a in n.names:
            try:
                modules[a.asname or a.name] = importlib.import_module(
                    f"{base}.{a.name}"
                )
            except ImportError:
                if not hasattr(importlib.import_module(base), a.name):
                    missing.append((name, n.lineno, a.name))
    return modules, missing


@pytest.mark.parametrize("file", sorted(ROOT.rglob("*.py")), ids=lambda f: f.name)
def test_every_name_taken_from_another_module_is_there(file):
    parts = file.relative_to(ROOT).with_suffix("").parts
    name = ".".join(("mrlang", *parts)).removesuffix(".__init__")
    package = name if file.name == "__init__.py" else name.rpartition(".")[0]
    tree = ast.parse(file.read_text(encoding="utf-8"))
    modules, missing = _imported(tree, name, package)
    own = {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
    names = [n for n in ast.walk(tree) if isinstance(n, ast.Name)]
    own |= {n.id for n in names if isinstance(n.ctx, ast.Store)}
    for n in ast.walk(tree):
        if not isinstance(n, ast.Attribute) or not isinstance(n.value, ast.Name):
            continue
        called = n.value.id
        if called in modules and called not in own and isinstance(n.ctx, ast.Load):
            if not hasattr(modules[called], n.attr):
                missing.append((name, n.lineno, f"{called}.{n.attr}"))
    assert not missing


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
