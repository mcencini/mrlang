"""Keep the first-order guard inventory in sync with the Python frontend."""

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_once_inventory():
    doc = (ROOT / "docs/design/derivative-coverage.md").read_text()
    table = doc.split("## Guarded first-order implementations")[1].split("\n## ")[0]
    documented = set()
    for line in table.splitlines():
        if line.startswith("| ") and not line.startswith("| Module "):
            module, classes, _ = line.strip("|").split("|")
            for name in classes.split(","):
                documented.add((module.strip(), name.strip()))

    actual = set()
    for path in (ROOT / "src/mrlang").glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and any(
                ast.unparse(base).split(".")[-1] == "Once" for base in node.bases
            ):
                actual.add((path.stem, node.name))
    assert actual and actual == documented
