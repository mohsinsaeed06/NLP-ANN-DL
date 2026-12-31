"""Run the worked examples in public ANN and NLP modules with unittest."""

import doctest
from importlib import import_module
from pathlib import Path


def load_tests(loader, tests, pattern):
    root = Path(__file__).resolve().parents[1]
    for package in ("ann", "nlp"):
        for path in sorted((root / package).glob("*.py")):
            if path.stem.startswith("_") or not path.stem.isidentifier():
                continue
            module = import_module(f"{package}.{path.stem}")
            tests.addTests(doctest.DocTestSuite(module))
    return tests
