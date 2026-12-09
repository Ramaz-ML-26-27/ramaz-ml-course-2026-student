"""Pytest configuration for HW05.

Sets deterministic seeds and blocks two families of imports in the student
files: numpy (this course is PyTorch-only) and off-the-shelf tokenizer
libraries (the whole point of the assignment is to build one).
"""

from __future__ import annotations

import ast
import random
from pathlib import Path

import pytest
import torch

# -- Deterministic seeds --------------------------------------------------------


@pytest.fixture(autouse=True)
def set_seed() -> None:
    """Set deterministic seeds before every test."""
    random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True


# -- Source loading --------------------------------------------------------------

_HW_DIR = Path(__file__).parent
_STUDENT_SOURCES: dict[str, str] = {
    name: (_HW_DIR / name).read_text()
    for name in ("tokenization.py", "analysis.py")
    if (_HW_DIR / name).exists()
}


def _imported_modules(source: str) -> set[str]:
    """Every module name imported by `source` (dotted paths included)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def _imports_any(source: str, forbidden: set[str]) -> list[str]:
    """Which of `forbidden` are imported by `source` (as module or submodule)."""
    hits: set[str] = set()
    for name in _imported_modules(source):
        for bad in forbidden:
            if name == bad or name.startswith(bad + "."):
                hits.add(bad)
    return sorted(hits)


# -- Block numpy module-wide -----------------------------------------------------


@pytest.fixture(autouse=True)
def block_numpy() -> None:
    """Fail if tokenization.py or analysis.py imports numpy anywhere."""
    for filename, source in _STUDENT_SOURCES.items():
        if _imports_any(source, {"numpy"}):
            pytest.fail(
                f"{filename} must NOT import numpy. This assignment is "
                "PyTorch-only - use torch.Tensor for every vector and matrix."
            )


# -- Block ready-made tokenizers ---------------------------------------------------
# Every one of these ships a trained BPE tokenizer. Importing one would answer
# Part 2 for you.

_FORBIDDEN_TOKENIZERS: set[str] = {
    "tokenizers",
    "transformers",
    "sentencepiece",
    "tiktoken",
    "torchtext",
    "nltk",
    "spacy",
}


@pytest.fixture(autouse=True)
def block_tokenizer_libraries() -> None:
    """Fail if a student file imports an off-the-shelf tokenizer library."""
    for filename, source in _STUDENT_SOURCES.items():
        hits = _imports_any(source, _FORBIDDEN_TOKENIZERS)
        if hits:
            pytest.fail(
                f"{filename} imports {', '.join(hits)}, which ships a tokenizer "
                "already built. Write the merge loop yourself with plain "
                "Python dicts, lists and loops."
            )
