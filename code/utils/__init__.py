"""Shared utilities for "Mind and Moral Status Attribution in Large Language Models".

Every script in code/exp*/ starts with

    import sys; from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils import paths, models, ...

so the package resolves relative to the repository, wherever it is checked out.
"""
import importlib.util
from pathlib import Path


def load_script(path, name=None):
    """Import a numbered pipeline script (e.g. ``3_mind_moral.py``) as a module.

    Numbered file names are not valid Python identifiers, so sibling scripts that share
    helpers are loaded through importlib rather than ``import``.
    """
    path = Path(path)
    spec = importlib.util.spec_from_file_location(name or path.stem.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
