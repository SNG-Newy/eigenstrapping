#!/usr/bin/env python
"""
Test whether two brain maps are associated, straight from a copy of this repository: ::

    python compare_maps.py map_a map_b surface

Needs only NumPy, SciPy and NiBabel. The toolbox does not have to be installed.
Use ``--help`` for the options and ``--demo`` to try it on simulated maps.
"""
import importlib.util
import sys
from pathlib import Path


def load():
    """Load the test from its file, which skips the other dependencies of the toolbox"""
    path = Path(__file__).resolve().parent / 'eigenstrapping' / 'auto.py'
    spec = importlib.util.spec_from_file_location('eigenstrapping_auto', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except ModuleNotFoundError as error:
        sys.exit(f'{error.name} is not installed. Run: python -m pip install numpy scipy nibabel')
    return module


if __name__ == '__main__':
    sys.exit(load().main())
