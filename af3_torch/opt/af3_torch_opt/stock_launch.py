#!/usr/bin/env python
"""Run xfold's `run_alphafold.py` after adapting the alphafold3-open package to it.

    python stock_launch.py <run_alphafold.py> [flags...]

Do not import af3_torch_opt or opt_core here, since the upstream venv has neither.
"""

import runpy
import sys

ADAPTATIONS = (
    "of3.OF3=True",  # Use the OpenFold3 parameter layout.
    "loaders-as-lists",
    "cached_ccd-as-Ccd",
)


def adapt():
    from xfold import of3

    of3.OF3 = True
    from alphafold3.common import folding_input

    for name in ("load_fold_inputs_from_dir", "load_fold_inputs_from_path"):
        setattr(folding_input, name, (lambda f: (lambda *a, **k: list(f(*a, **k))))(getattr(folding_input, name)))
    from alphafold3.constants import chemical_components

    if not hasattr(chemical_components, "cached_ccd"):
        chemical_components.cached_ccd = lambda user_ccd=None: chemical_components.Ccd(user_ccd=user_ccd)


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: stock_launch.py <run_alphafold.py> [flags ...]")
    adapt()
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
