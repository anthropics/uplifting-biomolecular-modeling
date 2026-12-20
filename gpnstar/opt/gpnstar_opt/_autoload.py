"""Enable the kit on the first import of gpn.star.inference when GPNSTAR_OPT=exact."""

import os
import sys

ENV, MODE, EXIT_NOT_ACTIVE = "GPNSTAR_OPT", "exact", 3  # Must match the values in `_names`.
FINDER = None


class _VersionCheck:
    """Warn about a mismatched transformers version when gpn.star.model is imported."""

    def find_spec(self, name, *args, **kwargs):
        if name == "gpn.star.model":
            from .stack import warn_of_other_transformers

            warn_of_other_transformers()


_word = (os.environ.get(ENV) or "").strip().lower()
if _word not in ("", "off"):
    try:
        from ._core_gate import gate as _gate

        _gate(__file__, "gpnstar-opt")
        from opt_core.autoload import AutoloadSpec, install
    except ImportError:
        sys.stderr.write(
            "[gpnstar-opt] NOT ACTIVE: GPNSTAR_OPT=%s is set, but opt_core could not be imported. "
            "Run: bash run.sh install\n" % _word
        )
        sys.stderr.flush()
        os._exit(EXIT_NOT_ACTIVE)
    sys.meta_path.insert(0, _VersionCheck())
    FINDER = install(
        AutoloadSpec(
            env=ENV,
            package="gpnstar_opt",
            tag="gpnstar-opt",
            triggers=("gpn.star.inference",),
            modes=(MODE, "off"),
            exit_not_active=EXIT_NOT_ACTIVE,
        )
    )
