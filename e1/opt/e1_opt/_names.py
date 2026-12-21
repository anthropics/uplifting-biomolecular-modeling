"""Environment variable names, exit codes and other constants shared across the package."""

import os

ENV, ENV_VARIANT, ENV_DET = "E1_OPT", "E1_VARIANT", "E1_OPT_DET"
ENV_HOME = "MODEL_OPT"
ENV_TARGET_GPU = "MODEL_OPT_TARGET_GPU"
# Environment variables with these prefixes must be unset when running upstream.
MUST_BE_ABSENT_PREFIXES = ("E1_OPT", "E1_KIT", "E1_VARIANT", "MODEL_OPT")
ABSENT_STARRED = ("E1_OPT*", "E1_KIT*", "E1_VARIANT", "MODEL_OPT*")
DET_VALUES = ("0", "1")
KIT_MODULE_PREFIXES = ("e1_engines",)  # Kit packages that must not be imported when running upstream.
KIT_DIR_MARKERS = (os.path.join("opt", "forward"), os.path.join("e1_engines", "e1"))
PINS_MODULE_NAME = "e1_opt._pins"
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = 0, 1, 2, 3
EXIT_NOT_CLEAN = EXIT_NOT_ACTIVE
