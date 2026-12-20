"""Skip random parameter initialization for weights that a checkpoint will overwrite."""

from .ptx_lazy_init import *  # noqa: F401,F403
from .ptx_lazy_init import install, skip_random_init  # noqa: F401
