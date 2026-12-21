# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "shells"), str(ROOT.parent / "common" / "opt_core")]
os.environ.setdefault("KMP_AFFINITY", "disabled")
