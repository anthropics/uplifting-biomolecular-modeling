"""Check that the test fixture exists and matches its SHA-256 checksum."""

import hashlib
import os

from gpnstar_opt._names import ACCEL_DIR

FIXTURE_SHA256 = '3e0a627626ce319932add04bd683d2151af7badfe3dc0e122f39c5e8492600c0'


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_the_engage_fixture_is_shipped_at_its_digest():
    p = os.path.join(os.path.dirname(ACCEL_DIR), "tests", "fixtures", "fixture_v100.npz")
    assert os.path.isfile(p) and _sha(p) == FIXTURE_SHA256
