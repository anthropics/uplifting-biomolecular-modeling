"""Test that out-of-memory errors propagate instead of triggering a fallback to upstream."""

import io
import unittest
from contextlib import redirect_stderr
from unittest import mock

import colabfold_opt
from colabfold_opt import stack, trimul_pallas, xla_cache
from colabfold_opt.tests import _stubs
from colabfold_opt.tests.test_activation import Base


class XlaRuntimeError(RuntimeError):
    """Stub named like jaxlib's XlaRuntimeError."""


OOM = XlaRuntimeError("RESOURCE_EXHAUSTED: Out of memory while trying to allocate 77.50GiB.")


class TestOomPropagates(Base):
    def test_oom_in_a_lever_install_propagates_out_of_enable(self):
        with mock.patch.object(trimul_pallas, "enable", side_effect=OOM), redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(XlaRuntimeError):
                colabfold_opt.enable("fast", queries=_stubs.queries(600))
        self.assertNotIn("NOT ACTIVE", err.getvalue())

    def test_non_oom_install_error_keeps_its_named_route(self):
        with mock.patch.object(
            trimul_pallas, "enable", side_effect=ValueError("kernel module unreadable")
        ), redirect_stderr(io.StringIO()):
            rep = colabfold_opt.enable("fast", queries=_stubs.queries(600), strict=False)
        self.assertEqual((rep["active"], rep["levers"]), (True, ["DEVICE_RESIDENT"]))
        self.assertEqual(rep["levers_dropped"]["TRIMUL_PALLAS"], "failed_start")

    def test_oom_in_the_deployment_lever_propagates(self):
        with mock.patch.object(xla_cache, "apply", side_effect=OOM):
            with self.assertRaises(XlaRuntimeError):
                stack._place_xla_cache({})
        rep = {}
        with mock.patch.object(xla_cache, "apply", side_effect=OSError("read-only cache root")):
            stack._place_xla_cache(rep)
        self.assertEqual(rep["xla_cache"]["reason"], "placement_error")

    def test_memoryerror_counts_as_oom(self):
        with mock.patch.object(xla_cache, "apply", side_effect=MemoryError()):
            with self.assertRaises(MemoryError):
                stack._place_xla_cache({})


if __name__ == "__main__":
    unittest.main()
