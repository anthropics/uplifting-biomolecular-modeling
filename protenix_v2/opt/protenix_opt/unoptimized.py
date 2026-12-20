# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run upstream Protenix with a mode's checks and fixes but no speedups."""

import os
import sys

from . import cli, outputs, report, runner_hooks, stack, templates
from opt_core import lost


def main(mode: str, cause: str, imported: str, savings: str, *rest: str) -> int:
    if mode == "big":
        cause += ". Protenix v2 will now refuse inputs over 2,560 tokens"
    what = "all but some memory savings" if savings else "all (running the original Protenix instead)"
    lost.go_on(report.PREFIX, mode, {what: cause})
    stack._choose_layer_norm("off")
    try:
        cli.stock_cli()  # Import Protenix here, before the fixes below patch it.
    except cli.CliError as e:
        print(f"{report.PREFIX} ERROR: {e}", file=sys.stderr, flush=True)
        return e.code
    if imported and not os.path.samefile(imported, sys.modules["protenix"].__file__):
        print(
            f"{report.PREFIX} ERROR: stopping, because this would run a different copy of Protenix. "
            f"To use the one in {os.path.dirname(os.path.dirname(imported))}, add that folder to PYTHONPATH.",
            file=sys.stderr,
            flush=True,
        )
        return cli.EXIT_NOT_ACTIVE
    if not cli.layer_norm_works():
        return cli.EXIT_NOT_ACTIVE
    stack.install_fixes(mode)
    templates.install()
    if savings:
        from . import big

        big.activate(stack.BIG_BASE)
    runner_hooks.install_failure_record()
    params, _ = cli.stock_pred_params(list(rest))
    before = outputs.before_run(params)
    rc = cli.run_stock_cli(["pred", *rest])
    _, rc = cli.outputs_gate((params or {}).get("out_dir"), params, rc, runner_hooks.failures(), before)
    lost.repeat()
    return rc


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
