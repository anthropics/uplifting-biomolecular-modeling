# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Remote MSA search for `pred`, opt-in via OPENDDE_REMOTE_MSA=1."""

import hashlib
import logging
import os
import re
import sys

from .frozen import _chain_has_msa

PREFIX = "[opendde-opt]"
HOST_ENV = "MMSEQS_SERVICE_HOST_URL"
ANNOUNCED_ENV = "MODEL_OPT_ANNOUNCED_SEARCH"  # A hash of what `pred` said it would send, kept across its processes.
_ANNOUNCED = []  # Each job's sequences that may be sent. Empty unless the jobs that OpenDDE read match that hash.


def host() -> str | None:
    """Return the MSA server host, or None if the address must not be used.

    It must be a plain address. A Protenix server address is rejected because Protenix reads the
    same variable.
    """
    found = re.fullmatch(r"https?://([^/@?#\s]+)[^@?#\s]*", os.environ.get(HOST_ENV, "https://api.colabfold.com"))
    return found[1] if found and "protenix-server.com" not in found[1].lower() else None


def allowed() -> bool:
    return os.environ.get("OPENDDE_REMOTE_MSA") == "1" and host() is not None


def advice() -> str:
    start = "Provide an MSA file for each protein chain, or pass --use_msa false. "
    if host() is None:
        return (
            start + f"A search can't use the address in {HOST_ENV}. It must look like https://host/path, and not be "
            "Protenix's server"
        )
    return (
        start
        + "You can instead set OPENDDE_REMOTE_MSA=1 for this command, which sends those jobs' protein "
        f"sequences to {host()} for a search"
    )


def _to_send(jobs: list) -> list:
    """Return the name and protein sequences of each job that lacks an MSA."""
    chains = lambda job: filter(None, (entity.get("proteinChain") for entity in job.get("sequences") or ()))
    return [
        (job.get("name"), sorted(str(chain.get("sequence")) for chain in chains(job)))
        for job in jobs
        if not all(map(_chain_has_msa, chains(job)))
    ]


def digest(jobs: list) -> str:
    return hashlib.sha256(ascii(_to_send(jobs)).encode()).hexdigest()


def _compared(convert):
    def convert_msa_to_new_format(data_list):
        same = digest(data_list) == os.environ.get(ANNOUNCED_ENV)
        _ANNOUNCED[:] = [sequences for _, sequences in _to_send(data_list) if same]
        return convert(data_list)

    return convert_msa_to_new_format


def _if_announced(send):
    def msa_search(seqs, *args, **kwargs):
        if ANNOUNCED_ENV in os.environ and sorted(map(str, seqs)) not in _ANNOUNCED:
            print(
                f"{PREFIX} ERROR: stopped before an MSA search, since the jobs to send aren't those that this run "
                "started with. Check whether the input or an MSA file has changed, and then run again",
                file=sys.stderr,
                flush=True,
            )
            raise SystemExit(1)
        return send(seqs, *args, **kwargs)

    return msa_search


def send_only_what_was_announced() -> None:
    """OpenDDE reads the input again after loading its model, and could find other jobs to send by then."""
    if ANNOUNCED_ENV in os.environ:
        from opt_core.autoload import patch_attr_at_import

        for step, wrap in ("convert_msa_to_new_format", _compared), ("msa_search", _if_announced):
            patch_attr_at_import("runner.msa_search", step, wrap, tag="opendde-opt", name="checking what is sent")


def announce(jobs: list) -> bool:
    """Say which jobs will be sent, and allow no others, even after a restart. Return whether there are any."""
    first = os.environ.setdefault(ANNOUNCED_ENV, digest(jobs))
    send_only_what_was_announced()
    if first == digest(jobs) and (names := [repr(name) for name, _ in _to_send(jobs)]):
        listed = ", ".join(names[:10]) + f" and {len(names) - 10} more" * (len(names) > 10)
        print(
            f"{PREFIX} NOTE OPENDDE_REMOTE_MSA=1 is set, so every protein sequence of these jobs will be sent to "
            f"{host()} to search for MSAs: {listed}. Any MSA files given for those jobs won't be used",
            file=sys.stderr,
            flush=True,
        )
    return bool(_to_send(jobs))


def _stop_at_failure(record) -> bool:
    if (
        str(record.msg).startswith("Paired MSA search failed")
        and len(set(record.exc_info[2].tb_frame.f_locals["seqs"])) == 1
    ):
        return True  # Identical chains need no pairing.
    if "falling back to query-only" in str(record.msg):
        cause = (
            repr(record.exc_info[1])
            if record.exc_info
            else f"the server's answer for {record.args[0]} is for another sequence"
        )
        print(
            f"{PREFIX} ERROR: an MSA search failed, so nothing was predicted. Cause: {cause}. Try again "
            "with a new output folder",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(1)
    return True


def stop_at_a_failed_search() -> None:
    """Exit on a failed search instead of predicting without MSAs."""
    logging.getLogger("opendde.data.msa.msa_service_client").addFilter(_stop_at_failure)


def run(query: str, out_dir: str, flags: list) -> str:
    """Search as OpenDDE would, and return the path of a query that names the results."""
    import click

    from . import frozen, inputs, stack

    stack._disarm_autoload()  # This process runs no model.
    frozen.check_msa_paths()
    from runner import batch_inference as upstream
    from runner.cli import opendde_cli

    try:  # Send nothing for a command that OpenDDE would reject.
        options = opendde_cli.get_command(None, "pred").make_context("pred", ["-i", query, *flags]).params
        for seed in options["seeds"].split(",") if options["seeds"] else ():
            upstream.validate_inference_seed(seed.strip(), location="--seeds")
        if options["load_checkpoint_path"]:
            os.stat(options["load_checkpoint_path"])
        upstream._validate_input_collection(upstream._discover_inference_jsons(query, out_dir))
    except click.UsageError as error:
        error.show()
        sys.exit(error.exit_code)
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(f"{PREFIX} ERROR: this run can't start, so nothing was sent. Cause: {error}")
    seeded = {options["seeds"] is not None or bool(job.get("modelSeeds")) for job in inputs.load_query(query)}
    if len(seeded) > 1 or not options["use_msa"] or options["input"] != query:
        return query  # The launcher or its ranks will refuse this run.
    return upstream.preprocess_input(query, out_dir)
