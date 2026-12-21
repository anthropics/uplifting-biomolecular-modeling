"""Parse each input in a fresh child of a fork server, as if in a new Boltz CLI process.

RDKit's conformer RNG is process-global, so a reused process would change SMILES ligand conformers.
Start the fork server before this process parses any input, since children inherit its RNG state.
With several GPUs, only rank 0 parses.
"""

from __future__ import annotations

import atexit
import contextlib
import io
import os
import sys
import threading
import traceback
from typing import NamedTuple, Optional, Sequence, Tuple

PREFIX = "[boltz2-opt prep]"
PARSE_ONE = "boltz2_opt.prep:parse_one"
PRELOAD = ("boltz.main",)  # Imported once so each child starts with boltz loaded.
PROCESSED = "processed"
NOT_VISIBLE = "rank0_processed_dir_not_visible"
PARSE_WHAT = "parse"


MSA_LOGIN = {
    "msa_server_username": "BOLTZ_MSA_USERNAME",
    "msa_server_password": "BOLTZ_MSA_PASSWORD",
    "api_key_value": "MSA_API_KEY_VALUE",
    "api_key_header": "BOLTZ_MSA_API_KEY_HEADER",
}


def parse_one(yaml: str, out_dir: str, ccd_path: str, mol_dir: str, digest=None, **process_inputs_kw) -> None:
    """Parse one input as `boltz predict` does."""
    from pathlib import Path
    from rdkit import Chem
    from boltz.main import check_inputs, process_inputs
    from . import misread, sources

    misread.install()
    # Upstream sets this in main.py predict(), before process_inputs.
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    if (
        process_inputs_kw.get("use_msa_server")
        and process_inputs_kw.get("msa_server_url", sources.PUBLIC).rstrip("/") != sources.PUBLIC
    ):
        process_inputs_kw |= {name: os.environ.get(variable) for name, variable in MSA_LOGIN.items()}
    data = check_inputs(Path(yaml))
    with sources.parsing(os.fspath(yaml), out_dir, process_inputs_kw, digest):
        process_inputs(
            data=data, out_dir=Path(out_dir), ccd_path=Path(ccd_path), mol_dir=Path(mol_dir), **process_inputs_kw
        )


class Result(NamedTuple):
    """Call result. `rc` is 0 on success, 1 on an exception, or 2 if the child died."""

    rc: int
    out: str
    err: str


def _fork() -> int:
    """Fork a child that is terminated when this thread exits.

    An orphaned parser could write into a later run's output.
    """
    from opt_core.process import sigterm_on_parent_exit

    tie = sigterm_on_parent_exit()
    if not (pid := os.fork()) and tie:
        tie()
    return pid


class Zygote:
    """Fork server that forks a fresh child for each parse. Not thread-safe."""

    def __init__(self, preload: Sequence[str] = PRELOAD):
        self.preload = tuple(preload)
        self.pid: Optional[int] = None
        self.forked_at: Optional[str] = None
        self.cuda_initialized_at_fork: Optional[bool] = None
        self.threads_at_fork: Optional[int] = None
        self._conn = None
        self._seq = 0

    def start(self, forked_at: str = "first_use") -> "Zygote":
        if self.pid is not None:
            return self
        from multiprocessing import Pipe

        parent_end, child_end = Pipe(duplex=True)
        torch = sys.modules.get("torch")
        self.cuda_initialized_at_fork = bool(
            torch is not None and getattr(torch, "cuda", None) is not None and torch.cuda.is_initialized()
        )
        self.threads_at_fork = threading.active_count()
        self.forked_at = forked_at
        sys.stdout.flush()
        sys.stderr.flush()
        pid = _fork()
        if pid == 0:
            parent_end.close()
            try:
                self._serve(child_end)
            finally:
                os._exit(0)
        child_end.close()
        self.pid, self._conn = pid, parent_end
        atexit.register(self.close)
        sys.stderr.write(
            f"{PREFIX} zygote pid={pid} forked_at={forked_at} "
            f"cuda_initialized={self.cuda_initialized_at_fork} threads={self.threads_at_fork} "
            f"preload={','.join(self.preload) or '-'} (each input is parsed in a fresh child process)\n"
        )
        sys.stderr.flush()
        return self

    def run(self, target: str, **kwargs) -> Result:
        if self.pid is None:
            self.start()
        self._seq += 1
        self._conn.send(("run", self._seq, target, kwargs))
        while True:
            try:
                tag, seq, rc, out, err = self._conn.recv()
            except EOFError:
                raise RuntimeError(f"{PREFIX} the input parsing process (zygote, pid {self.pid}) has exited") from None
            if seq == self._seq:  # Skip stale replies from earlier calls.
                return Result(int(rc), out, err)

    def parse(self, yaml: str, out_dir: str, ccd_path: str, mol_dir: str, **process_inputs_kw) -> Result:
        """Parse one input in a fresh zygote child and share the result with other ranks.

        Failed results are shared too, so other ranks don't hang.
        """
        res = self.run(PARSE_ONE, yaml=yaml, out_dir=out_dir, ccd_path=ccd_path, mol_dir=mol_dir, **process_inputs_kw)
        return share_parse(res, out_dir)

    def describe(self) -> dict:
        return {
            "zygote_pid": self.pid,
            "forked_at": self.forked_at,
            "cuda_initialized_at_fork": self.cuda_initialized_at_fork,
            "threads_at_fork": self.threads_at_fork,
            "preload": list(self.preload),
            "calls": self._seq,
        }

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.send(("stop", 0, None, None))
            except (BrokenPipeError, OSError):
                pass
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None
        if self.pid is not None:
            try:
                os.waitpid(self.pid, 0)
            except ChildProcessError:
                pass
            self.pid = None

    def _serve(self, conn) -> None:
        for m in self.preload:
            try:
                __import__(m)
            except Exception as e:
                sys.stderr.write(f"{PREFIX} zygote preload of {m} failed: {type(e).__name__}: {e}\n")
                sys.stderr.flush()
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                return
            if not isinstance(msg, tuple) or msg[0] != "run":
                return
            _, seq, target, kwargs = msg
            sys.stdout.flush()
            sys.stderr.flush()
            pid = _fork()
            if pid == 0:
                rc, out, err = _call_captured(target, kwargs)
                code = 0
                try:
                    conn.send(("done", seq, rc, out, err))
                except BaseException:  # Exit nonzero so the zygote reports the failure.
                    code = 3
                os._exit(code)
            _, status = os.waitpid(pid, 0)
            if status != 0:
                how = f"signal {os.WTERMSIG(status)}" if os.WIFSIGNALED(status) else f"exit {os.WEXITSTATUS(status)}"
                conn.send(
                    (
                        "done",
                        seq,
                        2,
                        "",
                        f"{PREFIX} the child process parsing this input exited without returning a result ({how})\n",
                    )
                )


def _call_captured(target: str, kwargs: dict) -> Tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            mod_name, _, fn_name = target.partition(":")
            mod = __import__(mod_name, fromlist=["_"])
            getattr(mod, fn_name)(**kwargs)
        except BaseException:  # Catch SystemExit too, so every failure of the target is reported.
            rc = 1
            err.write(traceback.format_exc())
    return rc, out.getvalue(), err.getvalue()


def rank_env() -> Tuple[int, int]:
    from opt_core.mem.rowpair import launch

    return int(launch.world_size()), int(launch.rank())


def _processed_dir(out_dir: str) -> str:
    return os.path.join(os.path.abspath(out_dir), PROCESSED)


def _readable(processed_dir: str) -> bool:
    return (
        os.path.isdir(processed_dir)
        and os.access(processed_dir, os.R_OK | os.X_OK)
        and os.path.isfile(os.path.join(processed_dir, "manifest.json"))
    )


def _all_ranks_see(processed_dir: str, ok: bool) -> None:
    """Raise on every rank if any rank cannot read rank 0's processed directory."""
    from opt_core.mem.rowpair import RowpairRefused, dist as D

    seen = D.comm().allgather_obj((int(D.comm().rank), bool(ok)))
    blind = [r for r, good in seen if not good]
    if blind:
        raise RowpairRefused(
            f"{NOT_VISIBLE}: {processed_dir} is not readable from rank(s) {blind}. With n_gpu > 1, all ranks must run "
            "on one node and share a filesystem.",
            lever="n_gpu",
        )


# Call counter that forms each parse result's broadcast key, `parse/<n>`.
# The count must stay the same on every rank so the keys match.
_CALLS = {"parse": 0}


def _parse_key() -> str:
    _CALLS["parse"] += 1
    return f"{PARSE_WHAT}/{_CALLS['parse']}"


def share_parse(res: Result, out_dir: str) -> Result:
    """On rank 0, send the parse result and the processed directory's path to other ranks."""
    from opt_core.mem.rowpair import RowpairRefused, dist as D

    if not D.is_dist():
        if rank_env()[0] > 1:
            raise RowpairRefused(
                f"{PREFIX} rank {rank_env()[1]} of {rank_env()[0]} has no process group to send its parse result to",
                lever="n_gpu",
            )
        return res
    from opt_core.mem.rowpair import rankdata as RD

    pdir = _processed_dir(out_dir)
    RD.broadcast_features(
        {"rc": int(res.rc), "out": res.out, "err": res.err, "processed_dir": pdir},
        src=0,
        key=_parse_key(),
        what=PARSE_WHAT,
        carry_rng=False,
    )
    _all_ranks_see(pdir, _readable(pdir) if int(res.rc) == 0 else True)  # A failed parse may leave no manifest.
    return res


class Receiver:
    """Replacement for Zygote on ranks > 0 that receives rank 0's parse result."""

    def __init__(self):
        self.P, self.rank = rank_env()
        self.calls = 0
        self.last: Optional[dict] = None

    def start(self, forked_at: str = "first_use") -> "Receiver":
        return self

    def parse(self, yaml: str, out_dir: str, ccd_path: str, mol_dir: str, **process_inputs_kw) -> Result:
        from opt_core.mem.rowpair import RowpairRefused, dist as D, rankdata as RD

        if not D.is_dist():
            raise RowpairRefused(
                f"{PREFIX} rank {self.rank} of {self.P} has no process group to receive the parse result from rank 0",
                lever="n_gpu",
            )
        self.calls += 1
        got = RD.broadcast_features(None, src=0, key=_parse_key(), what=PARSE_WHAT, carry_rng=False).feats
        pdir = str(got["processed_dir"])
        ok = _readable(pdir) if int(got["rc"]) == 0 else True  # A failed parse may leave no manifest.
        _all_ranks_see(pdir, ok)
        linked, set_aside = _link_processed(out_dir, pdir) if int(got["rc"]) == 0 else (None, None)
        self.last = {"rank": self.rank, "rc": int(got["rc"]), "processed": pdir, "link": linked, "set_aside": set_aside}
        sys.stderr.write(
            f"{PREFIX} rank={self.rank} processed=rank0 {RD.data_form_word(data_form())} rc={int(got['rc'])} dir={pdir}"
            + (f" link={linked}" if linked else "")
            + (f" set_aside={set_aside}" if set_aside else "")
            + "\n"
        )
        sys.stderr.flush()
        return Result(int(got["rc"]), str(got["out"]), str(got["err"]))

    def run(self, target: str, **kwargs) -> Result:
        from opt_core.mem.rowpair import RowpairRefused

        raise RowpairRefused(
            f"{PREFIX} rank {self.rank} cannot run a zygote child ({target}): with n_gpu > 1, "
            "only rank 0 parses inputs",
            lever="n_gpu",
        )

    def describe(self) -> dict:
        return {
            "zygote_pid": None,
            "forked_at": None,
            "rank": self.rank,
            "ranks": self.P,
            "processed_from": "rank0",
            "data_form": data_form(),
            "calls": self.calls,
            "last": self.last,
        }

    def close(self) -> None:
        return None


def _link_processed(out_dir: str, rank0_dir: str) -> Tuple[Optional[str], Optional[str]]:
    """Symlink `<out_dir>/processed` to rank 0's directory, moving any existing directory aside."""
    mine = _processed_dir(out_dir)
    if not os.path.islink(mine) and os.path.realpath(mine) == os.path.realpath(rank0_dir):
        return None, None
    os.makedirs(os.path.dirname(mine), exist_ok=True)
    set_aside = None
    if os.path.islink(mine):
        os.unlink(mine)
    elif os.path.exists(mine):
        n = 0
        while os.path.exists(f"{mine}.rank_local.{n}"):
            n += 1
        set_aside = f"{mine}.rank_local.{n}"
        os.rename(mine, set_aside)
    os.symlink(rank0_dir, mine)
    return mine, set_aside


def data_form() -> str:
    from .rowpair_msa import FEATS_FORM

    return FEATS_FORM


_ZYGOTE = None


def _new(preload: Sequence[str] = PRELOAD):
    """Return a Zygote, or a Receiver on ranks > 0."""
    P, rank = rank_env()
    if P > 1 and rank > 0:
        sys.stderr.write(
            f"{PREFIX} rank={rank} of {P}: no zygote. Rank 0 parses every input, and this rank receives its result "
            "and processed directory.\n"
        )
        sys.stderr.flush()
        return Receiver()
    return Zygote(preload)


def start(forked_at: str = "launch", preload: Sequence[str] = PRELOAD):
    """Start the process-wide zygote if not already started.

    Call this before CUDA is initialized or any optimization is applied.
    """
    global _ZYGOTE
    if _ZYGOTE is None:
        _ZYGOTE = _new(preload)
    return _ZYGOTE.start(forked_at=forked_at)


def zygote():
    """Return the process-wide zygote or receiver, starting it if needed."""
    global _ZYGOTE
    if _ZYGOTE is None:
        _ZYGOTE = _new()
    if isinstance(_ZYGOTE, Zygote) and _ZYGOTE.pid is None:
        _ZYGOTE.start(forked_at="first_use")
    return _ZYGOTE


def close() -> None:
    global _ZYGOTE
    if _ZYGOTE is not None:
        _ZYGOTE.close()
        _ZYGOTE = None


def reset_for_tests() -> None:
    close()
    _CALLS["parse"] = 0
