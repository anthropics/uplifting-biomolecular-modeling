"""Exit fast once all outputs are on disk."""

import errno, os, sys, json


def exit_fast(stamp_path, outputs=(), env="K1_EXIT_TEARDOWN"):
    """Check and fsync outputs, then call os._exit(0) unless the variable named by `env` is "1".

    Call only at the end of a successful run.
    """
    with open(stamp_path) as f:
        json.load(f)  # Raises if the file at `stamp_path` is truncated or not valid JSON.
    for p in list(outputs) + [stamp_path]:
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            raise RuntimeError(f"[chrombpnet_k1] An output file is missing or empty: {p}")
        fd = os.open(p, os.O_RDONLY)
        try:
            os.fsync(fd)
        except OSError as e:
            if e.errno not in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP):
                raise  # Some file systems have no fsync.
        finally:
            os.close(fd)
    if os.environ.get(env, "0") == "1":
        return "teardown"
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
