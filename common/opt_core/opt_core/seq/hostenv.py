"""Detect usable CPU cores and size host worker pools from them."""

from __future__ import annotations

import os
from typing import Dict, Mapping, Optional


def cgroup_cpu_quota() -> dict:
    """Return the container's CPU quota in whole CPUs and its source."""
    n_host = os.cpu_count() or 1
    try:
        with open("/sys/fs/cgroup/cpu.max") as fh:
            v = fh.read().split()
        if v and v[0] != "max":
            return {"cpus": max(1, -(-int(v[0]) // int(v[1]))), "source": "cgroup v2 cpu.max", "cpu_count": n_host}
    except (OSError, ValueError, IndexError):
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as fh:
            q = int(fh.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as fh:
            per = int(fh.read())
        if q > 0 and per > 0:
            return {"cpus": max(1, -(-q // per)), "source": "cgroup v1 cfs quota", "cpu_count": n_host}
    except (OSError, ValueError):
        pass
    try:
        return {"cpus": len(os.sched_getaffinity(0)), "source": "sched_getaffinity", "cpu_count": n_host}
    except (AttributeError, OSError):
        return {"cpus": n_host, "source": "os.cpu_count", "cpu_count": n_host}


def affinity_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def deliverable_cores() -> dict:
    """Count the usable cores, limited by CPU affinity and the cgroup quota."""
    q = cgroup_cpu_quota()
    aff = affinity_count()
    return {
        "cores": max(1, min(aff, q["cpus"])),
        "affinity": aff,
        "quota": q["cpus"],
        "quota_source": q["source"],
        "cpu_count": q["cpu_count"],
    }


def pool_size(
    *,
    margin: int,
    floor: int,
    cap: Optional[int] = None,
    override_env: Optional[str] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> dict:
    """Size a host worker pool as max(floor, min(cap, cores) - margin).

    An integer value in the `override_env` environment variable overrides this.
    """
    env = os.environ if environ is None else environ
    d = deliverable_cores()
    usable = d["cores"] if cap is None else min(int(cap), d["cores"])
    n = max(int(floor), usable - int(margin))
    form = "max({f}, min({c}, cores={k}) - {m})".format(
        f=int(floor), c="inf" if cap is None else int(cap), k=d["cores"], m=int(margin)
    )
    override, override_error = False, None
    raw = env.get(override_env) if override_env else None
    if raw is not None and raw != "":
        try:
            n = int(raw)
            override = True
            form = "{name}={value}".format(name=override_env, value=n)
        except ValueError:
            override_error = "{name}={value!r} is not an integer; ignored".format(name=override_env, value=raw)
    out = {
        "threads": max(0, n),
        "form": form,
        "override": override,
        "override_env": override_env,
        "override_error": override_error,
    }
    out.update(d)
    return out


def line_fields(record: Mapping, key: str = "pool") -> Dict[str, str]:
    """Format a `pool_size` record as a dict of string fields."""
    fields = {
        key: str(record["threads"]),
        "cores": str(record["cores"]),
        "quota": "{q}({s})".format(q=record["quota"], s=str(record["quota_source"]).replace(" ", "_")),
        "affinity": str(record["affinity"]),
    }  # type: Dict[str, str]
    if record.get("override"):
        fields[key + "_override"] = str(record.get("override_env"))
    if record.get("override_error"):
        fields[key + "_override_error"] = str(record["override_error"])
    return fields
