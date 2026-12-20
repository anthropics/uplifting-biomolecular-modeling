"""Count the CPUs available to this container for sizing worker pools.

Uses the smallest of the cgroup quota, affinity mask and os.cpu_count().
"""

import os


def _read(p):
    try:
        return open(p).read().strip()
    except Exception:
        return None


def cgroup_cpu_quota():
    """Return the cgroup's CPU limit, or None if unlimited or unreadable."""
    v2 = _read("/sys/fs/cgroup/cpu.max")
    if v2:
        parts = v2.split()
        if parts and parts[0] != "max":
            try:
                return float(parts[0]) / float(parts[1])
            except Exception:
                pass
    q, per = _read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), _read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if q and per:
        try:
            if int(q) > 0:
                return int(q) / int(per)
        except Exception:
            pass
    return None


def effective_cpus():
    cands = []
    q = cgroup_cpu_quota()
    if q:
        cands.append(max(1, int(q)))
    try:
        cands.append(len(os.sched_getaffinity(0)))
    except Exception:
        pass
    cands.append(os.cpu_count() or 1)
    return max(1, min(cands))


def pool_form(requested=None):
    q = cgroup_cpu_quota()
    try:
        aff = len(os.sched_getaffinity(0))
    except Exception:
        aff = None
    eff = effective_cpus()
    return {
        "pool_form": "cgroup_quota" if q else ("sched_affinity" if aff else "os.cpu_count"),
        "cgroup_cpu_quota": q,
        "sched_affinity": aff,
        "host_cpu_count": os.cpu_count(),
        "cpus_effective": eff,
        "requested": requested,
        "used": (min(requested, eff) if requested else eff),
        "home": "chrombpnet_fastkit.hostres",
    }


def cap(requested):
    """Clamp a pool size to [1, effective_cpus()]."""
    return max(1, min(int(requested), effective_cpus()))
