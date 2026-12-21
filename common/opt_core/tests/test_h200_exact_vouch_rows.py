"""Tests for H200 `exact` mode entries in the kernel tables."""

import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.dirname(HERE)
K = os.path.join(CORE, "opt_core", "kernels")
TABLES = {
    "trimul": os.path.join(K, "trimul", "TRIMUL_CELLS.json"),
    "triattn": os.path.join(K, "triattn", "TRIATTN_CELLS.json"),
    "ln": os.path.join(K, "ln", "LN_CELLS.json"),
    "apb": os.path.join(K, "apb", "APB_CELLS.json"),
}
FIXTURE = os.path.join(HERE, "fixtures", "h200_exact_vouch_rows.json")

# SHA-256 of select() results for GPUs other than H200. Update only for an intended change.
GOLDEN_H100_A100 = "ff47822043c9096780faa36fa2cc69619f3009d698160c5307b7465a43e3f8dd"


def _h100_spelling(fam, word):
    if fam == "trimul":
        assert word.startswith("NVIDIA_H200:"), word
        return "H100:" + word[len("NVIDIA_H200:") :]
    if fam == "triattn":
        assert word.endswith("|H200") and word.count("|") == 3, word
        return word[: -len("|H200")]
    assert word.startswith("H200:torch"), word
    return "H100:" + word[len("H200:") :]


def test_h200_rows_are_parity_subset():
    rows = json.load(open(FIXTURE, encoding="utf-8"))["rows"]
    assert rows, "empty fixture"
    tabs = {f: json.load(open(p, encoding="utf-8")) for f, p in TABLES.items()}
    for r in rows:
        fam, key, arm, word = r["family"], r["cell"], r["arm"], r["stack"]
        cell = tabs[fam]["cells"][key]
        lst = (cell.get("vouched_on") or {}).get(arm)
        assert isinstance(lst, list) and word in lst, (fam, key, arm, word)
        assert lst.count(word) == 1, ("duplicate", fam, key, arm, word)
        h100 = _h100_spelling(fam, word)
        if fam == "trimul":
            cls = str(((cell.get("class") or {}).get(arm) or {}).get(h100, ""))
            assert h100 in lst or cls.startswith("bitwise"), ("H200 row wider than the H100 claim", fam, key, arm, word)
        else:
            assert h100 in lst, ("H200 row wider than the H100 claim", fam, key, arm, word)
    for fam, t in tabs.items():
        for key, cell in t["cells"].items():
            for arm, lst in (cell.get("vouched_on") or {}).items():
                if isinstance(lst, list):
                    assert len(lst) == len(set(lst)), ("duplicate vouch entries", fam, key, arm)


def _bucket(key):
    m = re.search(r"\|N<=(\d+)", key)
    return int(m.group(1)) if m else None


def golden_digest():
    """Hash kernel selection results as if no cuEquivariance ops package were installed."""
    from opt_core.kernels import triattn as KA
    from opt_core.kernels.triattn import exact_member as EM

    installed, EM.ops_distribution = EM.ops_distribution, (lambda: None)
    KA.select_cache_clear()
    try:
        return _golden_digest()
    finally:
        EM.ops_distribution = installed
        KA.select_cache_clear()


def _golden_digest():
    os.environ.setdefault("MODEL_OPT_CENSUS", "0")
    from opt_core.kernels import trimul as KT, triattn as KA, ln as KL, apb as KP

    h = hashlib.sha256()
    n = 0

    def rec(*parts):
        nonlocal n
        n += 1
        h.update(json.dumps(parts, sort_keys=True, default=str).encode())

    def res(fn):
        try:
            s = fn()
        except Exception as e:  # noqa: BLE001
            return (
                "R",
                type(e).__name__,
                str(getattr(e, "row", "")),
                str(getattr(e, "fallback", "")),
                str(getattr(e, "kind", ""))[:80],
            )
        return ("S", str(getattr(s, "row", "")), str(getattr(s, "variant", "") or getattr(s, "config_word", "") or ""))

    def stacks(fam, t):
        st = set()
        for c in t["cells"].values():
            for fld in ("fast_per_stack", "exact_per_stack", "big_per_stack", "stock_row", "stacks"):
                v = c.get(fld)
                if isinstance(v, dict):
                    st |= set(v.keys())
            for lst in (c.get("vouched_on") or {}).values():
                if isinstance(lst, list):
                    st |= set(lst)
        return sorted(
            s for s in st if isinstance(s, str) and "H200" not in s and "A100_40" not in s and "A100-40GB" not in s
        )

    t = KT.table()
    sts = stacks("trimul", t)
    for key in sorted(t["cells"]):
        p = key.split("|")
        if len(p) < 7 or "+" in key:
            continue
        cc, prec, C, H, N, dirw, pas = p[0], p[1], int(p[2][1:]), int(p[3][1:]), _bucket(key), p[5], p[6]
        sdt = "bf16" if prec in ("bf16", "f32z_bf16") else "fp32"
        kw = dict(
            residency=("fp32" if prec == "f32z_bf16" else None), backward=(pas == "fwdbwd"), tf32=(prec == "tf32")
        )
        for st in sts:
            if (cc == "9.0") != st.startswith("H100:"):
                continue
            for w in ("fast", "big", "exact"):
                rec(
                    "trimul",
                    key,
                    w,
                    st,
                    res(
                        lambda: KT.select(
                            cc, sdt, C, H, N, "outgoing" if dirw != "in" else "incoming", word=w, stack=st, **kw
                        )
                    ),
                )
    t = KA.table()
    eks = set()
    for c in t["cells"].values():
        for lst in (c.get("vouched_on") or {}).values():
            eks |= set(x for x in lst if isinstance(x, str) and x.count("|") == 2)
    for R in t["rows"].values():
        eks |= set(x for x in (R.get("vouched_on") or []) if isinstance(x, str) and x.count("|") == 2)
    for key in sorted(t["cells"]):
        p = key.split("|")
        cc, dtype, D, H, N, dirw = p[0], p[1], int(p[2][1:]), int(p[3][1:]), _bucket(key), p[5]
        cct = tuple(int(x) for x in cc.split("."))
        for ek in sorted(e for e in eks if e.startswith(cc + "|")):
            lib = ek.split("|")[2]
            for w in ("exact", "exact_headsplit"):
                rec(
                    "triattn",
                    key,
                    w,
                    ek,
                    res(lambda: KA.select(cct, dtype, D, H, N, dirw, word=w, exact_stack=ek, lib=lib)),
                )
    t = KL.table()
    sts = stacks("ln", t)
    for key in sorted(t["cells"]):
        p = key.split("|")
        cc, dtw, cellw, N, timing, pas = p[0], p[1], p[2], _bucket(key), p[4], p[5]
        dt, widen, outw = {
            "fp32": ("fp32", False, None),
            "bf16": ("bf16", False, None),
            "bf16w": ("bf16", True, None),
            "bf16o": ("bf16", True, "bf16"),
        }.get(dtw, (dtw, False, None))
        m = re.search(r"_c(\d+)", cellw)
        C = int(m.group(1)) if m else None
        cct = tuple(int(x) for x in cc.split("."))
        for st in sts:
            if (cc == "9.0") != st.startswith("H100:"):
                continue
            for w in ("fast", "big", "exact"):
                rec(
                    "ln",
                    key,
                    w,
                    st,
                    res(
                        lambda: KL.select(
                            cct, dt, cellw, N, word=w, widen=widen, out=outw, timing=timing, pass_=pas, stack=st, C=C
                        )
                    ),
                )
    t = KP.table()
    sts = stacks("apb", t)
    for key in sorted(t["cells"]):
        p = key.split("|")
        cc, dtype, cellw, S, N, timing = p[0], p[1], p[2], int(p[3][1:]), _bucket(key), p[5]
        Hh = Dd = cz = None
        m = re.match(r"(dit|pf|msarow|atom)_h(\d+)d(\d+)", cellw)
        if m:
            Hh, Dd = int(m.group(2)), int(m.group(3))
        m = re.match(r"bias_c(\d+)h(\d+)", cellw)
        if m:
            Hh, cz = int(m.group(2)), int(m.group(1))
        cct = tuple(int(x) for x in cc.split("."))
        for st in sts:
            if (cc == "9.0") != st.startswith("H100:"):
                continue
            for w in ("fast", "big", "exact"):
                rec(
                    "apb",
                    key,
                    w,
                    st,
                    res(
                        lambda: KP.select(
                            cct,
                            dtype,
                            cellw,
                            N,
                            word=w,
                            samples=S,
                            timing=timing,
                            stack=st,
                            head_dim=Dd,
                            heads=Hh,
                            c_z=cz,
                        )
                    ),
                )
    return h.hexdigest(), n


def test_h100_a100_selection_golden():
    digest, n = golden_digest()
    assert n > 50000, n
    assert digest == GOLDEN_H100_A100, (
        "H100/A100 selection stream moved (%d decisions): %s -- re-pin GOLDEN_H100_A100 only with the reason stated"
        % (n, digest)
    )


if __name__ == "__main__":
    d, n = golden_digest()
    print(d, n)
