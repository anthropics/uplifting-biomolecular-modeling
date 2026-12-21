"""Helpers for choosing kernel launch settings and formatting status labels."""

OFF = "off"
NOT_MEASURED = "not-measured"
SLOWER = "slower"
UNVERIFIED = "unverified"


def off_suffix(why: str = NOT_MEASURED) -> str:
    return "+%s(%s)" % (OFF, why or NOT_MEASURED)


def with_off(word: str, why: str = NOT_MEASURED) -> str:
    """Append `+off(why)` to a label, keeping the prefix that callers match on."""
    return str(word) + off_suffix(why)


def is_off_word(word) -> bool:
    return isinstance(word, str) and ("+" + OFF + "(") in word


def off_why(word) -> str:
    if not is_off_word(word):
        return ""
    tail = word.split("+" + OFF + "(", 1)[1]
    return tail[:-1] if tail.endswith(")") else tail.split(")", 1)[0]


def unverified_word(key: str) -> str:
    return "%s(%s)" % (UNVERIFIED, key)


def decide(
    *,
    pinned=None,
    candidate=None,
    allow_candidate: bool = False,
    measured_off: bool = False,
    why: str = NOT_MEASURED,
    miss_word: str = "",
    safe_lever: str = "",
    cc=None,
    dims=None,
    shape_word: str = "",
):
    """Return (kind, settings, label) for one key of a tuned-config table."""
    if pinned is not None:
        return "pinned", dict(pinned), ""
    if candidate is not None and allow_candidate:
        return "candidate", dict(candidate), "candidate"
    if candidate is not None or measured_off:
        return "off", None, with_off(miss_word, why)
    if safe_lever and cc is not None:
        from .safe_settings import safe_settings_for

        srow, refusal = safe_settings_for(safe_lever, cc, dims)
        if srow is not None:
            return "safe", dict(srow["settings"]), "no_cell:" + (shape_word or str(miss_word))
        if refusal:
            return "none", None, "%s+no_safe(%s)" % (miss_word, refusal)
    return "none", None, str(miss_word)


DEFAULT_CC = "9.0"  # Compute capability that the default settings were tuned for.


def name_default_row(net, table, cc, triton_mm, default_cc: str = DEFAULT_CC) -> None:
    """Report once that this GPU lacks tuned settings and uses the defaults."""
    from .safe_settings import cc_word, where_word, table_ccs, resolve_key

    w = cc_word(cc)
    if w is None or w == default_cc or net.note() is not None or resolve_key(table, cc, triton_mm) is not None:
        return
    net.inform(
        "no tuned configuration for cc %s" % w,
        where_word(cc, triton_mm),
        tuned=sorted(set([default_cc] + list(table_ccs(table))), key=lambda c: tuple(int(x) for x in c.split("."))),
    )
