"""Chain hooks on an instance's methods.

Hooks must be removed in reverse order.
"""

__all__ = ["chain_install", "chain_next", "chain_uninstall", "is_same_hook"]


def chain_install(obj, fn, attr="forward"):
    prev = vars(obj).get(attr)
    setattr(obj, attr, fn)
    return prev


def chain_next(obj, prev, *args, attr="forward", **kwargs):
    """Call the previous hook, or else the class method resolved at call time."""
    if prev is not None:
        return prev(*args, **kwargs)
    return getattr(type(obj), attr)(obj, *args, **kwargs)


def is_same_hook(cur, fn):
    return cur is fn or (
        getattr(cur, "__self__", None) is getattr(fn, "__self__", object())
        and getattr(cur, "__func__", None) is getattr(fn, "__func__", object())
    )


def chain_uninstall(obj, fn, prev, tag="[evo2-gen]", attr="forward"):
    """Restore the previous hook, raising if a later hook sits on top."""
    cur = vars(obj).get(attr)
    if not is_same_hook(cur, fn):
        raise RuntimeError(
            f"{tag} Cannot uninstall, because the model's {attr} has since been replaced by {cur!r}. Remove that first."
        )
    if prev is None:
        del obj.__dict__[attr]
    else:
        obj.__dict__[attr] = prev
