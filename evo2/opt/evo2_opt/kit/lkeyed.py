"""Caches keyed by sequence length that keep entries for one length at a time."""

_REGISTRY: list = []


class OneLength(dict):
    resident = None
    evictions = 0

    def __init__(self, name: str, l_index: int = 1):
        super().__init__()
        self.name, self.l_index = name, l_index
        _REGISTRY.append(self)

    def __setitem__(self, key, value):
        hold(int(key[self.l_index]))
        super().__setitem__(key, value)


def hold(L: int) -> bool:
    """Make L the resident length, clearing all caches if it changed."""
    L = int(L)
    if OneLength.resident == L:
        return False
    released = any(len(s) for s in _REGISTRY)
    for s in _REGISTRY:
        dict.clear(s)
    if released:
        OneLength.evictions += 1
    OneLength.resident = L
    return released


def clear_all() -> None:
    for s in _REGISTRY:
        dict.clear(s)
    OneLength.resident = None


def resident_length():
    return OneLength.resident
