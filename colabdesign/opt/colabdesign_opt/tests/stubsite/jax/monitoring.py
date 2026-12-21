"""Stub of `jax.monitoring` that records listeners."""

_events, _durations = [], []


def register_event_listener(f):
    _events.append(f)


def register_event_duration_secs_listener(f):
    _durations.append(f)
