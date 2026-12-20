"""Importable stub of jax.experimental.serialize_executable whose functions raise."""


def serialize(compiled):
    raise RuntimeError("stand-in stack: no executable to serialize")


def deserialize_and_load(serialized, in_tree, out_tree, backend=None, execution_devices=None):
    raise RuntimeError("stand-in stack: no executable to load")
