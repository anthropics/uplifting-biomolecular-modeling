"""Rewrite the Enformer SavedModel's prediction graph.

Optimizations replace groups of nodes, and the rebuilt function reuses the original captured variables.
"""

from __future__ import annotations

import functools
import hashlib
from typing import Callable, Dict, List

from . import _runtime

MOST_WINDOWS = 14  # Above this, stem tensors exceed 2**31 elements and upstream aborts.
ORIGINAL_DIGEST = "394075459a7a7935"  # Expected hash of DeepMind's Enformer graph.
# TensorFlow adds these private attributes itself. Any other could change how the graph runs.
ROUTINE_ATTRS = {"_construction_context", "_user_specified_name"}


class Graph:
    """Mutable view of a GraphDef for node-level rewrites."""

    def __init__(self, graph_def, cf=None):
        self.gd = graph_def
        self.cf = cf
        self.nodes = {n.name: n for n in graph_def.node}
        self.removed = set()
        self.checks = []  # Boolean tensors that must all be true to use the outputs.
        self.alias = {}
        self.input_crop = None  # Input positions (lo, hi) to crop before calling the graph, or None.

    @property
    def device(self) -> str:
        device = next((t.device for t in self.cf.captured_inputs if t.dtype.name == "resource"), "")
        return "/GPU:0" if "CPU" in device else device

    def evaluate(self, names: List[str]) -> list:
        """Evaluate input-independent tensors `names` in the current graph as numpy arrays."""
        import numpy as np
        import tensorflow as tf

        if self.cf is None:
            raise RuntimeError("Graph.evaluate needs the concrete function")
        fn = rebuild_outputs(self.cf, self.sub_graph(names), [n + ":0" for n in names])
        spec = self.cf.structured_input_signature[0][0]
        dims = self.node(self.producer(self.cf.inputs[0].name)).attr["shape"].shape.dim
        x = tf.zeros([1] + [int(d.size) for d in dims][1:], spec.dtype)
        out = fn._call_flat([x], fn.captured_inputs)  # noqa: SLF001
        out = out if isinstance(out, (list, tuple)) else [out]
        return [np.asarray(t.numpy()) for t in out]

    def watch(self, variables: List[str], values: list) -> None:
        """Add a check that `variables` still hold `values` bitwise."""
        import numpy as np
        from tensorflow.core.framework.types_pb2 import DT_BOOL, DT_INT64

        # Run after the first convolution has started, so that the check doesn't delay it.
        after = "^" + next(n.name for n in self.gd.node if n.op == "Conv2D")
        pairs, axis = self.const_i32("kit/watch/pairs", [-1, 2]), self.const_i32("kit/watch/axis", 0)
        reads = [
            self.add(f"kit/watch/read{i}", "ReadVariableOp", [v, after], dtype=True) for i, v in enumerate(variables)
        ]
        parts = [self.add(f"{r}/pairs", "Reshape", [r, pairs], T=True, Tshape_i32=True) for r in reads]
        now = self.add("kit/watch/now", "ConcatV2", parts + [axis], T=True, N=len(parts), Tidx_i32=True)
        then = self.const_f32("kit/watch/then", np.concatenate([v.reshape(-1, 2) for v in values]))
        bits = [self.add(f"{t}/bits", "Bitcast", [t], T=True) for t in (now, then)]
        equal = self.add("kit/watch/equal", "Equal", bits)
        result = self.add(
            "kit/watch/result", "Identity", [self.add("kit/watch/all", "All", [equal, axis], Tidx_i32=True)]
        )
        for name, attr, dtype in (
            (bits[0], "type", DT_INT64),
            (bits[1], "type", DT_INT64),
            (equal, "T", DT_INT64),
            (result, "T", DT_BOOL),
        ):
            self.node(name).attr[attr].type = dtype
        self.node(result).device = "/device:CPU:0"
        self.checks.append(result + ":0")

    def sub_graph(self, names: List[str]):
        from tensorflow.core.framework import graph_pb2

        gd = self.finish()
        nodes = {n.name: n for n in gd.node}
        keep, stack = set(), list(names) + [n.name for n in gd.node if n.op == "Placeholder"]
        while stack:
            nm = stack.pop()
            if nm not in keep:
                keep.add(nm)
                stack.extend(self.producer(i) for i in nodes[nm].input)
        out = graph_pb2.GraphDef()
        out.CopyFrom(gd)
        del out.node[:]
        out.node.extend(n for n in gd.node if n.name in keep)
        return out

    def digest(self) -> str:
        """Hash the graph's inputs and the nodes that feed outputs or stateful ops, ignoring weights.

        Attributes at their default values are skipped because newer TensorFlow versions add attributes.
        """
        from tensorflow.python.framework import op_def_registry

        outputs = output_names(self.cf)
        stateful = [
            n.name
            for n in self.gd.node
            if (op := op_def_registry.get(n.op)).is_stateful or any("func" in a.type for a in op.attr)
        ]
        nodes = [
            (
                n.name + n.device,
                n.op,
                [*n.input],
                sorted(
                    (a.name, n.attr[a.name].SerializeToString())
                    for a in op_def_registry.get(n.op).attr
                    if a.name in n.attr and n.attr[a.name] != a.default_value
                ),
            )
            for n in self.sub_graph([self.producer(t) for t in outputs] + stateful).node
        ]
        return hashlib.sha256(repr(([t.name for t in self.cf.inputs], outputs, sorted(nodes))).encode()).hexdigest()[
            :16
        ]

    def is_original(self) -> bool:
        private = {name for part in (self.cf.function_def, *self.gd.node) for name in part.attr if name.startswith("_")}
        return private <= ROUTINE_ATTRS and self.digest() == ORIGINAL_DIGEST

    def require_original(self) -> None:
        if not self.is_original():
            raise RuntimeError("the model's graph differs from the original Enformer's")

    def resolve(self, name: str) -> str:
        seen = set()
        while name in self.alias and name not in seen:
            seen.add(name)
            name = self.alias[name]
        return name

    def const_f32(self, name: str, value):
        import numpy as np
        from tensorflow.core.framework import attr_value_pb2, node_def_pb2, types_pb2
        from tensorflow.python.framework import tensor_util

        n = node_def_pb2.NodeDef(name=name, op="Const")
        n.attr["dtype"].CopyFrom(attr_value_pb2.AttrValue(type=types_pb2.DT_FLOAT))
        n.attr["value"].CopyFrom(
            attr_value_pb2.AttrValue(
                tensor=tensor_util.make_tensor_proto(np.ascontiguousarray(value, dtype=np.float32))
            )
        )
        self.gd.node.append(n)
        self.nodes[name] = self.gd.node[-1]
        return name

    def node(self, name: str):
        n = self.nodes.get(name)
        if n is None or name in self.removed:
            raise KeyError(f"node {name!r} not in the graph")
        return n

    def has(self, name: str, op: str | None = None) -> bool:
        n = self.nodes.get(name)
        return n is not None and name not in self.removed and (op is None or n.op == op)

    @staticmethod
    def producer(input_name: str) -> str:
        return input_name.lstrip("^").split(":")[0]

    def consumers(self, name: str) -> List:
        return [
            n for n in self.gd.node if n.name not in self.removed and any(self.producer(i) == name for i in n.input)
        ]

    def add(self, name: str, op: str, inputs: List[str], **attrs):
        from tensorflow.core.framework import attr_value_pb2, node_def_pb2, types_pb2

        if name in self.nodes and name not in self.removed:
            raise ValueError(f"node {name!r} already exists")
        n = node_def_pb2.NodeDef(name=name, op=op)
        n.input.extend(inputs)
        for k, v in attrs.items():
            if v is True and k in ("T", "dtype"):
                n.attr[k].CopyFrom(attr_value_pb2.AttrValue(type=types_pb2.DT_FLOAT))
            elif v is True and k.endswith("_i32"):
                n.attr[k[:-4]].CopyFrom(attr_value_pb2.AttrValue(type=types_pb2.DT_INT32))
            elif isinstance(v, bool):
                n.attr[k].CopyFrom(attr_value_pb2.AttrValue(b=v))
            elif isinstance(v, int):
                n.attr[k].CopyFrom(attr_value_pb2.AttrValue(i=v))
            elif isinstance(v, float):
                n.attr[k].CopyFrom(attr_value_pb2.AttrValue(f=v))
            elif isinstance(v, str):
                n.attr[k].CopyFrom(attr_value_pb2.AttrValue(s=v.encode()))
            elif isinstance(v, (list, tuple)):
                n.attr[k].CopyFrom(attr_value_pb2.AttrValue(list=attr_value_pb2.AttrValue.ListValue(i=list(v))))
            else:
                raise TypeError(f"unsupported node attribute {k}={v!r}")
        self.gd.node.append(n)
        self.nodes[name] = self.gd.node[-1]
        return name

    def const_i32(self, name: str, value):
        import numpy as np
        from tensorflow.core.framework import attr_value_pb2, node_def_pb2, types_pb2
        from tensorflow.python.framework import tensor_util

        n = node_def_pb2.NodeDef(name=name, op="Const")
        n.attr["dtype"].CopyFrom(attr_value_pb2.AttrValue(type=types_pb2.DT_INT32))
        n.attr["value"].CopyFrom(
            attr_value_pb2.AttrValue(tensor=tensor_util.make_tensor_proto(np.asarray(value, dtype=np.int32)))
        )
        self.gd.node.append(n)
        self.nodes[name] = self.gd.node[-1]
        return name

    def rewire(self, old: str, new: str) -> int:
        old_full = old if ":" in old else old + ":0"
        count = 0
        for n in self.gd.node:
            if n.name in self.removed:
                continue
            for i, inp in enumerate(n.input):
                full = inp if (":" in inp or inp.startswith("^")) else inp + ":0"
                if full == old_full:
                    n.input[i] = new
                    count += 1
        self.alias[old] = new
        return count

    def remove(self, names: List[str]) -> None:
        self.removed.update(names)

    def finish(self):
        """Return the edited GraphDef with removed nodes dropped."""
        from tensorflow.core.framework import graph_pb2

        for n in self.gd.node:
            if n.name in self.removed:
                continue
            for inp in n.input:
                if self.producer(inp) in self.removed:
                    raise RuntimeError(
                        f"cannot optimize the graph: {n.name} ({n.op}) still uses removed node {self.producer(inp)}"
                    )
        out = graph_pb2.GraphDef()
        out.CopyFrom(self.gd)
        del out.node[:]
        out.node.extend(n for n in self.gd.node if n.name not in self.removed)
        return out


def concrete_function(model):
    fns = list(model.predict_on_batch.concrete_functions)
    if len(fns) != 1:
        raise RuntimeError(f"predict_on_batch has {len(fns)} concrete functions (expected 1)")
    return fns[0]


def rebuild_outputs(cf, graph_def, outputs):
    from tensorflow.python.eager import wrap_function

    captures = {internal.name.split(":")[0]: external for external, internal in cf.graph.captures}
    return wrap_function.function_from_graph_def(graph_def, [t.name for t in cf.inputs], outputs, captures)


def output_names(cf) -> List[str]:
    """Return output tensor names, without the extra outputs that tracing a gradient appends."""
    from tensorflow.python.util import nest

    return [t.name for t in cf.outputs[: len(nest.flatten(cf.structured_outputs))]]


def rebuild(cf, graph_def, checks):
    from tensorflow.python.util import nest

    return rebuild_outputs(
        cf, graph_def, (nest.pack_sequence_as(cf.graph.structured_outputs, output_names(cf)), checks)
    )


def check_batch_size(size: int, error=ValueError) -> None:
    if size > MOST_WINDOWS:
        raise error(
            f"predict_on_batch takes at most {MOST_WINDOWS} sequences per call on a GPU, but got "
            f"{size}. Use a smaller batch"
        )


def rewrite(cf, levers: Dict[str, Callable[[Graph], dict]]):
    """Apply the given rewrites to the graph of `cf` and return `(predict, stats)`."""
    g = Graph(cf.graph.as_graph_def(), cf)
    device = g.device
    if "GPU" not in device:
        raise RuntimeError(
            "the model's variables are not on a single device, for example because of a tf.distribute strategy"
        )
    g.require_original()
    stats = {}
    for name, fn in levers.items():
        stats[name] = fn(g)
    new = rebuild(cf, g.finish(), g.checks)
    call, captured = new._call_flat, new.captured_inputs  # noqa: SLF001
    crop = g.input_crop
    without_constants = None

    def predict(x):
        nonlocal without_constants
        check_batch_size(x.shape[0])
        if without_constants is None:
            outputs, checks = call(
                [as_tensor(x) if crop is None else as_cropped_tensor(x, crop[0], crop[1], device)], captured
            )
            if all(checks):
                return outputs
            with _runtime._LOCK:
                if without_constants is None:
                    _runtime.log(
                        f"{_runtime.PREFIX} NOTE: the model's weights have changed, so its "
                        "graph is rewritten once more."
                    )
                    without_constants = rewrite_without_constants(cf, levers)
        return without_constants(x)

    # With `input_crop` set, `concrete_function` takes the cropped window, not the full input.
    predict.concrete_function = new
    predict.input_crop = crop
    return predict, stats


def rewrite_without_constants(cf, levers):
    """Return a predictor that reads current weights, or the original model if rewriting fails."""
    import tensorflow as tf

    try:
        return rewrite(cf, {name: fn for name, fn in levers.items() if name != "bnconst"})[0]
    except Exception as e:  # noqa: BLE001
        _runtime.log(
            f"{_runtime.PREFIX} WARNING: running the original model, with no speed-up: its graph could not be "
            f"rewritten ({type(e).__name__}: {e})"
        )
        return lambda x: cf(tf.convert_to_tensor(x, tf.float32))


def as_tensor(x):
    """Convert the argument to a float32 tensor, zero-copy via DLPack when possible.

    DLPack is used only in synchronous eager calls, where the upload finishes before the call returns.
    """
    import numpy as np
    import tensorflow as tf

    if (
        isinstance(x, np.ndarray)
        and x.dtype == np.dtype(np.float32)
        and x.flags.c_contiguous
        and x.flags.writeable
        and hasattr(x, "__dlpack__")
        and tf.executing_eagerly()
        and tf.config.experimental.get_synchronous_execution()
    ):
        return tf.experimental.dlpack.from_dlpack(x.__dlpack__())
    return tf.convert_to_tensor(x, tf.float32)


@functools.cache
def crop_function(lo: int, hi: int):
    import tensorflow as tf

    return tf.function(lambda x: x[:, lo:hi, :], autograph=False).get_concrete_function(tf.TensorSpec([None] * 3))


def as_cropped_tensor(x, lo: int, hi: int, device):
    """Return `x[:, lo:hi, :]` as a tensor, slicing numpy arrays on the host."""
    import numpy as np
    import tensorflow as tf

    if not isinstance(x, np.ndarray):
        return crop_function(lo, hi)(tf.convert_to_tensor(x, tf.float32))
    if x.shape[0] <= 1:
        return as_tensor(x[:, lo:hi, :])
    with tf.device(device):
        return tf.stack([as_tensor(x[i, lo:hi, :]) for i in range(x.shape[0])])
