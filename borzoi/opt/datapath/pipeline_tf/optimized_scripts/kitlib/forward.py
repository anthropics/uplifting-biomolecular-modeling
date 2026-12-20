"""Forward call for SeqNN that runs as a traced graph.

Follows upstream `SeqNN.__call__` (baskerville seqnn.py:1046-1060). The graph uses jit_compile=False
so XLA cannot change the results. TensorFlow's graph optimizer may still change rounding, so the
graph is checked against the eager call for each input shape and isn't used if they differ.

The first call in a process repeats upstream's eager call verbatim. cuDNN selects its convolution
algorithms in that call, so the selection happens exactly as it does upstream. The selection is
cached per process.
"""

from __future__ import annotations

import collections.abc
import contextlib
import functools
import gc
import operator
import os
import sys

FORMS = {"0": "off", "1": "graph_copy_free"}
GRAPH = "tf.function(jit_compile=False) from call 2; call 1 eager"
COMPARED = 256  # Compare graph and eager outputs until this many values have matched.
_STOCK_CALL = None  # Original SeqNN.__call__, used for calls with head_i.


@functools.lru_cache
def routed(detail: str) -> None:
    print(f"[borzoi-opt] ROUTED {detail}", file=sys.stderr, flush=True)


@functools.lru_cache
def lost(reason: str) -> None:
    print(f"\n[borzoi-opt] WARNING: a speedup is off: {reason}", file=sys.stderr, flush=True)


def step_aside(stamp: dict, route: str, levers: list, reason: str) -> dict:
    stamp["aside"] = {"levers": levers, "line": f"{route} — {', '.join(levers)}: {reason}"}
    routed(stamp["aside"]["line"])
    return stamp


def run_graph(function, x, no_rewrites: bool):
    """Call a traced function without TensorFlow's arithmetic rewrites, which change rounding."""
    from tensorflow.python.eager import context

    usual = context.context().function_call_options
    config = sys.modules["tensorflow"].compat.v1.ConfigProto.FromString(usual.config_proto_serialized)
    rewrites = config.graph_options.rewrite_options
    rewrites.arithmetic_optimization = rewrites.OFF
    rewrites.disable_meta_optimizer |= no_rewrites
    context.context().function_call_options = context.FunctionCallOptions(usual.executor_type, config)
    try:
        return function(x)
    finally:
        context.context().function_call_options = usual


def same_bits(a, b) -> bool:
    tf = sys.modules["tensorflow"]
    return a.shape == b.shape and bool(tf.reduce_all(tf.bitcast(a, tf.int16) == tf.bitcast(b, tf.int16)))


def held_by(layer) -> list:
    nodes = layer.inbound_nodes if "symbol" in vars(layer) else ()
    return [
        *vars(layer).values(),
        *(value for node in nodes for value in getattr(node, "_flat_arguments", ()) if callable(value)),
    ]


def code_of(attribute):
    kind = type(attribute)
    if kind in (property, classmethod, staticmethod):
        return attribute.fget if kind is property else attribute.__func__
    return attribute if callable(attribute) or not hasattr(kind, "__get__") else kind


def has_effects(node) -> bool:
    from . import pinned

    layers, training = [*node.layer._flatten_layers()], node.call_kwargs.get("training")
    names = str(
        [
            (module, getattr(part, "__name__", ""))
            for layer in layers
            for role in ("function", "activation")
            for part, module in pinned._modules(vars(layer).get(role))
        ]
    )
    return (
        any(word in names for word in ("random", "dropout", "truncated_normal"))
        or any(
            layer.activity_regularizer or type(layer).__name__.startswith(("AddLoss", "AddMetric", "Random"))
            for layer in layers
        )
        or "function" not in vars(node.layer)
        and ((training is not None and training is not False) or any(arg is True for arg in node.call_args))
    )


def watch(nodes):
    """Return a check for in-place changes that a traced graph would miss."""
    import numpy as np

    tf, is_array = (
        sys.modules["tensorflow"],
        lambda value: type(value).__module__.startswith(("numpy", "pandas")) and hasattr(type(value), "__array__"),
    )
    attributes = [
        value
        for node in nodes
        if not isinstance(node.layer, tf.keras.Model)
        for name, value in vars(node.layer).items()
        if name[0] != "_"
    ]
    attributes += [(value.args, value.keywords) for value in attributes if type(value) is functools.partial]
    held = [
        value
        for value in attributes + tf.nest.flatten([(node.call_args, node.call_kwargs) for node in nodes])
        if is_array(value) or isinstance(value, (collections.abc.MutableSequence, tuple, dict))
    ]

    def contents() -> list:
        try:
            values = tf.nest.flatten(held)
        except Exception as error:  # Treat unreadable values, like a closed .npz file, as changed.
            while isinstance(error, SystemError):  # Ctrl-C can arrive wrapped in these.
                error = error.__cause__
            if isinstance(error, KeyboardInterrupt):
                raise KeyboardInterrupt from None
            return [object()]
        return [
            (np.shape(value), np.asarray(value).dtype, np.asarray(value).tobytes())
            if is_array(value)
            else value
            if isinstance(value, (int, float, str))
            else id(value)
            for value in values
        ]

    first = contents()
    return lambda: contents() != first


class State:
    """Snapshot of settings, layers and functions that affect a call's result."""

    def __init__(self, tf, model, x):
        import numpy as np
        from tensorflow.python.eager import context

        Model, ReLU, backend = tf.keras.Model, tf.keras.layers.ReLU, tf.keras.backend
        self.unusual = (
            "the model is not a Keras model"
            if not isinstance(model, Model)
            else "the input holds something other than arrays"
            if not all(isinstance(a, np.ndarray) or tf.is_tensor(a) for a in tf.nest.flatten(x))
            else "tf.config.run_functions_eagerly is on"
            if tf.config.functions_run_eagerly()
            else "Keras is in training mode"
            if hasattr(backend, "learning_phase") and backend.learning_phase()
            else "TensorFlow op callbacks, such as those of tf.debugging, are enabled"
            if context.context().op_callbacks
            else ""
        )
        self.settings = (
            id(model),
            self.unusual,
            tf.config.experimental.tensor_float_32_execution_enabled(),
            tf.zeros(1).device,
        )
        self.objects, self.nodes, classes = [], [], {}
        self.changed, self.zeros = None, self.objects
        layers = () if self.unusual else [*model._flatten_layers()]
        for layer in layers:
            if isinstance(layer, Model):
                self.objects += layer, type(layer).__call__, type(layer).call, vars(layer).get("call")
                # Skip Keras 3 nodes, which have no `layer` attribute.
                self.nodes += [
                    node
                    for nodes in vars(layer).get("_nodes_by_depth", {}).values()
                    for node in nodes
                    if hasattr(node, "layer")
                ]
            else:
                self.objects += layer, *held_by(layer)
                classes.update(dict.fromkeys(type(layer).__mro__))
        called = [node.layer for node in self.nodes]
        self.objects += called + [
            value for held in self.objects if type(held) is functools.partial for value in held.keywords.values()
        ]
        self.objects += [
            wire for node in self.nodes for wire in (*node._flat_arguments, *node._keras_inputs_ids_and_indices)
        ]
        self.objects += [
            bool(vars(layer).get(name))
            for layer in layers
            if type(layer) is ReLU
            for name in ("threshold", "negative_slope")
        ]
        if not set(map(id, called)) <= set(map(id, layers)):
            self.unusual = "the model calls a layer that is not in its list of layers"
        modules = {
            c.__module__: sys.modules.get(c.__module__, c) for c in classes if c.__module__.startswith("baskerville.")
        }
        keras = (
            backend,
            sys.modules.get("keras.src.backend", backend),
            sys.modules.get("tf_keras.src.backend", backend),
            tf.compat.v2,
            tf.compat.v2.nn,
            tf.compat.v2.math,
            tf.compat.v1.nn,
        )
        for owner in tf, tf.nn, tf.math, *keras, *modules.values():
            self.objects += filter(callable, list(vars(owner).values()))
        self.objects += filter(
            callable, [code_of(attribute) for owner in classes for attribute in list(vars(owner).values())]
        )

    def __eq__(self, other):
        return (
            self.settings == other.settings
            and len(self.objects) == len(other.objects)
            and all(map(operator.is_, self.objects, other.objects))
        )

    def newly_trained(self) -> bool:
        """Return whether an all-zero weight matrix has become nonzero since the last call.

        Zero weights can hide differences between graph and eager outputs.
        """
        tf, before = sys.modules["tensorflow"], self.zeros
        self.zeros = [
            w
            for w in before
            if isinstance(w, tf.Variable)
            and w.dtype.is_floating
            and w.shape.rank in (2, 3)
            and not tf.reduce_any(w != 0)
        ]
        return len(self.zeros) < len(before)

    def why_eager(self) -> str:
        if self.unusual:
            return self.unusual
        from . import pinned

        return pinned.other_code(self.objects) or (
            "a layer is in training mode, draws random numbers or records a loss"
            if any(map(has_effects, self.nodes))
            else ""
        )


class ForwardCall:
    """Wrap `seqnn_model` to run its forward call as a traced graph after the first call.

    Follows `SeqNN.__call__` (baskerville seqnn.py:1046-1060).
    """

    def __init__(self, seqnn_model, stamp: dict):
        object.__setattr__(self, "_m", seqnn_model)
        object.__setattr__(self, "_stamp", stamp)
        # Later set to (State, traced function or None, values compared per input shape).
        object.__setattr__(self, "_graph", None)
        object.__setattr__(self, "_no_rewrites", False)

    def __call__(self, x, head_i=None, dtype="float32"):
        import numpy as np

        m = object.__getattribute__(self, "_m")
        st = object.__getattribute__(self, "_stamp")
        if head_i is not None:
            st["n_stock_calls"] += 1
            routed(
                "forward=original — graph_forward, copy_free_forward: calls with head_i use the original SeqNN.__call__"
            )
            call = _STOCK_CALL or type(m).__call__
            return call(m, x, head_i=head_i, dtype=dtype)
        model = m.ensemble if m.ensemble is not None else m.model  # As in seqnn.py:1049-1054 when head_i is None.
        preds = self._run(model, x).numpy()
        if preds.dtype != np.dtype(dtype):
            preds = preds.astype(dtype)
        else:
            st["n_copy_free"] += 1
        st["n_calls"] += 1
        return preds

    def _comparing(self) -> None:
        vars(self)["_comparisons"] = count = vars(self).get("_comparisons", 0) + 1
        if count == 6:
            print(
                "[borzoi-opt] NOTE: the optimized forward pass is rebuilt and checked for each new input "
                "shape and after each change to a layer. If that happens every few calls, the original code "
                "(mode off) may be faster.",
                file=sys.stderr,
                flush=True,
            )

    def _run(self, model, x):
        import numpy as np

        st, g, tf = self._stamp, self._graph, sys.modules.get("tensorflow")
        shape = tf and str(tf.nest.map_structure(lambda a: (type(a), np.shape(a), getattr(a, "dtype", None)), x))
        # Start the last call's graph first, so that the GPU works during the check below.
        last, preds = vars(self).pop("_last", None), None
        if last and last[0] is model and last[1] == shape:
            with contextlib.suppress(tf.errors.OpError, TypeError):
                preds = run_graph(last[2], x, self._no_rewrites)
        state, reason = tf and State(tf, model, x), ""
        if g is not None and g[0] == state:
            if g[1] is not None and g[0].changed():
                reason = "a list or array used by the model was modified in place, or can't be read"
            elif g[1] is not None:
                if g[0].newly_trained():
                    g[2].clear()
                if not g[2][shape]:
                    self._comparing()
                try:
                    if preds is None:
                        last = model, shape, g[1].get_concrete_function(x)
                        preds = run_graph(last[2], x, self._no_rewrites)
                    vars(self)["_last"] = last
                    st["n_graph_calls"] += 1
                    st["n_traces"] = int(g[1].experimental_get_tracing_count())
                    if g[2][shape] < COMPARED:
                        traced, preds = preds, model(x)
                        if not self._no_rewrites and not same_bits(traced, preds):
                            # Other graph rewrites can change rounding too, so retry with all disabled.
                            vars(self)["_no_rewrites"], traced = True, None
                            g[2].clear()
                            traced = run_graph(last[2], x, True)
                        g[2][shape] += preds.shape.num_elements()
                        if not same_bits(traced, preds):
                            self._drop_graph(
                                "the traced graph's result differs from the original for this model on this machine"
                            )
                    return preds
                except tf.errors.OpError as error:
                    # Fall back to eager execution, which also raises if the input or model is invalid.
                    traced = preds = None
                    # Keep the last line before the `[[...]]` node details that TensorFlow appends.
                    cause = error.message.split("[[")[0].strip().rpartition("\n")[2].strip()
                    reason = (
                        "not enough free GPU memory for the traced graph"
                        if isinstance(error, tf.errors.ResourceExhaustedError)
                        else f"the traced graph raised {type(error).__name__} ({cause})"
                    )
            del g, last, preds
            if reason:
                self._drop_graph(reason)
                gc.collect()  # Free the dropped graph's GPU memory before running eagerly.
        elif reason := state and state.why_eager():
            del state, preds  # Drop the state so it doesn't keep the layers' saved tensors alive.
            lost(reason)
            step_aside(st, "forward=eager", ["graph_forward"], reason)
        elif tf is None:
            st["graph"] = "eager (tensorflow not loaded in this process)"
        else:
            del preds
            preds = model(x)  # Run the first call eagerly so cuDNN picks convolution algorithms as upstream does.
            st["n_eager_calls"] += 1
            state.changed, st["graph"] = watch(state.nodes), GRAPH
            object.__setattr__(self, "_graph", (state, tf.function(model, jit_compile=False), collections.Counter()))
            return preds
        preds = model(x)
        st["n_eager_calls"] += 1
        return preds

    def _drop_graph(self, reason: str) -> None:
        print(
            f"\n[borzoi-opt] WARNING: the model now runs at the original's speed: {reason}", file=sys.stderr, flush=True
        )
        vars(self).pop("_last", None)
        object.__setattr__(self, "_graph", (self._graph[0], None, None))
        step_aside(self._stamp, "forward=eager", ["graph_forward"], reason)

    def __reduce__(self):
        if "_kit_forward" not in vars(self._m):  # The script holds this wrapper in place of its model.
            raise TypeError("cannot pickle a model with a traced graph")
        # A traced graph can't be copied or pickled, so such a model gets a new wrapper at its first call.
        return type(None), ()

    def __deepcopy__(self, memo):
        return None

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_m"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_m"), name, value)


def new_stamp(wrapped: str) -> dict:
    return {
        "kit_fwd": FORMS["1"],
        "enabled": True,
        "env": "KIT_FWD",
        "form": "the first call runs eagerly, and later calls run as a tf.function graph without XLA",
        "graph": "armed" if "tensorflow" in sys.modules else "eager (tensorflow not loaded in this process)",
        "wrapped": wrapped,
        "n_calls": 0,
        "n_eager_calls": 0,
        "n_graph_calls": 0,
        "n_traces": 0,
        "n_copy_free": 0,
        "n_stock_calls": 0,
    }


def _edited(call, stamp: dict) -> bool:
    from . import pinned

    if not pinned.has_source(call):
        stamp["enabled"] = False
        lost("SeqNN.__call__ has been edited")
        step_aside(
            stamp,
            "forward=original",
            ["graph_forward", "copy_free_forward"],
            "SeqNN.__call__ differs from the pinned version",
        )
    return not stamp["enabled"]


def install_class(SeqNN) -> dict:
    """Patch SeqNN.__call__ to use ForwardCall on all instances and return a status dict."""
    global _STOCK_CALL
    if getattr(SeqNN, "_kit_forward_stamp", None) is not None:
        return SeqNN._kit_forward_stamp
    stamp = new_stamp("SeqNN.__call__ (every instance)")
    if _edited(SeqNN.__call__, stamp):
        return stamp
    _STOCK_CALL = SeqNN.__call__

    def __call__(self, x, head_i=None, dtype="float32"):
        fc = self.__dict__.get("_kit_forward")
        if fc is None or fc._m is not self:  # Shallow copies share the original's wrapper, so make a new one.
            fc = ForwardCall(self, stamp)
            self.__dict__["_kit_forward"] = fc
        return fc(x, head_i=head_i, dtype=dtype)

    __call__.__doc__ = _STOCK_CALL.__doc__
    SeqNN.__call__ = __call__
    SeqNN._kit_forward_stamp = stamp
    return stamp


def install(seqnn_model):
    """Return the model, wrapped if KIT_FWD=1, and a status dict."""
    v = os.environ.get("KIT_FWD", "0")  # Keep KIT_FWD a string literal, since borzoi_opt.kit scans this file for it.
    if v not in FORMS:
        raise ValueError(f"KIT_FWD={v!r} is not valid. Choose from {sorted(FORMS)}")
    if v == "0":
        return seqnn_model, {"kit_fwd": "off", "enabled": False, "env": "KIT_FWD"}
    stamp = new_stamp("ensemble" if seqnn_model.ensemble is not None else "model")
    if callable(seqnn_model) and _edited(_STOCK_CALL or type(seqnn_model).__call__, stamp):
        return seqnn_model, stamp
    return ForwardCall(seqnn_model, stamp), stamp
