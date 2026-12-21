# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Validate a ChromBPNet -cm Keras model without TensorFlow.

The kernels read only the weights and assume ChromBPNet's default architecture.
"""

import base64
import io
import json
import re

import h5py


def _model(path):
    with h5py.File(path, "r") as f:
        return json.loads(f.attrs["model_config"])["config"]


def _layers(path):
    return _model(path)["layers"]


def input_length(path):
    return _layers(path)[0]["config"]["batch_input_shape"][1]


def profile_lengths(path):
    """Return the predicted profile length of the model, or of each of its sub-models."""
    layers = _layers(path)
    input_length, lengths = layers[0]["config"]["batch_input_shape"][1], []
    for sub_model in [{"config": {"layers": layers}}, *layers]:
        configs = [layer["config"] for layer in sub_model["config"].get("layers", [])]
        crops = [c["cropping"] for c in configs if "cropping" in c]
        if crops:
            lost = sum((c["kernel_size"][0] - 1) * c["dilation_rate"][0] for c in configs if "kernel_size" in c)
            lengths.append(input_length - lost - sum(crops[-1]))
    return lengths


def _by_class(layers):
    found = {}
    for layer in layers:
        if "Dropout" not in layer["class_name"]:
            found.setdefault("Model" if "layers" in layer["config"] else layer["class_name"], []).append(
                layer["config"]
            )
    return found


def _stock_sub_model(depth):
    def conv(taps, dilation=1, activation="relu", **more):
        return dict(
            kernel_size=[taps],
            dilation_rate=[dilation],
            activation=activation,
            padding="valid",
            strides=[1],
            groups=1,
            **more,
        )

    first, last = conv(21), conv(75, 1, "linear", filters=1)
    return dict(
        InputLayer=[{}],
        Conv1D=[first, *(conv(3, 2**i) for i in range(1, depth + 1)), last],
        Cropping1D=[{}] * (depth + 1),
        Add=[{}] * depth,
        Flatten=[{}],
        GlobalAveragePooling1D=[{}],
        Dense=[dict(activation="linear")],
    )


def _saved_code(layer):
    """Return a Lambda layer's stored bytecode, or b"" if it is missing or malformed.

    Never execute it.
    """
    try:
        return base64.b64decode(layer["function"][0])
    except (LookupError, TypeError, ValueError):
        return b""


def _resembles_logsumexp(code):
    """Return whether stored bytecode names logsumexp and does no arithmetic of its own."""
    header = re.match(rb"(?:.{21}|.{25})[s\xf3](.{4})", code, re.S)
    opcodes = code[header.end() :][: int.from_bytes(header[1], "little") : 2] if header else b""
    arithmetic = {11, 19, 20, 23, 24, 27, 122}  # Negation, **, *, +, - and / up to Python 3.12.
    return b"logsumexp" in code and arithmetic.isdisjoint(opcodes)


def has_stock_lambda(path):
    """Return whether the Lambda layer matches upstream's logsumexp as compiled by this Python."""
    code = compile("lambda x: tf.math.reduce_logsumexp(x, axis=-1, keepdims=True)", "", "eval").co_consts[0].co_code
    # Wildcards cover the version-dependent marshal header and some type bytes.
    form = rb".{22}(.{4})?%b.\x04N.\xff{4}T.\x02.\x04axis.\x08keepdims.\x03.\x02tf.\x04math.\x10reduce_logsumexp"
    return bool(
        re.match(
            form % re.escape(len(code).to_bytes(4, "little") + code),
            _saved_code(_by_class(_layers(path))["Lambda"][0]),
            re.S,
        )
    )


def _differences(layers, expected):
    for kind in {**layers, **expected}:
        found, wanted = layers.get(kind, []), expected.get(kind, [])
        if len(found) != len(wanted):
            yield f"the number of {kind} layers is {len(found)}, not {len(wanted)}"
        for layer, settings in zip(found, wanted):
            layer = {"activation": "linear", **layer}  # Keras treats a missing activation as linear.
            yield from (
                f"the layer {layer['name']} has {key} {layer[key]}, not {value}"
                for key, value in settings.items()
                if layer.get(key, value) != value
            )
            channels_first = kind != "Flatten" and layer.get("data_format") == "channels_first"
            if channels_first or layer.get("axis", -1) not in (-1, 1):
                yield f"the layer {layer['name']} works along another axis"
            if kind == "Cropping1D" and len(set(layer["cropping"])) > 1:
                yield f"the layer {layer['name']} has the uneven cropping {layer['cropping']}"


def _stock_connections(names):
    if "Model" in names:
        (a, b), (start,), (logits,), (both,), (counts,) = (
            names[kind] for kind in ("Model", "InputLayer", "Add", "Concatenate", "Lambda")
        )
        inputs = {
            a: [(start, 0)],
            b: [(start, 0)],
            logits: [(a, 0), (b, 0)],
            both: [(a, 1), (b, 1)],
            counts: [(both, 0)],
        }
        return inputs, [(logits, 0), (counts, 0)]
    (x, *body, last), crops = names["Conv1D"], names["Cropping1D"]
    (logits,), (pooled,), (counts,) = (names[kind] for kind in ("Flatten", "GlobalAveragePooling1D", "Dense"))
    inputs = {x: names["InputLayer"]}
    for conv, crop, add in zip(body, crops, names.get("Add", [])):
        inputs.update({conv: [x], crop: [x], add: [conv, crop]})
        x = add
    inputs.update({last: [x], crops[-1]: [last], logits: [crops[-1]], pooled: [x], counts: [pooled]})
    return {name: [(source, 0) for source in sources] for name, sources in inputs.items()}, [(logits, 0), (counts, 0)]


def _other_connections(model):
    """Yield ways a model's connections differ from upstream's.

    Call only after the layer classes and counts match upstream's.
    """

    def source(layer, call, output, *_):
        before = calls[layer][call][0] if layer in dropouts else None
        return (
            source(*before)
            if before and not any(options.get("training") for options in before[3:])
            else (layer, output)
        )

    names, calls = {}, {}
    for layer in model["layers"]:
        calls[layer.get("name")] = [
            list(call.values()) if isinstance(call, dict) else call for call in layer.get("inbound_nodes", [])
        ]
        names.setdefault("Model" if "layers" in layer["config"] else layer["class_name"], []).append(layer.get("name"))
    dropouts = {name for kind in names if "Dropout" in kind for name in names[kind]}
    inputs, outputs = _stock_connections(names)
    for name in inputs:
        if sorted(source(*entry) for call in calls[name] for entry in call) != sorted(inputs[name]):
            yield f"the layer {name} has unexpected inputs"
    if [source(*entry) for entry in model["output_layers"]] != outputs:
        yield f"the outputs of {model['name']} are not the profile and then the counts"
    for layer in model["layers"]:
        if any("Dropout" in inner["class_name"] for inner in layer["config"].get("layers", [])) and any(
            options.get("training") for call in calls[layer["name"]] for entry in call for options in entry[3:]
        ):
            yield f"{layer['name']} is called with training=True, which turns its Dropout on"


def _arrays(f, model):
    net = _by_class(model["layers"])
    layers, filters = net["Conv1D"] + net["Dense"], net["Conv1D"][0]["filters"]
    channels = {
        "1st_conv": (4, filters),
        **{f"{i}conv": (filters, filters) for i in range(1, len(layers) - 2)},
        "prof_out_precrop": (filters, 1),
        "logcount_predictions": (filters, 1),
    }
    shapes = {}
    # Keras loads weights in this order, not by name.
    for layer, name in sorted(zip(layers, channels), key=lambda pair: not pair[0].get("trainable", True)):
        taps = [] if layer is layers[-1] else [layer["kernel_size"][0]]
        for kind, shape in ("kernel", (*taps, *channels[name])), ("bias", channels[name][1:]):
            shapes[f"model_weights/wo_bias_bpnet_{name}/wo_bias_bpnet_{name}/{kind}:0"] = shape
    own = f["model_weights"][model["name"]]
    arrays = [own[name] for name in own.attrs["weight_names"]]
    return dict(zip(shapes, arrays)) if [array.shape for array in arrays] == list(shapes.values()) else None


def parts(path):
    """Return the weights of the two sub-models as in-memory HDF5 files.

    Call only after `refusal()` returns None for the model.
    """
    files = io.BytesIO(), io.BytesIO()
    for file, model in zip(files, _by_class(_layers(path))["Model"]):
        with h5py.File(path, "r") as whole, h5py.File(file, "w") as part:
            for name, array in _arrays(whole, model).items():
                part[name] = array[()].astype("float32", copy=False)
    return files


def is_float32(path):
    return not re.search('float(16|64)"|"dtype": "(half|double)"', json.dumps(_model(path)))


def inexact(path, machine, batch):
    """Yield reasons why `exact` output may differ from upstream's."""
    if not (machine["tensorflow"] or "").startswith("2.8."):
        yield "this version of TensorFlow"
    if machine["compute_cap"] == "8.9" and batch != 64:
        yield "a batch size other than 64 on this GPU"
    if any(
        _by_class(net["layers"])["Conv1D"][0]["filters"] not in (128, 512) for net in _by_class(_layers(path))["Model"]
    ):
        yield "a number of filters other than 128 or 512"
    if not is_float32(path):
        yield "a model whose layers are not all float32"


def refusal(path, compute_cap, batch):
    """Return why the kernels cannot run the -cm model, or None."""
    top = _by_class(_layers(path))
    if "Model" not in top:
        return "the -cm model does not contain a bias model. If you trust the file, pass it as -cmb"
    nets = [_by_class(net["layers"]) for net in top.get("Model", [])]
    differences = list(
        _differences(top, dict(InputLayer=[{}], Model=[{}] * 2, Add=[{}], Concatenate=[{}], Lambda=[{}]))
    )
    for net in nets:
        differences += _differences(net, _stock_sub_model(len(net.get("Conv1D", [])[2:])))
    differences = differences or [said for model in (_model(path), *top["Model"]) for said in _other_connections(model)]
    if differences:
        return f"only ChromBPNet's default architecture is supported, and in the -cm model {differences[0]}"
    if not _resembles_logsumexp(_saved_code(top["Lambda"][0])):
        return "the code in the -cm model's Lambda layer is not recognized"
    for net, length in zip(nets, profile_lengths(path)):
        filters, depth = net["Conv1D"][0]["filters"], len(net["Conv1D"]) - 2
        if length != 1000:
            return f"the -cm model predicts {length} bases per region, and only 1000 is supported"
        if (
            input_length(path) - sum((conv["kernel_size"][0] - 1) * conv["dilation_rate"][0] for conv in net["Conv1D"])
            < 1000
        ):
            return "the -cm model's input is too short for its convolutions"
        # Filter counts other than 128 or 512 need compute capability 8.9. Kernels use int32 indices.
        fits = filters % 128 in (0, 1, 2, 4, 8, 16, 32, 64) and min(batch, 1024) * filters * input_length(path) < 2**31
        if not (filters in (128, 512) or (compute_cap == "8.9" and fits)) or depth > 8:
            return (
                f"a component of the -cm model has {filters} filters and {depth} dilated layers, "
                "which the Triton kernels can't run here. They do support 128 or 512 filters with up to 8 layers"
            )
    with h5py.File(path, "r") as f:
        if not all(_arrays(f, model) for model in top["Model"]):
            return "the -cm model's weights do not have the shapes of ChromBPNet's default architecture"
    return None
