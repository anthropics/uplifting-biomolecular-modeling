# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Build a Keras model from a file's standard layers and weights, without running any code stored in it."""

import json

from . import model_shape

LAYERS = (
    "Activation Add AveragePooling1D BatchNormalization Concatenate Conv1D Cropping1D Dense Dropout Flatten "
    "GlobalAveragePooling1D GlobalMaxPooling1D InputLayer LayerNormalization MaxPooling1D SpatialDropout1D"
).split()
ACTIVATIONS = "elu gelu linear relu selu sigmoid softplus swish tanh".split()


def _plain(model, stock_lambda=None):
    layers = []
    for layer in model["layers"]:
        kind, config, calls = layer["class_name"], layer["config"], layer["inbound_nodes"]
        if kind in ("Functional", "Model"):
            kind, config = "Functional", _plain(config)
        elif kind == "Lambda" and config == stock_lambda:
            kind, config = "LogSumExp", {"name": str(config["name"]), "dtype": str(config["dtype"])}
        else:
            # Drop the settings that only training needs, and accept only plain values.
            config = {k: v for k, v in config.items() if not k.endswith(("initializer", "regularizer", "constraint"))}
            settings = json.dumps(list(config.values()))
            if kind not in LAYERS or config.get("activation", "linear") not in ACTIVATIONS or "{" in settings:
                raise ValueError(f"the layer {layer['name']} is not one that the kit can rebuild")
        if "{" in json.dumps(calls).replace("{}", ""):
            raise ValueError(f"the layer {layer['name']} is called with extra arguments")
        layers.append(dict(class_name=kind, name=layer["name"], config=config, inbound_nodes=calls))
    rest = {key: model[key] for key in ("name", "input_layers", "output_layers")}
    if "{" in json.dumps([*rest.values(), *(layer["name"] for layer in layers)]):
        raise ValueError("its names, inputs or outputs are not plain values")
    return dict(rest, layers=layers)


def read_config(path):
    """Return the model's Keras config. Raise ValueError if it has a layer or setting that isn't known to be safe."""
    model = model_shape._model(path)
    lambdas = model_shape._by_class(model["layers"]).get("Lambda")
    return _plain(model, lambdas[0] if lambdas and model_shape.has_stock_lambda(path) else None)


def build(config, path):
    """Return the model for a config from read_config(), with the file's weights."""
    import tensorflow as tf

    class LogSumExp(tf.keras.layers.Layer):
        def call(self, x):
            return tf.math.reduce_logsumexp(x, axis=-1, keepdims=True)

    model = tf.keras.Model.from_config(config, {"LogSumExp": LogSumExp})
    bases = model.input_shape[1]
    shapes = [output.shape.as_list() for output in model(tf.keras.Input((bases, 4), batch_size=3))]
    length = shapes[0][-1]
    if shapes != [[3, length], [3, 1]] or length % 2 or length > bases:
        raise ValueError("its outputs are not a profile of even length and a count for each region")
    model.load_weights(path)
    return model
