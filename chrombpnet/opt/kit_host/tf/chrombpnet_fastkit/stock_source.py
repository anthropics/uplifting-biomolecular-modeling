# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Detect edits to upstream ChromBPNet source."""

import ast
import hashlib
import importlib.util
import re

# Replaced upstream functions, with SHA-256 prefixes of their comment-stripped source in chrombpnet 1.0.1.
REPLACED = [
    ("evaluation.make_bigwigs.predict_to_bigwig", dict(main="b9bd79dc", softmax="1b92e518")),
    (
        "evaluation.make_bigwigs.bigwig_helper",
        dict(read_chrom_sizes="b42b54d5", get_seq="7ae28e3f", get_regions="937e5a22", write_bigwig="291e3ab2"),
    ),
    ("training.utils.one_hot", dict(dna_to_one_hot="b947eb4a")),
]
REPLACED_WITH_BW = REPLACED + [
    (
        "evaluation.make_bigwigs.predict_to_bigwig",
        dict(compare_with_observed="b6ff0b5b", write_predictions_h5py="d17081cb"),
    ),
    ("training.utils.data_utils", dict(get_cts="d161aa15")),
    ("training.metrics", dict(profile_metrics="bc908afa")),
    ("training.utils.metrics_utils", dict(get_min_max_normalized_value="03d24c36", jsd_min_max_bounds="ae8406e6")),
]
LOADER = ("evaluation.make_bigwigs.predict_to_bigwig", dict(load_model_wrapper="b53347be"))
OUTSIDE = {
    "evaluation.make_bigwigs.predict_to_bigwig": "b837e25c",
    "evaluation.make_bigwigs.bigwig_helper": "4846c1d2",
    "training.utils.one_hot": "917537cb",
    "training.utils.data_utils": "2e5919c9",
    "training.metrics": "9bdc1294",
    "training.utils.metrics_utils": "36093a42",
}
# Upstream's command line, which the kit bypasses.
COMMAND = {"chrombpnet.CHROMBPNET": "db06f619", "chrombpnet.parsers": "0e287d9d"}
# SHA-256 prefixes of _definitions() for each group of functions above, by its first.
DEFINITIONS = {
    "main": "4a67aa31",
    "read_chrom_sizes": "6cedbe5b",
    "dna_to_one_hot": "929243d9",
    "compare_with_observed": "04d51a1c",
    "get_cts": "dfe85d30",
    "profile_metrics": "4f3e1e53",
    "get_min_max_normalized_value": "406a8933",
    "load_model_wrapper": "d96cc364",
}


def _source(module):
    try:
        with open(importlib.util.find_spec(module).origin, "rb") as f:
            return f.read()
    except (AttributeError, ImportError, OSError, TypeError, ValueError):
        return b""


def _text(source, function):
    found = re.findall(rb"^def %b\(.*?(?=^\S|\Z)" % function.encode(), re.sub(rb"#.*", b"", source), re.M | re.S)
    return re.sub(rb"\s*\n", b"\n", b"".join(found)).strip()


def _definitions(source, functions):
    """Return the top-level code that defines `functions` or a global name that they use."""
    text = importlib.util.decode_source(source)
    lines, body = re.sub("#.*", "", text).split("\n"), ast.parse(text).body
    used, words = {"*", *functions}, []
    for node in body:
        if getattr(node, "name", None) in functions:
            own = {inner.arg for inner in node.args.args} | _assigned(node)
            used |= {inner.id for inner in ast.walk(node) if isinstance(inner, ast.Name)} - own
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if node.name in used:
                words.append(node.name + "@" * len(node.decorator_list))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [name for name in node.names if (name.asname or name.name).split(".")[0] in used]
            words += [f"{getattr(node, 'module', '')}:{name.name}:{name.asname}" for name in names]
        elif _assigned(node) & used:
            words.append("".join("".join(lines[node.lineno - 1 : node.end_lineno]).split()))
    return " ".join(sorted(set(words))).encode()


def _assigned(node):
    return {inner.id for inner in ast.walk(node) if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store)}


def edited_outside_functions():
    for module, digest in COMMAND.items():
        if (source := _source(module)) and not hashlib.sha256(source).hexdigest().startswith(digest):
            return module
    for module, digest in OUTSIDE.items():
        source = _source("chrombpnet." + module)
        words = re.sub(rb"(?ms)^def .*?(?=^\S|\Z)", b"", re.sub(rb"#.*", b"", source)).split()
        if source and not hashlib.sha256(b" ".join(words)).hexdigest().startswith(digest):
            return "chrombpnet." + module
    return None


def edited_function(with_bw, own_kernels=False):
    for module, digests in (REPLACED_WITH_BW if with_bw else REPLACED) + ([LOADER] if own_kernels else []):
        source = _source("chrombpnet." + module)
        for function, digest in digests.items():
            if source and not hashlib.sha256(_text(source, function)).hexdigest().startswith(digest):
                return f"chrombpnet.{module}.{function}"
        digest = DEFINITIONS[next(iter(digests))]
        if source and not hashlib.sha256(_definitions(source, digests)).hexdigest().startswith(digest):
            return "chrombpnet." + module
    return None
