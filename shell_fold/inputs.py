# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Check input that would otherwise be silently ignored or misread."""

import gzip
import itertools
import json
import math
import re

from . import groups, notes


def need(condition, message):
    if not condition:
        raise ValueError(message)


def ignore(given, key, why):
    del given[key]
    notes.say(f"Ignoring {key!r} because {why}.")


def numbers(*values):
    return all(type(value) in (int, float) and math.isfinite(value) for value in values)


def distinct(pairs):
    for (a, _), (b, _) in itertools.combinations(pairs, 2):
        if a == b:
            notes.say(f"The key {a!r} is given twice, and only its last value is used.")
    return dict(pairs)


def keys(name, given, needed, optional=()):
    need(isinstance(given, dict) and set(needed) <= set(given), f"{name} needs these keys: {', '.join(needed)}")
    for key in sorted(set(given) - {*needed, *optional}):
        why = f"{name} accepts only these keys: {', '.join([*needed, *optional])}"
        setting = key.lower() in ("hand", "helix", "lattice", "twist", "rise")
        need(not setting and (given[key] != "dextro" or "hand" in given), f"cannot use {key!r} because {why}")
        ignore(given, key, why)


def read(text):
    """Parse target JSON, merging proteins with identical sequences.

    Raises ValueError if the target is invalid.
    """
    keys(
        "the target",
        target := json.loads(text, object_pairs_hook=distinct),
        ["entities"],
        ["group", "hand", "helix", "lattice"],
    )
    need(isinstance(entities := target["entities"], list) and entities, "entities must be a list of proteins")
    for k, e in enumerate(entities, 1):
        keys(f"protein {k}", e, ["sequence", "msa"], ["copies"])
        need(("copies" in e) == ("group" in target), "set both 'group' and each protein's 'copies', or neither")
        need(
            numbers(copies := e.get("copies", 1)) and copies == int(copies) >= 1,
            "copies must be an integer of 1 or more",
        )
        if "copies" in e:
            e["copies"] = int(copies)
    need(
        re.fullmatch("[TOIH]|[CD]0*[1-9][0-9]*", group := str(target.get("group", "I"))),
        "group must be T (tetrahedral), O (octahedral), I (icosahedral), H (helical), C<n> or D<n>",
    )
    need(not re.fullmatch("C0*1", group), "group C1 (no symmetry) is not supported")
    need(target.get("hand", "laevo") in ("laevo", "dextro"), "hand must be laevo or dextro")
    if "helix" in target:
        keys("helix", target["helix"], names := ["twist", "rise", "order", "dyad"])
        twist, rise, order, dyad = map(target["helix"].get, names)
        sound = numbers(twist, rise, order) and rise != 0 and order == int(order) > 0 and isinstance(dyad, bool)
        need(
            sound,
            "in helix, twist must be a number, rise a number other than 0, order an integer of 1 or "
            "more, and dyad true or false",
        )
        need(target.setdefault("group", "H") == "H", "helix requires group H")
        entities = [{"copies": 1} | e for e in entities]
    elif group == "H":
        notes.say(
            "The helix's twist and rise will be guessed, and may be wrong even if the score is high. Set 'helix' if "
            "you know them."
        )

    proteins = {}
    for k, e in enumerate(entities, 1):
        if (first := proteins.setdefault(e["sequence"], e)) is not e:
            notes.say(
                f"Protein {k} has the same sequence as an earlier one, so they were merged. The first alignment is "
                "used, any copies are summed, and later proteins are renumbered."
            )
            if "copies" in e:
                first["copies"] += e["copies"]
    if any(
        a.startswith(b[at : at + len(a)])
        for a, b in itertools.permutations(proteins, 2)
        for at in range(len(b) - len(a) // 2)
    ):
        notes.say(
            "Two sequences largely overlap but are treated as different proteins. If they occupy equivalent "
            "positions in the assembly, list only one."
        )
    if (times := target.get("group", "H") != "H" and len(groups.rotations(target["group"]))) and all(
        e["copies"] % times == 0 for e in proteins.values()
    ):
        notes.say(
            f"'copies' counts chains per asymmetric unit, and this group has {times} units. If you gave totals for "
            f"the whole assembly, divide them by {times}."
        )
    return target | {"entities": list(proteins.values())}


def alignment(path):
    """Return A3M text with duplicate sequences removed."""
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8-sig", errors="replace") as f:
        text = re.sub("(?m)^[ \t\ufeff]+", "", f.read())  # Joined files can each have a byte-order mark.
    (start, *records), rows = re.split("(?m)^(?=>)", text.strip("\0\n")), {}
    for record in records:
        rows.setdefault("".join(record.partition("\n")[2].split()), record)
    return start + "".join(rows.values())


def unmet(target, search):
    """Report requested options that the search did not apply."""
    if "hand" in target and not getattr(search, "handed", groups.handed(search.unit.T)):
        notes.say("'hand' has no effect here. It applies only to chiral icosahedral lattices, such as T = 7 or 13.")
    elif "hand" in target and getattr(search, "fixed_hand", False):
        notes.say("The result takes its handedness from the template, which may not match 'hand'.")
    if search.compact and not search.unit.T:
        notes.say("--compact has no effect here. It applies only to icosahedral lattices with T = 3 or more.")
    elif search.compact and hasattr(search, "library"):
        notes.say("--compact has no effect when a template is used. To apply it, run again without --library.")
    elif search.compact and not search.narrower:
        notes.say(
            "--compact found no good lattice that was much more compact, and kept the best one without expanding it. "
            "It may still be the mature form, so check its size."
        )
