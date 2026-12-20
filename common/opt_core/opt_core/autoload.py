"""Import hook that enables a kit when one of its trigger modules is first imported.

Call `install(spec)` from the kit's `_autoload.py`, which a .pth file runs at interpreter startup.
"""

import os
import sys

ON_UNKNOWN = ("refuse_at_trigger", "exit_now", "exit", "note")


class AutoloadSpec:
    __slots__ = (
        "env", "package", "tag", "triggers", "modes", "variant_env", "variants", "accept", "exit_not_active",
        "on_unknown", "line_of", "fold_mode", "pre_body",
    )

    def __init__(
        self,
        env,
        package,
        tag,
        triggers,
        modes,
        variant_env=None,
        accept=None,
        exit_not_active=3,
        *,
        variants=None,
        on_unknown="refuse_at_trigger",
        line_of=None,
        fold_mode=True,
        pre_body=None,
    ):
        if not env or not package or not tag:
            raise ValueError("AutoloadSpec needs env, package and tag")
        if not triggers:
            raise ValueError("AutoloadSpec needs at least one trigger module")
        if "off" not in modes:
            raise ValueError("AutoloadSpec.modes must contain 'off'")
        if on_unknown not in ON_UNKNOWN:
            raise ValueError(f"AutoloadSpec.on_unknown must be one of {ON_UNKNOWN}, not {on_unknown!r}")
        if variants is not None and not variant_env:
            raise ValueError("AutoloadSpec.variants needs variant_env")
        self.env = env
        self.package = package
        self.tag = tag
        self.triggers = tuple(triggers)
        self.modes = tuple(modes)
        self.variant_env = variant_env
        self.variants = None if variants is None else tuple(variants)
        self.accept = accept
        self.exit_not_active = int(exit_not_active)
        self.on_unknown = on_unknown
        self.line_of = line_of
        self.fold_mode = bool(fold_mode)
        if pre_body is not None and not callable(pre_body):
            raise ValueError("AutoloadSpec.pre_body must be callable: (trigger_fullname, selection) -> None")
        self.pre_body = pre_body

    def unknown_line(self, what, value):
        if self.line_of is not None:
            return self.line_of(what, value)
        if what == "mode":
            return not_active_line(self, f"unknown {self.env}={value!r} (expected {'|'.join(self.modes)})")
        return not_active_line(self, f"unknown {self.variant_env}={value!r} (expected {'|'.join(self.variants or ())})")


class _Loader:
    """Loader wrapper that runs the finder's hooks before and after a module executes.

    Wrap rather than patch in place, since a loader such as zipimporter is shared across modules.
    """

    def __init__(self, loader, finder):
        self._loader = loader
        self._finder = finder

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def create_module(self, spec):
        create = getattr(self._loader, "create_module", None)
        return create(spec) if create is not None else None

    def exec_module(self, module):
        name = module.__name__
        self._finder._before_body(name)
        self._loader.exec_module(module)
        self._finder._fire(name)
        for other in [f for f in list(sys.meta_path) if isinstance(f, AttrPatch) and f is not self._finder]:
            if other.state == "armed" and other.target == name:
                other._fire(name)


def _real_spec(hook, fullname, path, target):
    """Find the module spec using `sys.meta_path`, skipping `Finder` and `AttrPatch` instances."""
    for finder in sys.meta_path:
        if finder is hook or isinstance(finder, (Finder, AttrPatch)):
            continue
        try:
            spec = finder.find_spec(fullname, path, target)
        except Exception:  # noqa: BLE001
            spec = None
        if spec is not None:
            return spec if spec.loader is not None else None
    return None


class Finder:
    """Meta-path finder that activates a kit once, at a trigger's import."""

    def __init__(self, spec, selection, refuse=None):
        self.spec = spec
        self.selection = selection
        self.refuse = refuse
        self.armed = True
        self.fired = None
        self.pre_fired = None

    @property
    def mode(self):
        return self.selection["mode"]

    def find_spec(self, fullname, path=None, target=None):
        if not self.armed or fullname not in self.spec.triggers:
            return None
        spec = _real_spec(self, fullname, path, target)
        if spec is None:
            return None
        if self.spec.accept is not None and not self.spec.accept(fullname, spec):
            return None
        # Activate in the loader, not here, since `find_spec` can run without an import.
        spec.loader = _Loader(spec.loader, self)
        return spec

    def remove(self):
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass

    def _before_body(self, trigger):
        if (
            self.spec.pre_body is None
            or self.refuse is not None
            or not self.armed
            or self.fired is not None
            or self.pre_fired is not None
        ):
            return
        self.pre_fired = trigger
        try:
            self.spec.pre_body(trigger, self.selection)
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(not_active_line(self.spec, f"pre-body hook failed before {trigger}: {e!r}") + "\n")
            sys.stderr.flush()
            sys.exit(self.spec.exit_not_active)

    def _fire(self, trigger):
        if self.fired is not None or not self.armed:
            return
        self.armed = False
        self.fired = trigger
        self.remove()
        if self.refuse is not None:
            sys.stderr.write(self.refuse + "\n")
            sys.stderr.flush()
            sys.exit(self.spec.exit_not_active)
        import importlib

        try:
            pkg = importlib.import_module(self.spec.package)
        except Exception as e:  # noqa: BLE001
            self._refuse_naming(
                f"failed to import {self.spec.package} after importing {trigger}: {type(e).__name__}: {e}"
            )
        args = [self.selection["mode"]]
        if self.spec.variant_env:
            args.append(self.selection["variant"])
        refused = getattr(pkg, "ActivationError", None)
        try:
            pkg.enable(*args, strict=True, trigger=trigger)
        except Exception as e:                         # noqa: BLE001
            if refused is not None and isinstance(e, refused):
                sys.exit(self.spec.exit_not_active)
            if getattr(e, "cannot_run", False):
                self._refuse_naming(
                    f"mode {self.selection['mode']} cannot run on this machine (at import of "
                    f"{trigger}): {type(e).__name__}: {e}"
                )
            self._refuse_naming(f"enable() raised an exception at import of {trigger}: {type(e).__name__}: {e}")

    def _refuse_naming(self, reason):
        sys.stderr.write(not_active_line(self.spec, reason) + "\n")
        sys.stderr.flush()
        sys.exit(self.spec.exit_not_active)


class PatchError(RuntimeError):
    """Raised when the attribute to patch is missing or the wrapper factory fails."""


_PATCHES = {}  # Maps (target_module, attr) to its AttrPatch.


class AttrPatch:
    """Replace one upstream attribute with `make_wrapper(original)`, now or at the module's import."""

    def __init__(self, target, attr, make_wrapper, *, tag, name=None, exit_not_active=3, optional=False):
        self.target, self.attr, self.make_wrapper = target, attr, make_wrapper
        self.tag, self.name, self.exit_not_active, self.optional = tag, name or attr, exit_not_active, optional
        self.state = "armed"
        self.error = None
        self.original = None
        self.wrapper = None
        self._hooked = False

    def find_spec(self, fullname, path=None, target=None):
        if self.state != "armed" or fullname != self.target:
            return None
        spec = _real_spec(self, fullname, path, target)
        if spec is None:
            return None
        spec.loader = _Loader(spec.loader, self)
        return spec

    def _before_body(self, name):
        return None

    def _fire(self, name):
        self._unhook()
        if self.state != "armed":
            return
        try:
            self._apply(sys.modules[name])
        except PatchError as e:
            sys.stderr.write(str(e) + "\n")
            sys.stderr.flush()
            sys.exit(self.exit_not_active)

    def _unhook(self):
        if self._hooked:
            try:
                sys.meta_path.remove(self)
            except ValueError:
                pass
            self._hooked = False

    def _resolve(self, module):
        owner, obj = None, module
        for part in self.attr.split("."):
            owner = obj
            obj = getattr(obj, part, _MISSING)
            if obj is _MISSING:
                raise PatchError(
                    f"[{self.tag}] NOT ACTIVE: {self.name} requires {self.target}.{self.attr}, which was not found"
                )
        return owner, self.attr.split(".")[-1], obj

    def _apply(self, module):
        try:
            owner, leaf, current = self._resolve(module)
        except PatchError:
            if not self.optional:
                raise
            self.state = "disarmed"
            print(
                f"[{self.tag}] WARNING: {self.target}.{self.attr} was not found, so the kit's fix '{self.name}' is "
                "disabled. Results for some inputs may be worse.",
                file=sys.stderr,
                flush=True,
            )
            return
        original = self.original if self.original is not None else getattr(current, "_opt_core_original", current)
        try:
            wrapper = self.make_wrapper(original)
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            raise PatchError(
                f"[{self.tag}] NOT ACTIVE: {self.name}: failed to build the wrapper for "
                f"{self.target}.{self.attr}: {e!r}"
            ) from e
        try:
            wrapper._opt_core_original = original  # Record the original so a later patch wraps it, not this wrapper.
        except (AttributeError, TypeError):
            pass
        setattr(owner, leaf, wrapper)
        self.original, self.wrapper, self.state, self.error = original, wrapper, "installed", None

    def install(self):
        if self.state == "installed":
            return self.state
        self.state = "armed"
        m = sys.modules.get(self.target)
        if m is not None:
            self._unhook()
            self._apply(m)
        elif not self._hooked:
            sys.meta_path.insert(0, self)
            self._hooked = True
        return self.state

    def repatch(self, make_wrapper):
        self.make_wrapper = make_wrapper
        if self.state == "installed":
            self._apply(sys.modules[self.target])
        return self.state

    def disarm(self):
        if self.state != "armed":
            return False
        self._unhook()
        self.state = "disarmed"
        return True

    def restore(self):
        if self.state == "installed":
            owner, leaf, _ = self._resolve(sys.modules[self.target])
            setattr(owner, leaf, self.original)
            self.state = "disarmed"

    def record(self):
        return {"name": self.name, "target": self.target, "attr": self.attr, "state": self.state, "error": self.error}

    def pairs(self):
        return [("patch", self.state), ("site", f"{self.target}:{self.attr}")]


_MISSING = object()


def patch_attr_at_import(target_module, attr, make_wrapper, *, tag, name=None, exit_not_active=3, optional=False):
    """Replace `<target_module>.<attr>` with `make_wrapper(original)`, now or at first import.

    Patching the same attribute with a different `make_wrapper` replaces the earlier patch.
    """
    key = (target_module, attr)
    p = _PATCHES.get(key)
    if p is None:
        p = _PATCHES[key] = AttrPatch(
            target_module, attr, make_wrapper, tag=tag, name=name, exit_not_active=exit_not_active, optional=optional
        )
        p.install()
    elif p.make_wrapper is not make_wrapper or p.state == "disarmed":
        if p.state == "disarmed":
            p.state = "armed"
        p.make_wrapper = make_wrapper
        p.install() if p.state != "installed" else p.repatch(make_wrapper)
    return p


def not_active_line(spec, reason):
    return f"[{spec.tag}] NOT ACTIVE: {reason}"


def installed(spec):
    for f in sys.meta_path:
        if isinstance(f, Finder) and f.spec.package == spec.package:
            return f
    return None


def selection(spec, environ=None):
    environ = os.environ if environ is None else environ
    raw = (environ.get(spec.env) or "").strip()
    if not raw or raw == "off" or (spec.fold_mode and raw.lower() == "off"):
        return None, None, None
    mode = raw
    if mode not in spec.modes and spec.fold_mode and raw.lower() in spec.modes:
        mode = raw.lower()
    if mode not in spec.modes:
        return None, None, spec.unknown_line("mode", raw)
    variant = None
    if spec.variant_env:
        variant = (environ.get(spec.variant_env) or "").strip() or None
        if variant is not None and spec.variants is not None and variant not in spec.variants:
            return mode, None, spec.unknown_line("variant", variant)
    return mode, variant, None


def install(spec, environ=None):
    """Install the finder if `spec.env` selects a mode other than `off`.

    An unknown mode or variant is handled as `on_unknown` specifies.
    """
    mode, variant, refusal = selection(spec, environ)
    if refusal is not None:
        if spec.on_unknown == "refuse_at_trigger":
            f = installed(spec)
            if f is not None:
                return f
            f = Finder(spec, {"mode": mode, "variant": variant}, refuse=refusal)
            sys.meta_path.insert(0, f)
            return f
        sys.stderr.write(refusal + "\n")
        sys.stderr.flush()
        if spec.on_unknown == "exit_now":
            try:
                sys.stdout.flush()
            except Exception:  # noqa: BLE001
                pass
            os._exit(spec.exit_not_active)
        if spec.on_unknown == "exit":
            sys.exit(spec.exit_not_active)
        return None
    if mode is None:
        return None
    f = installed(spec)
    if f is not None:
        return f
    f = Finder(spec, {"mode": mode, "variant": variant})
    sys.meta_path.insert(0, f)
    return f


def disarm(spec):
    """Remove the finder for `spec`, if one is installed."""
    f = installed(spec)
    if f is None:
        return False
    f.armed = False
    f.remove()
    return True
