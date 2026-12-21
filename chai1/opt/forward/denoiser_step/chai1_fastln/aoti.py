"""Build and load AOTInductor packages of the diffusion denoiser step.

A package holds the compiled step for one crop size, so later processes skip the Dynamo compile.
Weights come from the model at load time. Like the Dynamo-compiled step, outputs are not
bit-identical to the eager step.
"""

from __future__ import annotations

import glob, hashlib, json, os, re, sys, time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from . import cpu_isa

NAME, SUBDIR, SCHEMA = "aoti", "aoti", 2
STATS: Dict[str, Any] = {
    "attached": [], "asked": [], "loaded": [], "absent": [], "mismatch": [], "built": [], "load_s": [], "errors": [],
    "aside": [], "aside_reason": None, "realigned": [], "refused": [], "isa": [],
}
SURFACE = (
    "package_dir", "step_digest", "package_name", "find", "listing", "build", "Package", "attach", "card_aside_reason",
    "step_aside", "synthetic_inputs", "report",
)


class Refused(RuntimeError):
    """Raised when a package is rejected, with the reason in `word`."""

    def __init__(self, package: str, word: str):
        super().__init__(f"{package}: {word}")
        self.package, self.word = package, word


class Unusable(RuntimeError):
    """Raised when a package does not match the current model or inputs, so the caller falls back."""


def package_dir(environ=None, create=False) -> Optional[str]:
    """Return the package directory under `$MODEL_OPT_JIT_ROOT`, or None if it is unset."""
    env = os.environ if environ is None else environ
    root = env.get("MODEL_OPT_JIT_ROOT")
    if not root:
        return None
    try:
        from chai1_opt import jit as J

        key = env.get(J.ENV_KEY) or J.cache_key(torch, env)
    except Exception:  # noqa: BLE001  # If `chai1_opt.jit` is unavailable, build a cache key here.
        cc = "gpu"
        key = (
            f"torch{str(torch.__version__).split('+')[0]}-cu"
            f"{(torch.version.cuda or 'none').replace('.', '')}-{env.get('MODEL_OPT_TARGET_GPU', cc)}"
        )
    d = os.path.join(root, key, SUBDIR)
    if create:
        os.makedirs(d, exist_ok=True)
    return d


ASIDE_ISA = cpu_isa.WORD
ASIDE_CC80 = "no_aoti_packages_cc80"  # On compute capability 8.0, a missing package falls back to eager, not Dynamo.
_CC80_WORDS = ("a100", "sm80", "cc80", "cc8.0", "8.0")


def card_aside_reason(environ=None, cc=None) -> Optional[str]:
    """Return why to use the eager step instead of Dynamo when no package exists, or None.

    Does not initialize CUDA, so that the allocator can be configured first.
    """
    if not hasattr(torch.library, "custom_op"):  # Before torch 2.4, the compiled step can give wrong coordinates.
        return "torch_too_old"
    if cc is None:
        try:
            if torch.cuda.is_initialized():
                cc = tuple(torch.cuda.get_device_capability())
        except Exception:  # noqa: BLE001
            cc = None
    if cc is not None:
        return ASIDE_CC80 if tuple(cc)[:2] == (8, 0) else None
    env = os.environ if environ is None else environ
    w = str(env.get("MODEL_OPT_TARGET_GPU") or "").strip().lower()
    return ASIDE_CC80 if w and any(w.startswith(x) for x in _CC80_WORDS) else None


def step_aside(hf, crop: int, reason: str, *, wrapper=None, events=None, n_samples=None, where=None) -> None:
    """Record, once per crop and sample count, that the eager step replaces the compiled one."""
    key = (crop, n_samples)
    if key in STATS["aside"]:
        return
    STATS["aside"].append(key)
    STATS["aside_reason"] = reason
    if wrapper is not None and not getattr(wrapper, "compile_aside", None):
        wrapper.compile_aside = reason
    if events is not None:
        events.append((crop, f"compile_aside:{reason}", 0.0))
    hf.compiled = None
    hf.stats = dict(getattr(hf, "stats", {}) or {}, compiled=f"aside:{reason}")
    print(
        f"[chai1-fastln] skipping compilation for crop {crop} on this GPU ({reason}): no ahead-of-time package"
        + (f" under {where}" if where else " directory is set")
        + " and compiling in each process costs more than it saves on this GPU. Using the eager step "
        "instead. To build the package, run 'bash run.sh warm' with the same --config. It serves runs "
        "with 5 samples and without --det 1.",
        file=sys.stderr,
        flush=True,
    )


def _versions() -> Dict[str, str]:
    return {
        "torch": str(torch.__version__),
        "schema": str(SCHEMA),
        "gpu": str(torch.cuda.is_available() and torch.cuda.get_device_capability(0)),
    }


def step_digest(hf) -> str:
    h = hashlib.sha256()
    h.update((getattr(hf, "src", None) or repr(sorted(getattr(hf, "cache_names", [])))).encode())
    h.update(json.dumps(_versions(), sort_keys=True).encode())
    h.update(getattr(hf, "method", "").encode())
    return h.hexdigest()[:12]


def crop_of(hf) -> int:
    m = re.search(r"(\d+)$", getattr(hf, "method", ""))
    return int(m.group(1)) if m else -1


def package_name(crop: int, n_samples: int, levers_word: str, digest: str) -> str:
    return f"dstep_c{crop}_s{n_samples}_{levers_word}_{digest}.pt2"


def find(dirpath: Optional[str], crop: int, n_samples: Optional[int], levers_word: str, digest: str) -> List[str]:
    if not dirpath or not os.path.isdir(dirpath):
        return []
    pat = package_name(crop, n_samples if n_samples is not None else "*", levers_word, digest)  # type: ignore[arg-type]
    return sorted(p for p in glob.glob(os.path.join(dirpath, pat)) if os.path.exists(p[:-4] + ".meta.json"))


def listing(dirpath: Optional[str]) -> List[str]:
    return (
        sorted(os.path.basename(p) for p in glob.glob(os.path.join(dirpath, "dstep_*.pt2")))
        if dirpath and os.path.isdir(dirpath)
        else []
    )


def levers_word_of(wrapper=None, *, hoister="hoist2", dit_attn=False) -> str:
    if wrapper is not None:
        hoister = getattr(wrapper, "hoister_now", lambda: getattr(wrapper, "hoister", hoister))()
        r = getattr(wrapper, "dit_attn", None)
        dit_attn = bool(r is not None and not getattr(r, "aside", None))
    return hoister + ("+dit_attn" if dit_attn else "")


def _is_input(x) -> bool:
    """Return whether a leaf is a package input rather than a per-crop constant."""
    return torch.is_tensor(x) and not (x.device.type == "cpu" and x.dim() == 0)


def _plan(args: Sequence[Any], cache: Dict[str, Any]):
    import torch.utils._pytree as P

    leaves, spec = P.tree_flatten((list(args), dict(cache)))
    kinds = ["i" if _is_input(v) else "c" for v in leaves]
    return leaves, kinds, spec


def _leaf_names(args: Sequence[Any], cache: Dict[str, Any], argnames: Sequence[str] = ()) -> List[str]:
    import torch.utils._pytree as P

    out = []
    paths, _ = P.tree_flatten_with_path((list(args), dict(cache)))
    for path, _leaf in paths:
        top, rest = path[0], path[1:]
        idx = getattr(top, "idx", getattr(top, "index", 0))
        if idx == 0:
            i = getattr(rest[0], "idx", getattr(rest[0], "index", 0)) if rest else 0
            s = f"arg:{argnames[i] if i < len(argnames) else i}"
            rest = rest[1:]
        else:
            k = getattr(rest[0], "key", None) if rest else None
            s = f"cache:{k}"
            rest = rest[1:]
        for e in rest:
            s += f"[{getattr(e, 'idx', getattr(e, 'index', getattr(e, 'key', '?')))}]"
        out.append(s)
    return out


ALIGN = 16  # In bytes. AOTInductor may copy misaligned inputs on every call.


def _aligned(t) -> bool:
    return (not torch.is_tensor(t)) or t.numel() == 0 or t.data_ptr() % ALIGN == 0


def _unaligned_example(t):
    """Return a copy of `t`, deliberately misaligned if `t` is contiguous."""
    flat = torch.empty(t.numel() + ALIGN, dtype=t.dtype, device=t.device)
    off = 1 if t.element_size() < ALIGN else 0
    v = (
        flat[off : off + t.numel()].view(t.shape)
        if t.is_contiguous()
        else torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=t.device)
    )
    v.copy_(t)
    return v


def _const_render(v):
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if torch.is_tensor(v):
        return {"t0": v.tolist(), "dtype": str(v.dtype)}
    p = getattr(v, "_path", None)
    return (
        {"obj": type(v).__name__, "path": p}
        if p is not None or not isinstance(v, (list, tuple, dict))
        else repr(v)[:80]
    )


def _consts_digest(leaves, kinds, spec) -> str:
    body = {
        "spec": repr(spec),
        "consts": [_const_render(v) for v, k in zip(leaves, kinds) if k == "c"],
        "shapes": [[list(v.shape), str(v.dtype), v.device.type] for v, k in zip(leaves, kinds) if k == "i"],
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:16]


def build(
    hf,
    kw: Dict[str, Any],
    dirpath: str,
    *,
    n_samples: Optional[int] = None,
    levers_word: str = "hoist2",
    weights: str = "user",
    log=print,
    unaligned: Sequence[str] = (),
) -> Dict[str, Any]:
    """Export and compile the step of `hf` into a package in `dirpath`."""
    import torch._dynamo.config as _dc, torch._inductor
    from torch.fx.experimental.proxy_tensor import make_fx

    _dc.capture_scalar_outputs = True
    t0 = time.perf_counter()
    with torch.no_grad():
        hf.precompute(**kw)
    args = hf._args(kw)
    crop = crop_of(hf)
    ns = int(kw["atom_noised_coords"].shape[1]) if n_samples is None else n_samples
    leaves, kinds, spec = _plan(args, hf.cache)
    names = _leaf_names(args, hf.cache, list(getattr(hf, "argnames", []) or []))
    in_names = [n for n, k in zip(names, kinds) if k == "i"]
    want_unaligned = {n for n in in_names if any(n == u or n.split(":", 1)[-1] == u for u in (unaligned or ()))}
    inputs = tuple(
        (_unaligned_example(v) if n in want_unaligned else v)
        for v, n in zip((v for v, k in zip(leaves, kinds) if k == "i"), in_names)
    )
    consts = [v for v, k in zip(leaves, kinds) if k == "c"]
    cdig = _consts_digest(leaves, kinds, spec)
    digest = step_digest(hf)
    name = package_name(crop, ns, levers_word, digest)[:-4]
    step_fn, root = getattr(hf, "_step_eager", None) or hf._step, hf.root
    import torch.utils._pytree as P

    def tensors_only(*flat_in):
        it = iter(flat_in)
        ci = iter(consts)
        full = P.tree_unflatten([next(it) if k == "i" else next(ci) for k in kinds], spec)
        return step_fn(root, *full[0], full[1])

    class _Step(torch.nn.Module):
        def forward(self, *flat_in):
            return tensors_only(*flat_in)

    route, ep = "export", None
    try:
        with torch.no_grad():
            ep = torch.export.export(_Step().eval(), inputs, strict=False)
    except Exception as e:  # noqa: BLE001
        # Sizes read from cached 0-d tensors break export, so pre-trace with real values.
        route = f"make_fx+export ({type(e).__name__})"
        with torch.no_grad():
            gm = make_fx(tensors_only, tracing_mode="real", _error_on_data_dependent_ops=False)(*inputs)
        gm.graph.eliminate_dead_code()
        gm.recompile()
        with torch.no_grad():
            ep = torch.export.export(gm, inputs, strict=False)
    t1 = time.perf_counter()
    params = dict(root.named_parameters()) if hasattr(root, "named_parameters") else {}
    named = {t.data_ptr(): n for n, t in params.items()}
    os.makedirs(dirpath, exist_ok=True)
    base = os.path.join(dirpath, name)
    tmp = f"{base}.{os.urandom(4).hex()}.partial"
    cfg = {"aot_inductor.package_constants_in_so": False} if weights == "user" else {}
    captured: Dict[str, torch.Tensor] = {}
    from torch._inductor.codecache import AotCodeCompiler

    raw = AotCodeCompiler.__dict__["compile"]
    fn = getattr(raw, "__func__", raw)

    def _grab(graph):
        try:
            captured.update({n: v for n, v in dict(graph.constants).items() if torch.is_tensor(v)})
        except Exception as e:
            STATS["errors"].append(f"constants capture: {type(e).__name__}: {e}")  # noqa: BLE001

    if isinstance(raw, staticmethod):
        AotCodeCompiler.compile = staticmethod(lambda graph, *a, **k: (_grab(graph), fn(graph, *a, **k))[1])
    else:
        AotCodeCompiler.compile = classmethod(lambda cls, graph, *a, **k: (_grab(graph), fn(cls, graph, *a, **k))[1])
    try:
        path = torch._inductor.aoti_compile_and_package(ep, package_path=tmp + ".pt2", inductor_configs=cfg)
    finally:
        AotCodeCompiler.compile = raw
    t2 = time.perf_counter()
    sources, small = {}, {}
    for fqn, t in captured.items():
        n_ = named.get(t.data_ptr())
        if weights == "user" and n_ is not None and t.shape == params[n_].shape and t.stride() == params[n_].stride():
            sources[fqn] = ["w", n_, list(t.shape), str(t.dtype)]
        else:
            sources[fqn] = ["c", list(t.shape), str(t.dtype)]
            small[fqn] = t.detach().clone().cpu()
    meta = {
        "schema": SCHEMA,
        "name": name,
        "crop": crop,
        "n_samples": ns,
        "levers": levers_word,
        "digest": digest,
        "consts_digest": cdig,
        "weights": weights,
        "kinds": "".join(kinds),
        "n_inputs": len(inputs),
        "input_shapes": [list(t.shape) for t in inputs],
        "constants": sources,
        "versions": _versions(),
        "inputs": in_names,
        "input_strides": [list(t.stride()) for t in inputs],
        "input_dtypes": [str(t.dtype) for t in inputs],
        "unaligned_inputs": sorted(want_unaligned),
        "export_route": route,
        "export_s": round(t1 - t0, 1),
        "compile_s": round(t2 - t1, 1),
        "package_bytes": os.path.getsize(path),
        "small_constants_bytes": int(sum(t.numel() * t.element_size() for t in small.values())),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    torch.save(small, tmp + ".consts.pt")
    with open(tmp + ".meta.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    # Rename the metadata file last, since find() skips packages without one.
    os.replace(tmp + ".consts.pt", base + ".consts.pt")
    os.replace(tmp + ".pt2", base + ".pt2")
    os.replace(tmp + ".meta.json", base + ".meta.json")
    STATS["built"].append(name)
    log(
        f"[chai1-fastln] AOTI built {name}: export {meta['export_s']} s ({route}), compile {meta['compile_s']} s, "
        f"{meta['package_bytes'] / 1e6:.1f} MB, {sum(1 for s in sources.values() if s[0] == 'w')} weights taken from "
        f"the model at load, {len(small)} literal constants"
    )
    return meta


class Package:
    """A loaded package whose `step` has the eager step's signature."""

    def __init__(self, hf, path: str):
        t0 = time.perf_counter()
        self.hf = hf
        import torch._inductor

        t1 = time.perf_counter()
        with open(path[:-4] + ".meta.json") as fh:
            self.meta = json.load(fh)
        self.path, self.name, self.kinds = path, self.meta["name"], self.meta["kinds"]
        # Input strides cannot be checked without the recorded layouts.
        if not self.meta.get("input_strides") or not self.meta.get("inputs"):
            raise Refused(self.name, "no_layout_meta")
        isa = cpu_isa.verdict(path)  # Check the CPU ISA before loading, since a mismatch kills the process with SIGILL.
        STATS["isa"].append(
            f"{self.name}:{isa['package']}|{isa['host']}|{isa['source']}|"
            f"{'ok' if isa['ok'] else ('unrecorded' if isa['ok'] is None else 'lacking')}"
        )
        if isa["ok"] is False:
            print(
                f"[chai1-fastln] AOTI cpu isa: cannot load {self.name}: its launcher was built for "
                f"{isa['package']}, but this host is {isa['host']} ({isa['source']}). Loading it would crash the "
                f"process ({cpu_isa.WORD})",
                file=sys.stderr,
                flush=True,
            )
            raise Refused(self.name, cpu_isa.WORD)
        # Single-threaded runner so it can be captured in a CUDA graph.
        self.runner = torch._inductor.aoti_load_package(path, run_single_threaded=True)
        t2 = time.perf_counter()
        want = list(self.runner.get_constant_fqns())
        named = dict(hf.root.named_parameters()) if hasattr(hf.root, "named_parameters") else {}
        small = (
            torch.load(path[:-4] + ".consts.pt", map_location="cpu") if os.path.exists(path[:-4] + ".consts.pt") else {}
        )
        dev = next(
            (t.device for t in named.values() if torch.is_tensor(t) and t.device.type == "cuda"), torch.device("cuda")
        )
        cmap, missing, self._keep = {}, [], []
        for fqn in want:
            src = self.meta["constants"].get(fqn)
            if src and src[0] == "w" and src[1] in named and list(named[src[1]].shape) == list(src[2]):
                cmap[fqn] = named[src[1]]
            elif fqn in small:
                t = small[fqn].to(dev)
                self._keep.append(t)
                cmap[fqn] = t
            else:
                missing.append(fqn)
        if missing:
            raise Unusable(f"{self.name}: no source found for {len(missing)} constant(s) ({missing[0]}, ...)")
        if want:
            self.runner.load_constants(cmap, check_full_update=True, user_managed=True)
        self._cache_id, self._checked = None, None
        # Indices of arguments to recheck on every call, since their layouts can change.
        self._fix_args, self._said = (), set()
        self.in_names = list(self.meta.get("inputs") or [])
        self.in_strides = [tuple(s) for s in (self.meta.get("input_strides") or [])]
        self.free = set(self.meta.get("unaligned_inputs") or [])
        t3 = time.perf_counter()
        self.load_s = round(t3 - t0, 2)
        self.load_split = {
            "import_s": round(t1 - t0, 2),
            "dlopen_s": round(t2 - t1, 2),
            "bind_s": round(t3 - t2, 2),
            "n_constants": len(want),
        }
        print(
            f"[chai1-fastln] AOTI loaded {self.name} in {self.load_s} s (launcher {self.load_split['dlopen_s']} s, "
            f"{len(want)} constants taken from the model). Crop {self.meta.get('crop')} uses the precompiled step.",
            file=sys.stderr,
            flush=True,
        )
        STATS["loaded"].append(self.name)
        STATS["load_s"].append(self.load_s)

    def _name(self, i):
        return self.in_names[i] if i < len(self.in_names) else f"input{i}"

    def _realign(self, i, t, how):
        """Return an aligned copy of input `i` in its recorded layout."""
        if self._layout_ok(i, t):
            fixed = t.clone()
        else:
            rec = tuple(self.in_strides[i])
            # A recorded stride-0 axis cannot hold distinct values.
            if any(n > 1 and st == 0 for n, st in zip(t.shape, rec)):
                raise Refused(self.name, f"layout_unproducible:{self._name(i)}")
            try:
                fixed = torch.empty_strided(tuple(t.shape), rec, dtype=t.dtype, device=t.device)
                fixed.copy_(t)
            except RuntimeError:
                raise Refused(self.name, f"layout_unproducible:{self._name(i)}") from None
        key = (i, how)
        if key not in self._said:
            self._said.add(key)
            STATS["realigned"].append(f"{self.name}:{self._name(i)}:{how}")
            lay = (
                f", strides changed from {tuple(t.stride())} to {tuple(fixed.stride())}"
                if tuple(fixed.stride()) != tuple(t.stride())
                else ""
            )
            print(
                f"[chai1-fastln] AOTI input realigned: {self._name(i)} (input {i}, {list(t.shape)} {t.dtype}, "
                f"data offset {t.data_ptr() % ALIGN} B{lay}). Copied {how} to match the 16-byte aligned layout "
                "the package was compiled for.",
                file=sys.stderr,
                flush=True,
            )
        return fixed

    def _inputs(self, args, cache):
        leaves, kinds, spec = _plan(args, cache)
        pos = [j for j, k in enumerate(kinds) if k == "i"]
        # Include `n_precompute`, since a freed dict's id can be reused.
        item = (id(cache), getattr(self.hf, "n_precompute", None))
        if item != self._cache_id:  # New cache, so check its structure and constants against the package.
            k = "".join(kinds)
            if k != self.kinds:
                raise Unusable(
                    f"{self.name}: step inputs do not match the package ({len(k)} leaves, expected {len(self.kinds)})"
                )
            if _consts_digest(leaves, kinds, spec) != self.meta["consts_digest"]:
                raise Unusable(f"{self.name}: traced constants or input shapes do not match the package")
            n_args = len(list(args))
            names = (
                _leaf_names(args, cache, list(getattr(self.hf, "argnames", []) or [])) if not self.in_names else None
            )
            if names is not None:
                self.in_names = [n for n, kk in zip(names, kinds) if kk == "i"]
            for i, j in enumerate(pos):  # AOTI code does not restride inputs, so check their strides and alignment.
                v = leaves[j]
                lay_ok = self._layout_ok(i, v)
                if lay_ok and (self._name(i) in self.free or _aligned(v)):
                    continue
                nm = self._name(i)
                if nm.startswith("cache:"):
                    if not lay_ok:
                        raise Refused(self.name, f"layout_unproducible:{nm}")
                    fixed = self._realign(i, v, "once for this prediction")
                    self._store(cache, nm, v, fixed)
                    leaves[j] = fixed
            self._fix_args = tuple(i for i in range(len(pos)) if not self._name(i).startswith("cache:"))
            self._cache_id = item
        out = [leaves[j] for j in pos]
        for i in self._fix_args:
            if not self._layout_ok(i, out[i]) or (not _aligned(out[i]) and self._name(i) not in self.free):
                out[i] = self._realign(i, out[i], "at each step")
        return out

    def _layout_ok(self, i, v) -> bool:
        """Return True if input `i` has the recorded strides on every axis longer than 1."""
        if not torch.is_tensor(v) or v.dim() == 0:
            return True
        if not self.in_strides or i >= len(self.in_strides):
            return True
        rec = self.in_strides[i]
        return len(rec) == v.dim() and all(n <= 1 or a == b for n, a, b in zip(v.shape, v.stride(), rec))

    @staticmethod
    def _store(cache, name, old, new):
        """Replace `old` with `new` under cache[key], searching nested lists and dicts."""
        key = name.split(":", 1)[1].split("[", 1)[0]
        if key not in cache:
            return
        if cache[key] is old:
            cache[key] = new
            return

        def swap(node):
            if isinstance(node, list):
                for n, x in enumerate(node):
                    if x is old:
                        node[n] = new
                        return True
                    if swap(x):
                        return True
            elif isinstance(node, dict):
                for n, x in node.items():
                    if x is old:
                        node[n] = new
                        return True
                    if swap(x):
                        return True
            elif isinstance(node, tuple):
                if any(x is old for x in node):
                    return None
            return False

        swap(cache[key])

    def step(self, root, *rest):
        *args, cache = rest
        return self.runner(*self._inputs(args, cache))


class Dispatch:
    """Run a matching package, falling back to Dynamo or eager mode."""

    def __init__(
        self, hf, dirpath, levers_word, fallback_factory, events=None, aside_reason=None, wrapper=None, eager=None
    ):
        self.hf, self.dir, self.levers, self.factory, self.events = hf, dirpath, levers_word, fallback_factory, events
        self.aside_reason, self.wrapper, self.eager = aside_reason, wrapper, eager
        self.digest, self.crop = step_digest(hf), crop_of(hf)
        self.pkg, self.fallback, self.tried = None, None, set()

    def _event(self, what, secs=0.0):
        if self.events is not None:
            self.events.append((self.crop, what, secs))

    def _refused(self, e: "Refused") -> None:
        STATS["refused"].append(f"{e.package}:{e.word}")
        self._event(f"aoti_refused:{e.word}")
        if self.eager is not None:
            print(
                f"[chai1-fastln] AOTI cannot use package {e.package}: {e.word}. Falling back to the eager step "
                f"({e.word.split(':')[0]}) for crop {self.crop}.",
                file=sys.stderr,
                flush=True,
            )
            step_aside(
                self.hf, self.crop, e.word.split(":")[0], wrapper=self.wrapper, events=self.events, where=self.dir
            )
            self.fallback = self.eager
        else:
            print(
                f"[chai1-fastln] AOTI cannot use package {e.package}: {e.word}. Falling back to the compiled step.",
                file=sys.stderr,
                flush=True,
            )
            self.hf.compiled = getattr(self.hf, "_compile_mode", None) or "default"

    def __call__(self, root, *rest):
        *args, cache = rest
        if self.pkg is None:
            names = list(getattr(self.hf, "argnames", []) or [])
            i = names.index("noise_sigma") if "noise_sigma" in names else -1
            # noise_sigma is [batch, n_samples].
            ns = int(args[i].shape[-1]) if 0 <= i < len(args) and torch.is_tensor(args[i]) else None
            key = (self.crop, ns)
            if key not in self.tried:
                self.tried.add(key)
                STATS["asked"].append(key)
                hits = find(self.dir, self.crop, ns, self.levers, self.digest)
                if hits:
                    try:
                        self.pkg = Package(self.hf, hits[0])
                        self.hf.compiled = "aoti"
                        self.hf.stats = dict(getattr(self.hf, "stats", {}) or {}, compiled="aoti", aoti=self.pkg.name)
                        STATS["attached"].append(self.pkg.name)
                        self._event(f"aoti_loaded:{self.pkg.name}", self.pkg.load_s)
                    except Refused as e:
                        self._refused(e)
                    except Exception as e:  # noqa: BLE001
                        STATS["errors"].append(f"{type(e).__name__}: {str(e)[:160]}")
                        self._event(f"aoti_unusable:{type(e).__name__}:{str(e)[:120]}")
                        print(
                            f"[chai1-opt] WARNING: could not load {hits[0]} ({STATS['errors'][-1]}), so this run is "
                            "slower. If this repeats, delete that file and run warm again with the same --config.",
                            file=sys.stderr,
                            flush=True,
                        )
                else:
                    STATS["absent"].append(package_name(self.crop, ns or 0, self.levers, self.digest))
                    self._event(f"aoti_absent:c{self.crop}_s{ns}_{self.levers}_{self.digest}")
                    if self.aside_reason and self.eager is not None:
                        step_aside(
                            self.hf,
                            self.crop,
                            self.aside_reason,
                            wrapper=self.wrapper,
                            events=self.events,
                            n_samples=ns,
                            where=self.dir,
                        )
                        self.fallback = self.eager
                    else:
                        print(
                            "[chai1-fastln] AOTI package "
                            f"{package_name(self.crop, ns or 0, self.levers, self.digest)} not found in {self.dir}. "
                            "Compiling with Dynamo instead. To build the package, source the same config and run: "
                            f"python -m chai1_opt.warm_aoti --num-diffn-samples {ns}",
                            file=sys.stderr,
                            flush=True,
                        )
        if self.pkg is not None:
            try:
                return self.pkg.step(root, *args, cache)
            except Refused as e:
                self.pkg = None
                self._refused(e)
            except Unusable as e:
                STATS["mismatch"].append(str(e)[:200])
                self._event(f"aoti_mismatch:{str(e)[:120]}")
                self.pkg = None
                if self.aside_reason and self.eager is not None:
                    print(
                        f"[chai1-fastln] AOTI package skipped for this input ({e}). Falling back to the eager step on "
                        f"this GPU ({self.aside_reason}).",
                        file=sys.stderr,
                        flush=True,
                    )
                    step_aside(
                        self.hf, self.crop, self.aside_reason, wrapper=self.wrapper, events=self.events, where=self.dir
                    )
                    self.fallback = self.eager
                else:
                    print(
                        f"[chai1-fastln] AOTI package skipped for this input ({e}). Falling back to "
                        "the Dynamo-compiled step.",
                        file=sys.stderr,
                        flush=True,
                    )
                    self.hf.compiled = getattr(self.hf, "_compile_mode", None) or "default"
        if self.fallback is None:
            self.fallback = self.factory()
            self._event("aoti_fallback:dynamo")
            self.hf.stats = dict(getattr(self.hf, "stats", {}) or {}, compiled=self.hf.compiled)
        return self.fallback(root, *args, cache)


def attach(
    hf,
    *,
    wrapper=None,
    levers_word: Optional[str] = None,
    mode: str = "default",
    dirpath: Optional[str] = None,
    events=None,
    aside_reason: Optional[str] = None,
) -> bool:
    """Replace `hf._step` with a `Dispatch` if a package may be used, and return whether it did."""
    import torch  # Needed because the imports below make `torch` a local name.

    try:
        d = dirpath if dirpath is not None else package_dir()
        lw = levers_word or levers_word_of(wrapper)
        # Skip packages when deterministic algorithms are enabled, since packages are built without them.
        if torch.are_deterministic_algorithms_enabled() or not find(d, crop_of(hf), None, lw, step_digest(hf)):
            if (crop_of(hf), None) not in STATS["asked"]:
                STATS["asked"].append((crop_of(hf), None))
            if d:
                STATS["absent"].append(f"c{crop_of(hf)}_{lw}_{step_digest(hf)}")
            if not aside_reason:
                print(
                    f"[chai1-opt] NOTE compiling the denoiser for size {crop_of(hf)}, which can take a minute. 'bash "
                    "run.sh warm', with the same --config, avoids this for runs with 5 samples and without --det 1.",
                    file=sys.stderr,
                    flush=True,
                )
            return False
    except Exception as e:  # noqa: BLE001
        STATS["errors"].append(f"attach: {type(e).__name__}: {str(e)[:160]}")
        return False
    import torch._dynamo, torch._inductor.config

    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    torch._dynamo.config.capture_scalar_outputs = True
    torch._inductor.config.fx_graph_cache = True
    eager = getattr(hf, "_step_eager", None) or hf._step
    hf._step_eager, hf._compile_mode = eager, mode
    hf._step = Dispatch(
        hf,
        d,
        lw,
        lambda: torch.compile(eager, mode=(None if mode == "default" else mode), fullgraph=False, dynamic=False),
        events=events,
        aside_reason=aside_reason,
        wrapper=wrapper,
        eager=eager,
    )
    hf.compiled = mode
    hf._graph = None
    hf.stats = dict(getattr(hf, "stats", {}) or {}, compiled=mode, aoti_dir=d)
    return True


def synthetic_inputs(
    crop: int, n_samples: int = 5, device="cuda", seed: int = 0, batch: int = 1
) -> Dict[str, torch.Tensor]:
    """Return random denoiser inputs with the model's shapes for one crop."""
    g = torch.Generator().manual_seed(seed)
    n_tok, n_atoms, stride, kvb = crop, 23 * crop, 32, 128
    nb = n_atoms // stride
    q_idx = torch.arange(n_atoms).reshape(nb, stride)
    kv = q_idx[:, :1] + (stride - kvb) // 2 + torch.arange(kvb)
    kv_mask = (kv < n_atoms) & (kv >= 0)
    kv = kv % n_atoms
    n_valid_tok = int(crop * 0.9)
    n_valid_atoms = int(n_atoms * 0.9 * 0.35)
    atom_tok = torch.zeros(n_atoms, dtype=torch.int64)
    atom_tok[:n_valid_atoms] = torch.arange(n_valid_atoms) * n_valid_tok // n_valid_atoms
    atom_mask = torch.zeros(n_atoms, dtype=torch.bool)
    atom_mask[:n_valid_atoms] = True
    tok_mask = torch.zeros(n_tok, dtype=torch.bool)
    tok_mask[:n_valid_tok] = True
    pair_mask = atom_mask[q_idx][:, :, None] & atom_mask[kv][:, None, :] & kv_mask[:, None, :]
    rn = lambda *s: torch.randn(*s, generator=g, dtype=torch.float32)  # noqa: E731
    b = batch
    kw = dict(
        token_single_initial_repr=rn(b, n_tok, 384),
        token_pair_initial_repr=rn(b, n_tok, n_tok, 256),
        token_single_trunk_repr=rn(b, n_tok, 384),
        token_pair_trunk_repr=rn(b, n_tok, n_tok, 256),
        atom_single_input_feats=rn(b, n_atoms, 128),
        atom_block_pair_input_feats=rn(b, nb, stride, kvb, 16),
        atom_single_mask=atom_mask[None].expand(b, -1).contiguous(),
        atom_block_pair_mask=pair_mask[None].expand(b, -1, -1, -1).contiguous(),
        token_single_mask=tok_mask[None].expand(b, -1).contiguous(),
        block_indices_h=q_idx,
        block_indices_w=kv,
        atom_noised_coords=rn(b, n_samples, n_atoms, 3) * 16.0,
        noise_sigma=torch.full((b, n_samples), 16.0),
        atom_token_indices=atom_tok[None].expand(b, -1).contiguous(),
    )
    return {k: v.to(device) for k, v in kw.items()}


def report() -> Dict[str, Any]:
    out = dict(unit=NAME, dir=package_dir(), **{k: (list(v) if isinstance(v, list) else v) for k, v in STATS.items()})
    out["n_asked"], out["n_loaded"], out["n_aside"], out["n_realigned"] = (
        len(STATS["asked"]),
        len(STATS["attached"]),
        len(STATS["aside"]),
        len(STATS["realigned"]),
    )
    out["refused"] = list(STATS["refused"])
    out["n_refused"] = len(STATS["refused"])
    out["isa"] = list(STATS["isa"])
    return out
