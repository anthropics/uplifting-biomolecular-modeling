# Portions derived from Protenix v2.0.0 (https://github.com/bytedance/Protenix), Copyright 2024
# ByteDance and/or its affiliates, used under the Apache License, Version 2.0.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): adapts the
# inference runner to several GPUs.
"""Protenix runner hooks for tensor-parallel inference across torchrun ranks.

By default, only rank 0 featurizes and broadcasts the features. Every rank uses rank 0's RNG state,
and only rank 0 writes outputs.
"""

from __future__ import annotations

import contextlib
import itertools
import os
import random
import signal
import sys
import time
import traceback
from typing import Any, Dict

import torch
import torch.distributed as dist

import ptx_tp
from ptx_tp import bcast as BC
from ptx_tp import dist as D

_INSTALLED = False


def rng_state() -> Dict[str, Any]:
    """Return this process's Python, NumPy and torch RNG states."""
    st = {"python": random.getstate(), "torch_cpu": torch.get_rng_state()}
    try:
        import numpy as np

        st["numpy"] = np.random.get_state()
    except Exception:
        pass
    if torch.cuda.is_available():
        st["torch_cuda"] = torch.cuda.get_rng_state()
    return st


def set_rng_state(st: Dict[str, Any]) -> None:
    if "python" in st:
        random.setstate(st["python"])
    if "numpy" in st:
        try:
            import numpy as np

            np.random.set_state(st["numpy"])
        except Exception:
            pass
    if "torch_cpu" in st:
        torch.set_rng_state(st["torch_cpu"].cpu() if isinstance(st["torch_cpu"], torch.Tensor) else st["torch_cpu"])
    if "torch_cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state(
            st["torch_cuda"].cpu() if isinstance(st["torch_cuda"], torch.Tensor) else st["torch_cuda"]
        )


def _rank() -> int:
    return dist.get_rank() if D.is_dist() else int(os.environ.get("RANK", "0"))


HOST_KEYS = ("token_bonds",)  # [N, N] features kept in host memory at large N.


_LN_SEEN = set()


def _ln_autoblock(fn, x, lim, kind, _depth=0):
    """Apply the LayerNorm `fn` to `x` in leading-dim blocks of fewer than `lim` elements."""
    if os.environ.get("PTX_TP_LN_AUTOBLOCK", "1") != "1" or x.dim() < 2:
        raise RuntimeError(
            f"[ptx_tp LN guard] {kind} input {tuple(x.shape)} is too large: {x.numel():,} elements >= {lim:,}. Split "
            "this call into row blocks."
        )
    if x.shape[0] == 1:
        y = (
            _ln_autoblock(fn, x[0], lim, kind, _depth + 1)
            if x[0].numel() >= lim and x.dim() > 2
            else fn(x[0][None])[0]
            if x[0].numel() < lim
            else None
        )
        if y is None:
            raise RuntimeError(
                f"[ptx_tp LN guard] Cannot split {kind} input {tuple(x.shape)} into blocks. A single normalized row "
                f"may have {lim:,} or more elements."
            )
        return y[None]
    per_row = x.numel() // x.shape[0]
    step = max(1, (lim - 1) // per_row)
    key = (kind, tuple(x.shape))
    if key not in _LN_SEEN and _depth == 0:
        _LN_SEEN.add(key)
        print(
            f"[ptx_tp LN guard r{os.environ.get('RANK', '0')}] {kind} input {tuple(x.shape)} has "
            f"{x.numel():,} elements (>= {lim:,}). Splitting it into blocks along the leading dimensions "
            f"(step {step} in dimension 0).",
            flush=True,
        )
    out = None
    for s0 in range(0, x.shape[0], step):
        xb = x[s0 : s0 + step]
        if xb.numel() >= lim:  # One row is still too large, so split it along the next dim.
            ys = [
                (_ln_autoblock(fn, xb[r], lim, kind, _depth + 1) if xb[r].numel() >= lim else fn(xb[r][None])[0])
                for r in range(xb.shape[0])
            ]
            y = torch.stack(ys, 0)
        else:
            y = fn(xb)
        if out is None:
            out = torch.empty((x.shape[0],) + tuple(y.shape[1:]), dtype=y.dtype, device=y.device)
        out[s0 : s0 + step] = y
        del y
    return out


def install_layernorm_numel_guard() -> None:
    """Patch LayerNorm to split large CUDA inputs into blocks with `_ln_autoblock`.

    PyTorch's CUDA layer_norm returns wrong rows above 2^32 elements.
    """
    import torch.nn.functional as F

    lim = int(os.environ.get("PTX_TP_LN_NUMEL_LIMIT", str(2**31)))
    if not getattr(F.layer_norm, "_ptx_tp_guard", False):
        _orig_ln = F.layer_norm

        def layer_norm_guarded(input, *a, **k):
            if input.is_cuda and input.numel() >= lim:
                return _ln_autoblock(lambda t: _orig_ln(t, *a, **k), input, lim, "layer_norm")
            return _orig_ln(input, *a, **k)

        layer_norm_guarded._ptx_tp_guard = True
        F.layer_norm = layer_norm_guarded
        torch.nn.functional.layer_norm = layer_norm_guarded
    try:
        from protenix.model.layer_norm.layer_norm import FusedLayerNorm

        if not getattr(FusedLayerNorm, "_ptx_tp_numel_guard", False):
            _orig_f = FusedLayerNorm.forward

            def fwd(self, x, *a, **k):
                if torch.is_tensor(x) and x.is_cuda and x.numel() >= lim:
                    return _ln_autoblock(lambda t: _orig_f(self, t, *a, **k), x, lim, "fast_layernorm")
                return _orig_f(self, x, *a, **k)

            FusedLayerNorm.forward = fwd
            FusedLayerNorm._ptx_tp_numel_guard = True
    except Exception:
        pass


def install_empty_layernorm_guard() -> None:
    """Make FusedLayerNorm return an empty tensor for empty inputs.

    Ranks that own no rows pass empty slices, which the fused kernel rejects.
    """
    try:
        from protenix.model.layer_norm.layer_norm import FusedLayerNorm
    except Exception:
        FusedLayerNorm = None
    import torch.nn as nn

    for cls in [c for c in (FusedLayerNorm,) if c is not None]:
        if getattr(cls, "_ptx_tp_empty_guard", False):
            continue
        orig = cls.forward

        def fwd(self, x, *a, _orig=orig, **k):
            if torch.is_tensor(x) and x.numel() == 0:
                return torch.empty_like(x)
            return _orig(self, x, *a, **k)

        cls.forward = fwd
        cls._ptx_tp_empty_guard = True


def install_host_resident_features(RI) -> None:
    """Keep HOST_KEYS on the host for inputs of at least PTX_TP_HOST_FEATS_ABOVE tokens."""
    if getattr(RI, "_ptx_tp_to_device_patched", False):
        return
    orig = RI.to_device
    thr = int(os.environ.get("PTX_TP_HOST_FEATS_ABOVE", "8000"))

    def to_device_hostkeys(obj, device):
        fd = obj.get("input_feature_dict") if isinstance(obj, dict) else None
        stash = {}
        if isinstance(fd, dict):
            n = int(fd["token_bonds"].shape[0]) if torch.is_tensor(fd.get("token_bonds")) else 0
            if n >= thr:
                for k in HOST_KEYS:
                    if k in fd and torch.is_tensor(fd[k]):
                        stash[k] = fd.pop(k).to("cpu")
        out = orig(obj, device)
        if stash:
            (out.get("input_feature_dict") if isinstance(out, dict) else fd).update(stash)
            if int(os.environ.get("RANK", "0")) == 0:
                ptx_tp.log(
                    f"host-resident features (N>={thr}): "
                    f"{[(k, tuple(v.shape), str(v.dtype)) for k, v in stash.items()]}"
                )
        return out

    RI.to_device = to_device_hostkeys
    RI._ptx_tp_to_device_patched = True


def drop_dead_constraint_features(data) -> None:
    """Drop the constraint features that the featurizer always attaches.

    protenix-v2 disables every constraint embedder, so they are never read.
    """
    if os.environ.get("PTX_TP_DROP_CONSTRAINT", "1") != "1":
        return
    fd = data.get("input_feature_dict", data) if isinstance(data, dict) else None
    if not isinstance(fd, dict) or "constraint_feature" not in fd:
        return
    cf = fd.pop("constraint_feature")
    fd["constraint_feature_dropped"] = torch.ones(1, dtype=torch.int64)
    try:
        tot, desc = 0, []

        def walk(x, pre=""):
            nonlocal tot
            if isinstance(x, dict):
                for k, v in x.items():
                    walk(v, pre + k + ".")
            elif torch.is_tensor(x):
                b = x.numel() * x.element_size()
                tot += b
                desc.append(f"{pre[:-1]}{tuple(x.shape)} {str(x.dtype).replace('torch.', '')} {b / 2**30:.2f} GiB")

        walk(cf)
        if int(os.environ.get("RANK", "0")) == 0:
            ptx_tp.log(
                "dropped unused constraint_feature (all constraint embedders are disabled in protenix-v2), "
                f"{tot / 2**30:.2f} GiB in total: " + "; ".join(desc[:8])
            )
    except Exception:
        pass
    del cf


def _to_host_inplace(obj, pin: bool = False):
    """Move every CUDA tensor in a nested dict or list to CPU in place."""
    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            if torch.is_tensor(v) and v.is_cuda:
                c = v.to("cpu")
                obj[k] = c.pin_memory() if pin else c
            elif isinstance(v, (dict, list)):
                _to_host_inplace(v, pin)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if torch.is_tensor(v) and v.is_cuda:
                c = v.to("cpu")
                obj[i] = c.pin_memory() if pin else c
            elif isinstance(v, (dict, list)):
                _to_host_inplace(v, pin)


def _print_top_tensors(fd, k: int = 8):
    try:
        items = [
            (v.numel() * v.element_size(), n, tuple(v.shape), str(v.dtype).replace("torch.", ""), str(v.device))
            for n, v in fd.items()
            if torch.is_tensor(v)
        ]
        items.sort(reverse=True)
        tot = sum(b for b, *_ in items) / 2**30
        desc = "; ".join(f"{n} {sh} {dt} {b / 2**30:.2f} GiB" for b, n, sh, dt, dev in items[:k])
        print(
            f"[ptx_tp r{int(os.environ.get('RANK', '0'))}] feature tensors: total {tot:.2f} GiB (largest on "
            f"{items[0][4] if items else '?'}); top-{k}: {desc}",
            flush=True,
        )
    except Exception as e:
        ptx_tp.log(f"feature tensor listing failed: {e!r}")


_FOLDS = itertools.count()


def _end_of_fold(name: str, failed: bool) -> None:
    """Record that this rank has finished a fold.

    Every rank calls this after each fold. A rank that failed exits unless the others soon end the
    fold at the same point, since they would otherwise wait for it.
    """
    if not dist.is_initialized():
        return
    store = dist.distributed_c10d._get_default_store()
    key = f"ended/{next(_FOLDS)}/{dist.group.WORLD._get_sequence_number_for_group()}"
    ended, deadline = store.add(key, 1), time.monotonic() + 20
    while failed and ended < dist.get_world_size():
        if time.monotonic() > deadline:
            traceback.print_exc()
            print(
                f"[protenix-opt] ERROR: {name} failed on GPU {_rank()}, and the other GPUs can't continue. The "
                "remaining inputs and seeds won't be predicted. If the GPU ran out of memory, use more GPUs. To "
                f"predict any other inputs, run again without {name}.",
                file=sys.stderr,
                flush=True,
            )
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.raise_signal(signal.SIGTERM)
        time.sleep(0.2)
        ended = store.add(key, 0)


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    import runner.inference as RI
    import protenix.data.inference.infer_dataloader as IDL
    from runner.dumper import DataDumper
    from protenix.model.protenix import Protenix
    from ptx_tp import trunk as T

    install_host_resident_features(RI)
    install_empty_layernorm_guard()
    install_layernorm_numel_guard()
    P = ptx_tp.tp_size_from_env()
    feat_mode = os.environ.get("PTX_TP_FEAT", "bcast").lower()

    # The launcher already created the process group, so make a second init a no-op.
    _orig_ipg = dist.init_process_group

    def _init_process_group(*a, **k):
        if dist.is_initialized():
            return None
        return _orig_ipg(*a, **k)

    dist.init_process_group = _init_process_group
    torch.distributed.init_process_group = _init_process_group

    # Run preprocess_input only on rank 0 to avoid concurrent file writes.
    try:
        import runner.batch_inference as BI

        _orig_pre = BI.preprocess_input

        def preprocess_input(*a, **k):
            if not D.is_dist():
                return _orig_pre(*a, **k)
            try:
                path = _orig_pre(*a, **k) if _rank() == 0 else None
            except Exception:
                D.broadcast_obj(None, src=0)  # Other ranks wait for this broadcast.
                raise
            if (path := D.broadcast_obj(path, src=0)) is None:
                raise RuntimeError("rank 0 could not prepare this input")
            return path

        BI.preprocess_input = preprocess_input
    except Exception as e:  # pragma: no cover
        ptx_tp.log(f"preprocess_input hook not installed: {e!r}")

    # Every rank iterates over every sample, with no dataloader workers.
    _orig_gidl = IDL.get_inference_dataloader

    def get_inference_dataloader(configs):
        configs.num_workers = 0
        ds = IDL.InferenceDataset(configs=configs)
        sampler = IDL.DistributedSampler(dataset=ds, num_replicas=1, rank=0, shuffle=False)
        return IDL.DataLoader(
            dataset=ds, batch_size=1, sampler=sampler, collate_fn=IDL.collate_fn_identity, num_workers=0
        )

    IDL.get_inference_dataloader = get_inference_dataloader
    RI.get_inference_dataloader = get_inference_dataloader
    from protenix_opt import same_names

    same_names.install(RI)

    _orig_getitem = IDL.InferenceDataset.__getitem__

    def __getitem__(self, index):
        rank = _rank()
        t0 = time.time()
        if feat_mode == "all" or not D.is_dist():
            data, atom_array, err = _orig_getitem(self, index)
            compact_templates_rank0(data)
            drop_dead_constraint_features(data)
            if D.is_dist():
                BC.assert_replicated(
                    {k: v for k, v in data.items() if k != "input_feature_dict"}
                    | {"f": data.get("input_feature_dict", {})},
                    "features",
                )
            return data, atom_array, err
        if rank == 0:
            data, atom_array, err = _orig_getitem(self, index)
            compact_templates_rank0(data)
            drop_dead_constraint_features(data)
            payload = {"data": data, "err": err}
        else:
            atom_array = None
            payload = None
        payload = BC.broadcast_tensordict(payload, src=0)
        if rank != 0:
            data, err = payload["data"], payload["err"]
            if rank == 1:
                _print_top_tensors(data.get("input_feature_dict", data), k=10)
            # Keep received features on the host, as on rank 0.
            if os.environ.get("PTX_TP_FEAT_RECV_DEVICE", "cpu") == "cpu":
                _to_host_inplace(data, pin=os.environ.get("PTX_TP_FEAT_PIN", "0") == "1")
                del payload
                torch.cuda.empty_cache()
        if ptx_tp.det_recipe():
            BC.assert_replicated(data.get("input_feature_dict", data), "input_feature_dict")
        if rank == 0:
            n_tok = int(data["N_token"].item()) if "N_token" in data else -1
            ptx_tp.log(
                f"features for sample {index} ({data.get('sample_name')}, N_token={n_tok}) featurized on rank 0 and "
                f"broadcast to {P} ranks in {time.time() - t0:.1f}s"
            )
            _print_top_tensors(data.get("input_feature_dict", data), k=10)
        try:
            from ptx_tp.trunk import mem_line as _ml

            _ml("after feature broadcast (features on host)")
        except Exception:
            pass
        return data, atom_array, err

    IDL.InferenceDataset.__getitem__ = __getitem__

    # Share rank 0's RNG state so that every rank makes the same random draws.
    _orig_predict = RI.InferenceRunner.predict

    def predict(self, data):
        if D.is_dist():
            st = D.broadcast_obj(rng_state() if _rank() == 0 else None, src=0)
            if _rank() != 0:
                set_rng_state(st)
        try:
            prediction = _orig_predict(self, data)
        except Exception:
            _end_of_fold(data["sample_name"], failed=True)
            raise
        _end_of_fold(data["sample_name"], failed=False)
        return prediction

    RI.InferenceRunner.predict = predict

    # Use the tensor-parallel trunk unless there is one rank, the input is small, or labels are given.
    _orig_loop = Protenix._main_inference_loop

    def _main_inference_loop(
        self,
        input_feature_dict,
        label_dict,
        N_cycle,
        mode,
        inplace_safe=True,
        chunk_size=4,
        symmetric_permutation=None,
        mc_dropout=False,
    ):
        N = input_feature_dict["residue_index"].shape[-1]
        layout = T.make_layout(N)
        if _rank() == 0:
            _mc_dropout_report(
                self,
                N,
                N_cycle,
                mc_dropout,
                tp=not (layout.replicated or layout.P <= 1 or label_dict is not None),
                layout=layout,
            )
        if layout.replicated or layout.P <= 1 or label_dict is not None:
            if _rank() == 0:
                ptx_tp.log(
                    f"N_token={N} < P*B={layout.P * layout.B} (or labels given): replicated regime -> "
                    "STOCK main loop on every rank"
                )
            return _orig_loop(
                self,
                input_feature_dict=input_feature_dict,
                label_dict=label_dict,
                N_cycle=N_cycle,
                mode=mode,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                symmetric_permutation=symmetric_permutation,
                mc_dropout=mc_dropout,
            )
        return T.main_inference_loop_tp(
            self,
            input_feature_dict,
            N_cycle=N_cycle,
            mode=mode,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
            mc_dropout=mc_dropout,
        )

    Protenix._main_inference_loop = _main_inference_loop

    # Only rank 0 writes outputs.
    _orig_dump = DataDumper.dump

    def dump(self, *a, **k):
        if _rank() != 0:
            return None
        return _orig_dump(self, *a, **k)

    DataDumper.dump = dump
    _orig_init = RI.InferenceRunner.__init__

    def __init__(self, configs):
        _orig_init(self, configs)
        if _rank() != 0:  # Write other ranks' error files to per-rank directories.
            self.error_dir = os.path.join(self.dump_dir, f"ERR_rank{_rank()}")

    RI.InferenceRunner.__init__ = __init__

    def error_dir(self):
        """Return the error directory, recreating it if needed.

        Any run with this --out_dir removes it when empty. A rank that cannot write its error file
        would leave the other ranks waiting.
        """
        with contextlib.suppress(OSError):
            os.makedirs(self._error_dir, exist_ok=True)
        return self._error_dir

    RI.InferenceRunner.error_dir = property(error_dir, lambda self, path: setattr(self, "_error_dir", path))

    if os.environ.get("XL_LIFT_GUARD", "0") == "1" or os.environ.get("PTX_TP_LIFT_GUARD", "0") == "1":
        install_guard_lift()

    if os.environ.get("PTX_TP_RELP", "full").lower() == "lazy":
        install_lazy_relp_fallback()

    # Avoid building dense template pair tensors on the host.
    install_template_rows_mode()

    if os.environ.get("PTX_TP_DROP_BOND_MASK", "1") == "1":
        install_bond_mask_drop()
    ptx_tp.log(
        f"runner hooks installed: dataloader(all-samples,num_workers=0) feat={feat_mode} rng-sync dump(rank0) "
        "main_loop(TP unless replicated)"
    )


def install_guard_lift() -> None:
    """Let protenix-v2 run on more than 2,560 tokens, which upstream does not support.

    The diffusion sampler stays in fp32 at every size.
    """
    v = os.environ.get("XL_DIFF_FP32")
    if v not in (None, "", "1"):
        raise ValueError(
            f"XL_DIFF_FP32={v!r} is not supported. The diffusion sampler always runs in fp32 when the token limit is "
            "disabled. Unset XL_DIFF_FP32."
        )
    import runner.inference as RI

    if getattr(RI.update_inference_configs, "_ptx_tp_lifted", False):
        return
    _orig = RI.update_inference_configs

    def _uic(configs, n_token):
        if n_token > 2560 and configs.model_name in ["protenix-v2"]:
            if os.environ.get("RANK", "0") == "0":
                print(
                    f"[protenix-opt] WARNING: this input has {int(n_token):,} tokens. Protenix v2 officially supports "
                    "up to 2,560, so don't rely on its confidence scores.",
                    file=sys.stderr,
                    flush=True,
                )
            configs.skip_amp.confidence_head = False
            configs.skip_amp.sample_diffusion = True
            print(
                f"[xl_guard] Ignoring the protenix-v2 limit of 2560 tokens at N_token={n_token} "
                "(not supported by the original Protenix). Using "
                f"skip_amp.sample_diffusion={configs.skip_amp.sample_diffusion} (fp32 sampler).",
                flush=True,
            )
            return configs
        return _orig(configs, n_token)

    _uic._ptx_tp_lifted = True
    RI.update_inference_configs = _uic
    print("[xl_guard] protenix-v2 token limit disabled (XL_LIFT_GUARD=1 behavior)", flush=True)


def install_lazy_relp_fallback() -> None:
    import protenix.model.modules.embedders as EM
    from ptx_tp.trunk import TPLazyRelp

    RPE = EM.RelativePositionEncoding
    if (
        getattr(RPE.generate_relp, "__qualname__", "").endswith("[lazy]")
        or "LazyRelp" in getattr(RPE.generate_relp, "__doc__", "")
        or ""
    ):
        return
    _gen, _fwd = RPE.generate_relp, RPE.forward

    def generate_relp(self, input_feature_dict):
        if "asym_id" not in input_feature_dict:
            return _gen(self, input_feature_dict)
        cur = input_feature_dict.get("relp")
        if cur is not None and hasattr(cur, "rows"):  # Keep an existing lazy `relp`, such as a single-GPU LazyRelp.
            return input_feature_dict
        input_feature_dict["relp"] = TPLazyRelp(input_feature_dict, self.r_max, self.s_max)
        return input_feature_dict

    def forward(self, relp_feature, row_block: int = 128):
        if not hasattr(relp_feature, "rows"):
            return _fwd(self, relp_feature)
        N = relp_feature.shape[-2]
        out = None
        for i0 in range(0, N, row_block):
            i1 = min(N, i0 + row_block)
            blk = self.linear_no_bias(relp_feature.rows(i0, i1))
            if out is None:
                out = torch.empty(tuple(blk.shape[:-3]) + (N, N, blk.shape[-1]), dtype=blk.dtype, device=blk.device)
            out[..., i0:i1, :, :] = blk
        return out

    generate_relp.__qualname__ = "RelativePositionEncoding.generate_relp[lazy]"
    RPE.generate_relp = generate_relp
    RPE.forward = forward
    ptx_tp.log(
        "lazy relative position encoding enabled (PTX_TP_RELP=lazy): TPLazyRelp.rows computes one row block at a "
        "time instead of the dense [N,N,139] tensor"
    )


def install_template_rows_mode() -> None:
    """Make the featurizer emit per-token template arrays instead of dense pair tensors."""
    import numpy as np
    from protenix.data.template.template_featurizer import Templates

    if getattr(Templates.as_protenix_dict, "_ptx_tp_rows", False):
        return

    def as_protenix_dict(self):
        if np.asarray(self.atom_mask).any():
            _am = np.asarray(self.atom_mask)
            _T = _am.shape[0]
            _n_real = int(_am.reshape(_T, -1).any(axis=1).sum())
            print(
                f"[ptx_tp] Templates loaded: {_n_real} of {_T} template slots have non-zero atom masks (tokens "
                f"covered: {int(_am.any(axis=-1).sum(axis=-1).max())})",
                flush=True,
            )
            from ptx_tp.template_real import featurizer_emit_real_rows, NOTICE

            print(f"[ptx_tp] {NOTICE}", flush=True)
            return featurizer_emit_real_rows(self)
        d = dict(self.as_data_dict())
        T, N = np.asarray(self.aatype).shape[:2]
        d["template_pseudo_beta_mask_1d"] = np.zeros((T, N), dtype=np.float32)
        d["template_backbone_frame_mask_1d"] = np.zeros((T, N), dtype=np.float32)
        d["template_pair_dense_free"] = np.array(1, dtype=np.int64)
        return d

    as_protenix_dict._ptx_tp_rows = True
    Templates.as_protenix_dict = as_protenix_dict
    ptx_tp.log(
        "row-wise template features enabled: the featurizer outputs only per-token template arrays and 1-D masks (no "
        "dense [T,N,N,44] tensor on the host)"
    )


def compact_templates_rank0(data: dict) -> None:
    """Losslessly compact the dense template pair features if all templates are empty."""
    try:
        feats = data.get("input_feature_dict") if isinstance(data, dict) else None
        if not isinstance(feats, dict) or "template_distogram" not in feats:
            return
        from ptx_tp.template import compact_template_features

        ok = compact_template_features(feats)
        ptx_tp.log(f"template features compacted before broadcast: {ok}")
    except Exception as e:
        ptx_tp.log(f"template compaction skipped: {e!r}")


def _mask_mode(N: int, mc_dropout: bool, tp: bool) -> str:
    if not mc_dropout:
        return "n/a (draw off)"
    if not tp:
        return "full-Philox (exact)"
    return (
        "full-Philox (exact)"
        if N <= int(os.environ.get("PTX_TP_DROPOUT_FULL_MAX", "6000"))
        else "block-seeded (not exact)"
    )


def _mc_dropout_report(model, N, N_cycle, mc_dropout, tp: bool, layout=None):
    """Log whether MC dropout is on, and record it and the mask mode in the run metadata."""
    draw = "on" if mc_dropout else "off"
    mask = _mask_mode(N, mc_dropout, tp)
    print(
        f"mc-dropout draw: {draw}"
        + (f" | mask: {mask}" if tp else "")
        + f"   [N_token={N} N_cycle={N_cycle} mc_dropout_apply_rate={model.configs.mc_dropout_apply_rate} "
        f"mc_dropout_rate={model.configs.mc_dropout_rate}]",
        flush=True,
    )
    try:
        ptx_tp.runmeta_update(
            kit=f"PTX_TP_ADDON v{ptx_tp.__version__}",
            prediction={
                "N_token": int(N),
                "N_cycle": int(N_cycle),
                "mc_dropout_draw": draw,
                "mask": mask,
                "tp": bool(tp),
                "P": (layout.P if layout is not None else 1),
            },
            label=os.environ.get("PTX_TP_JOB_LABEL", "job"),
            seams=(ptx_tp.ledger() if tp else "stock"),
            dropout_full_max=int(os.environ.get("PTX_TP_DROPOUT_FULL_MAX", "6000")),
        )
    except Exception as e:
        ptx_tp.log(f"failed to write run metadata: {e!r}")


def install_bond_mask_drop() -> None:
    """Stop the featurizer from building the training-only [N_atom, N_atom] bond_mask."""
    try:  # Prefer the standalone ptx_drop_bond_mask module when available.
        import ptx_drop_bond_mask

        ptx_drop_bond_mask.apply()
        return
    except ImportError:
        pass
    import numpy as np
    import protenix.data.core.featurizer as FZ

    cls = FZ.Featurizer
    if getattr(cls.get_mask_features, "_ptx_tp_nobond", False):
        return
    _orig = cls.get_mask_features
    _glpbm = FZ.get_ligand_polymer_bond_mask

    def get_mask_features(self):
        # Call upstream get_mask_features with the [N_atom, N_atom] allocations stubbed out, then drop `bond_mask`.
        n = len(self.cropped_atom_array)
        _np_zeros = np.zeros

        def _zeros(shape, *a, **k):
            if isinstance(shape, tuple) and shape == (n, n) and not a and not k:
                return _np_zeros((1, 1))
            return _np_zeros(shape, *a, **k)

        FZ.get_ligand_polymer_bond_mask = lambda atom_array: np.zeros((0, 3), dtype=np.int64)
        FZ.np.zeros = _zeros
        try:
            feats = _orig(self)
        finally:
            FZ.np.zeros = _np_zeros
            FZ.get_ligand_polymer_bond_mask = _glpbm
        feats.pop("bond_mask", None)
        return feats

    get_mask_features._ptx_tp_nobond = True
    cls.get_mask_features = get_mask_features
    ptx_tp.log("skipping the [N_atom,N_atom] int64 'bond_mask' feature, which is not used for inference")
