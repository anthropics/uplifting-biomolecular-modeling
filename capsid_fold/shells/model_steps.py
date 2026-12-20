# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run OpenFold3 0.4.1's trunk and sampling steps for fold_shell.py in separate processes.

Usage:
    model_steps.py trunk DIR <run_openfold predict arguments>
    model_steps.py sample DIR
"""

import functools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geometry import window_kinds  # noqa: E402
from shell_sampler import ShellSampler, SixChainSampler  # noqa: E402
from third_party.openfold3.denoiser import Denoiser, load_model  # noqa: E402
from third_party.openfold3.partner_template import TemplateEmbedder  # noqa: E402


class TrunkSaved(Exception):
    pass


def save_trunk(out, *predict_arguments):
    if "openfold3_opt._autoload" not in sys.modules:  # Without the kit's startup hook, OPENFOLD3_OPT has no effect.
        raise SystemExit(
            f"The openfold3 kit is not installed for {sys.executable}. Install it, or activate its environment."
        )
    from openfold3.projects.of3_all_atom.model import OpenFold3

    def run_trunk(model, batch, num_cycles, inplace_safe=False):
        template = None
        if (path := out / "input" / "template.npz").is_file():
            arrays = {k: torch.as_tensor(v, device=batch["token_mask"].device) for k, v in np.load(path).items()}
            template = model.template_embedder.forward = TemplateEmbedder(model.template_embedder, **arrays)
        outputs = OpenFold3.run_trunk(model, batch=batch, num_cycles=num_cycles, inplace_safe=inplace_safe)
        if template and template.calls != num_cycles:
            raise RuntimeError("The template was not used in every trunk pass.")
        si_input, si_trunk, zij_trunk = (v.detach().cpu().unsqueeze(1) for v in outputs)
        feats = {
            k: v.detach().cpu().unsqueeze(1)
            for k, v in batch.items()
            if torch.is_tensor(v)
            and v.numel() <= 3e8
            and not k.startswith("template")
            and k not in ("msa", "has_deletion", "deletion_value", "msa_mask")
        }
        atoms = batch["atom_array"][0] if isinstance(batch["atom_array"], (list, tuple)) else batch["atom_array"]
        torch.save(
            dict(
                feats=feats,
                si_input=si_input,
                si_trunk=si_trunk,
                zij_trunk=zij_trunk.to(torch.bfloat16),
                atom_names=[str(a) for a in atoms.atom_name],
            ),
            out / "trunk.part",
        )
        os.replace(out / "trunk.part", out / "trunk.pt")
        raise TrunkSaved("saved the trunk output and stopped as intended (this is not an error)")

    @functools.wraps(stock_init := OpenFold3.__init__)
    def init(model, *args, **kwargs):
        # Subclass because the kit sets run_trunk on both the OpenFold3 class and the instance.
        stock_init(model, *args, **kwargs)
        model.__class__ = type("TrunkOnly", (OpenFold3,), dict(run_trunk=run_trunk))

    OpenFold3.__init__ = init
    from openfold3.run_openfold import cli

    try:
        cli(args=["predict", *predict_arguments], standalone_mode=False)
    except (TrunkSaved, SystemExit) as stop:
        print(repr(stop))
    sys.stdout.flush()
    # Skip the kit's exit checks, which expect a finished prediction.
    os._exit(0 if (out / "trunk.pt").is_file() else 1)


def sample(out):
    job = json.loads((out / "job.json").read_text())
    dm = load_model(Path(os.environ["OPENFOLD3_CKPT"]), out / "window_0" / "trunk").diffusion_module.to("cuda")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    denoisers = []
    for i, kind in enumerate(window_kinds(job["target"])):
        trunk = torch.load(out / f"window_{i}" / "trunk.pt", map_location="cuda", weights_only=True)
        if trunk["atom_names"] != [
            a for names, copies in zip(job["atom_names"], kind["copies"]) for a in names * copies
        ]:
            raise SystemExit("The model ordered the window's atoms in an unexpected way.")
        denoisers.append(
            Denoiser(dm, trunk["feats"], trunk["si_input"].float(), trunk["si_trunk"].float(), trunk.pop("zij_trunk"))
        )
    sampler = (ShellSampler if "v" in job["target"] else SixChainSampler)(
        job["target"], job["atom_names"], denoisers, "cuda", job["steps"]
    )
    for i, seed in enumerate(job["seeds"], 1):
        print(f"[shell] RUN {i}/{len(job['seeds'])} seed={seed}", flush=True)
        x = sampler.sample(seed, job["starts"])
        xyz = torch.cat([v.reshape(-1, 3) for v in x]).cpu().numpy()
        if not np.isfinite(xyz).all():
            raise SystemExit(f"Seed {seed} gave NaN or infinite coordinates.")
        np.savez(out / f"seed_{seed}.npz", xyz=xyz, rank_score=sampler.rank_score(x))


if __name__ == "__main__":
    dict(trunk=save_trunk, sample=sample)[sys.argv[1]](Path(sys.argv[2]), *sys.argv[3:])
