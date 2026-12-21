# Changes since September 2026

This update adds [ShellFold](shell_fold/README.md), which predicts whole capsids, cages, rings and filaments, and separate methods for [AAV capsids](capsid_fold/README.md) and [vaults](vault_fold/README.md).

The kits have no new optimizations. We still recommend upgrading, because we fixed bugs that affected results or security. [The release page](https://github.com/anthropics/uplifting-biomolecular-modeling/releases) lists some of them by kit.

## How to upgrade

1. If you don't use a container, [update uv](INSTALL.md#without-docker).
2. In a fresh clone and a new shell, follow your kit's README or `STOCK.md` to build a new image or environment. An old one can miss fixes, or fail to start. You can usually use your existing weights folder in those commands (in a container, only before the colon in `-v` or `--bind`), but don't skip `install --weights`.
3. In your job scripts, replace September's paths and setup lines with the new ones, or your jobs can keep running the old code.
4. If you used `run.sh warm`, run it again.

## Results that change

In any mode, the same seed can give different results than in September's release (commit `f4f62fa`). Expect this in ESM C 6B, and in the `fast` mode of ChromBPNet and of most structure prediction and design kits. In many other kits it depends on the GPU or the input.

Some fixes add a little time, mostly to very short jobs. Scripts that train or modify a model can lose most or all of the speedup.

We also removed the triangle multiplication kernels `tmk3_exact` and `tmk3_fast`. This barely affects default runs on an H100, but structure prediction in fp32 or on other GPUs can take longer or need more memory, especially in OpenDDE.

## What to change in your scripts

The kits in this table now stop with an error if they need a [public multiple sequence alignment (MSA) server](README.md#security-considerations) and you haven't asked for a search.

| Kit | One way to ask, which sends your sequences |
|---|---|
| ColabFold | Add `--host-url https://api.colabfold.com` to `run.sh pred` or `colabfold_batch`. With the kit off, scripts that import ColabFold or run `colabfold_batch` still send sequences by default. |
| Genie 3 | Set `MODEL_OPT_SERVERS=api.colabfold.com` to prepare a target. Some setups, such as notebooks, still send its sequence by default. |
| Mosaic | For Boltz, give a `TargetChain` `use_msa=True` to send that chain. With `MODEL_OPT_SERVERS=api.colabfold.com`, your scripts send every protein chain that lacks `use_msa=False`, including designed binders. |
| OpenDDE | Set `OPENDDE_REMOTE_MSA=1`. |
| OpenFold3, OpenBind-0 | Add `--use-msa-server true`. |
| Protenix v1 and v2 | Set `PROTENIX_REMOTE_MSA=1`, even for your own server. |
| PXDesign | Set `MODEL_OPT_SERVERS=protenix-server.com`. |

OpenDDE, Protenix and some other kits can stop a search even with the kit off. A script that imports Chai-1 but uses its own code to contact the public MSA server now needs `MODEL_OPT_SERVERS=api.colabfold.com`.

To search from a Python script that imports OpenFold3, OpenBind-0 or Protenix, also name the server in `MODEL_OPT_SERVERS`, as the error explains. Any program that searches by default can then use that server, so set the variable for one command at a time.

Chai-1, OpenBind-0, OpenFold3 and `opendde pred` can also stop before downloading a template. The error explains how to allow it.

**With your own MSAs, OpenFold3 and OpenBind-0 now need `--use-msa-server false`.**

Most other commands and output paths are unchanged, but check these:

- Most kits now [warn and try to continue](INSTALL.md#troubleshooting) if an optimization can't run, so exit code 0 no longer means that you got the speedup. Some run slowly on the CPU if they find no GPU.
- Many messages and some exit codes have changed, and most status lines now need `MODEL_OPT_VERBOSE=1`. Check any script that reads them or `opt_manifest.json`.
- Some files, folders and Python names inside the kits have changed. If you use September's example for Caliby, ESMFold2, Flashzoi, Protenix v1 (even a copy) or RoseTTAFold3, switch to the one in that kit's README.
- If your runs used an edited copy of a model from the current folder, many kits now need that folder in `PYTHONPATH`. Don't set a private MSA server by editing a model's code, since a kit can ignore that edit and use the public server.
- Use a new output folder for each job. If you reuse one, the kit may stop, overwrite the old results, or return them again.
- **BindCraft, Boltz-2, ESM-IF1 and Mosaic** now pick a random seed. For the old default, add `--seed 0` (37 for ESM-IF1).
- **Enformer (PyTorch), Flashzoi, GPN-Star and Profluent-E1** now keep Hugging Face offline in their images. If your script needs another download, see that kit's README.
- **Enformer (PyTorch), Flashzoi and GPN-Star** now track gradients like the originals. Outside `torch.no_grad()`, call `.detach()` on an output before `.numpy()`.
- **AlphaFold 3 (PyTorch)** now needs `--resolve_msa_overlaps=false` if you paired MSA rows by hand.
- **Boltz-2** now skips finished inputs, unless you add `--override`.
- **BoltzGen's** `run.sh design` no longer takes `--models_token`, which it used to save with your results, so leave that option out. It exits with code 1 if any design is missing, but keeps the others.
- **BoltzGen's** `fast` and `big` may now form fewer of the bonds that you ask for, such as disulfides. Check them, or use `exact`.
- **Borzoi's** example now scores a wider window. Keep using `params.json` to compare with earlier scores.
- **Caliby's** constraints now use your input's own chain letters (in mmCIF, `label_asym_id`), so check older CSV files.
- **ESMFold2 binder design** now applies its gradient fix in `fast` and `big`. For the old default, add `--upstream-fix none`. Some setups, such as your own script, no longer get [our tuned tiles](ef2inv/STOCK.md#tuned-tiles), which mainly slows `exact`.
- **Evo 2** now saves scores as numbers, not text.
- **Flashzoi's** `--tracks` now keeps the order that you give.
- **Genie 3's** `genie3 generate` now usually starts relative paths from the current folder, not `GENIE3_ROOT`.
- **Mosaic** now needs `--msa` for your own target. To run without an MSA, add `--msa empty`. With its new Docker command, change `--out runs` to `--out out`, or you lose the results when you exit.
- **OpenBind-0** now reads `~/.openfold3/runner.yml`, instead of a `runner.yml` next to its weights. If you set a private MSA server in that one, copy that setting over.
- **OpenFold3's** `fast` and `big` now use your templates and paired MSAs, or the MSA server's instead if you search. They also use the chirality of `ccd_codes` ligands, and rank clashing structures last.
- **Profluent-E1** now reads a relative `--context-path` from the current folder, not the output folder.
- **ProGen2** now needs Python 3.12 instead of 3.9, if you don't use a container.
- **ProGen2's** Python `sample()` no longer resets the seed on each call. For the old default, pass `rng_seed=42`.
- **Proteina-Complexa** needs `RF3_CKPT_PATH` and `RF3_EXEC_PATH` to score with RoseTTAFold3, the default for ligands. With `++gen_njobs=N` above 1 and no `--job-id`, our kit now runs all N jobs, on GPUs 0 to N-1, whatever `CUDA_VISIBLE_DEVICES` says.
- **ProteinMPNN's** `--pdb_path_chains` now applies to every file in an input folder.

Thanks to Dinoraptor101, jakublala, Muzansama511, nboyd and ssiddhantsharma for their reports and suggestions on GitHub.
