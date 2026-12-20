# Security

This is research code, and it runs with your permissions. The kits, ShellFold, and the capsid and vault methods are all meant for inputs, weights and folders that you trust, on a machine or container that only you use. Check logs and outputs for secrets before you share them.

## Network

**A search for multiple sequence alignments (MSAs) or templates can send your sequences to a public server** (`api.colabfold.com` or `protenix-server.com`). Our commands only send them if you turn on a search, for example with an option or environment variable. Some of the originals' own commands search by default, such as ColabFold's `colabfold_batch` (with our kit off) and, in some setups, Genie 3's `prepare.py`. Assume that a search sends all the sequences in your input. A search, or a run with templates, can also send template names to public servers.

If you allow a server with `MODEL_OPT_SERVERS`, set it for one command at a time, since any program that searches by default can then use that server. Only use a server that you trust with your sequences. For your own server, use `https://`, since `http://` isn't encrypted. Don't put a login or token in a server's URL.

For confidential sequences, make sure that searches are off. If the model needs MSAs, supply your own or make them from local databases. To be certain, run without a network once you have the weights. For a container, use `docker run --network none -e HF_HUB_OFFLINE=1` or `apptainer run --net --network none`.

**Some runs can open network ports.** Always use a network that you trust, or a container with no network.

## Weights

**Weights can run code, so only use a weights file or folder if you trust where it came from.** Many weights are Python pickles, which are opened with `torch.load`. ChromBPNet's Keras (HDF5) files can contain code too, and the Chai-1 kit compiles the code that comes with its weights.

Download weights and databases as the model's page describes. Their providers' licenses apply. In most kits, `run.sh install --weights DIR` verifies its downloads against the checksums in `stock/PINS.json`. Delete any download that fails the check, and install again. If it still fails, install into an empty folder. Passing the check doesn't make someone else's weights folder safe.

## Shared machines

These steps make a shared machine safer, but you still need to trust its other users.

- **Make sure that no other user can write to any file or folder that you use, or to the folders above it.** Caches, such as `~/.cache` and `~/.triton`, contain code that later runs load.
- Set `TMPDIR` to the full path of a private folder (`chmod 700`) that meets the rule above.
- In most kits, `run.sh` creates a private [compile cache](INSTALL.md#compile-cache). If you choose its folder with `MODEL_OPT_JIT_ROOT`, make that folder private yourself.
- RFdiffusion caches a pickle in its `schedules` folder, and loads it without a checksum. If others can write there, set `inference.schedule_directory_path` to a private folder.

## Containers

**Our Docker containers run as root.** If you can, use a rootless runtime, such as Apptainer. Don't add privileges or mounts that you don't need.

## Python startup hook

**Most kits install a hook that runs whenever Python starts,** so give each kit its own environment. The hook is `*_opt_autoload.pth` in `site-packages`. Uninstalling the kit removes it, and moving this repository can turn it off.

When you set the kit's variable, such as `ATLASFOLD_OPT=fast`, the hook patches the original model in memory, and can stop the process if that fails. Even without the variable, some hooks stop programs that contact a public MSA or template server, and tell you how to allow it. Some also make small changes to the model or its libraries in memory.

## Dependencies

Each kit runs the original model's code, pinned to the version in its `STOCK.md`. This repository isn't maintained, so check the security advisories for the model and its dependencies before you install. Most Python packages are pinned by version, but not by checksum. Some pinned versions have known advisories, so install on a network that you trust.

Some kits download and run uv's installer, micromamba or BindCraft's `dssp` program. These downloads are verified by checksum, as are the archives that the Dockerfiles fetch by URL.

## Details for security reviewers

- The repository includes compiled GPU kernels and libraries, which the kits verify by checksum before loading. You can rebuild many of them with the included source code and build scripts.
- Many kits also generate or compile kernels on your machine.
- Kits can run unchecked code from the paths in `PYTHONPATH` and in their own variables, such as `AF3_TORCH_STOCK_PY`. Only use paths that you trust.
- Some kits load extra `sitecustomize.py` hooks during their runs, including AlphaFold 3 (JAX), BoltzGen, ChromBPNet, OpenBind-0, OpenDDE, OpenFold3 and Protenix v2.
- Some kits edit the original's source code in memory and run the result, including BoltzGen, ESMFold2, Genie 3, Proteina-Complexa, ProteinMPNN and RoseTTAFold3.
- The RFdiffusion3 and RoseTTAFold3 kits install two copies of the original, and overwrite some files in one. Any program that imports that copy gets our changes.
- The RFdiffusion kit's `--pack` option starts its workers through `bash -c`, with quoted arguments.
