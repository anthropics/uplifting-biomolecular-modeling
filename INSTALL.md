# Installing and running the kits

## GPUs

The kits need x86-64 Linux and an NVIDIA GPU. Check your driver's version with `nvidia-smi`, since each kit's minimum applies even in a container.

If a kit's commands include `h100`, replace it with your GPU's value, unless the kit's page says otherwise.

| GPU | Value | Tested with this update? |
|---|---|---|
| H100 | `h100` | Yes (80 GB), except PCIe models and MIG slices |
| H200 | `h200` | No, but it runs the H100's code |
| A100 | `a100` | No, but the kits support it. Some list a build option for it, or skip some optimizations. |
| RTX 30, 40 and 50, L4, L40, A10, A40 | `a100` | No, and some kits may not run |
| B200, B300 | `b200` or `b300` (`a100` in kits without them) | No |

Many kits won't run on a B200, B300 or RTX 50, or on GPUs older than the A100. Even if they do, results can be wrong without warning, so compare with another GPU.

On untested GPUs, speedups can be much smaller and `fast` can be less accurate, so [check your results](#checking-your-results).

Run one job per GPU, since in rare cases a shared GPU can affect your results.

## Docker

Docker needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html). Save results in a folder shared with `-v`, because the container is deleted when you exit. New files belong to root. To keep the weights elsewhere, change the path before the colon in `-v`.

## Without Docker

Follow the kit's README or `STOCK.md`. Don't skip `run.sh install`, even if you already have the weights, since it also installs the kit. Give each kit its own environment and shell, and don't move or delete this repository afterward. Your own scripts must run in the kit's environment. On a system older than Ubuntu 22.04 or RHEL 9, many kits get a smaller speedup.

Most kits need uv. Unless you have version 0.13.4 or newer, install it:

```bash
mkdir -p -m 700 ~/.cache
f=$(mktemp) && \
  curl -LsSf -o "$f" https://astral.sh/uv/0.13.4/install.sh && \
  echo "1f5390d273b0158bd5eaa3527ae049f3667baa881abb1e7c883dd637d84432f9  $f" | sha256sum -c - && \
  sh "$f" && rm -f "$f" && export PATH="$HOME/.local/bin:$PATH"
```

## Clusters

Install without Docker. Most kits install on a login node without a GPU, and run offline.

### Apptainer

If your cluster is older than RHEL 9 or Ubuntu 22.04, or lacks a CUDA toolkit that the kit needs, follow the Apptainer steps in its `STOCK.md`. AtlasFold has none.

If no machine has both Docker and Apptainer, add `--platform linux/amd64` to `docker build`, and then run `docker save -o kit.tar IMAGE`. Copy `kit.tar` to the top of this repository on your cluster. There, set `Bootstrap: docker-archive` and `From: kit.tar` in the kit's `apptainer.def`, and run the `apptainer build` step. If that fails with a `GLIBC` error, use `apptainer build --ignore-fakeroot-command`.

Give your own files as absolute paths, and list folders outside your home in `APPTAINER_BIND`. In each shell or job, first run:

```bash
unset CC CXX CUDA_HOME CUDA_PATH
```

### Compile cache

The first run can spend minutes compiling, and so can each job with a new `TMPDIR`. Unless you already set a cache folder, add this to your jobs:

```bash
mkdir -p -m 700 "$HOME/kit-cache"
export MODEL_OPT_JIT_ROOT="$HOME/kit-cache"
```

## Reproducing the original

The `exact` mode is designed to match `off`, given the same GPU, seed and batch size. Many kits need extra settings, which their pages give. Some results still differ, especially on GPUs other than the H100. In several kits, `exact` avoids a PyTorch bug that can make the original's results wrong on very large inputs.

Some kits install newer libraries than the original does, or turn on its faster settings. Even `off` can then round differently from your own install of the original. Sometimes, `exact` and `off` also ignore a setting, or stop where the original would continue.

## Checking your results

Run a few inputs in your mode and in `off`, with the same seed. Each input's results should be similar. Structures and designs can still differ, and rounding can make a borderline prediction better or worse, so compare several. If in doubt, use `off`, although it lacks some of our bug fixes.

Always check after you change a model's weights or code, since results can be wrong without warning.

## Troubleshooting

If an optimization can't run, most kits try to continue without it, usually with a `WARNING`. Some switch to `exact` or `off`. The run can then be much slower, need more GPU memory, give different results, or lose some of our bug fixes and checks. Some of these failures still stop the run.

Short jobs can be slower than the original, so run many inputs in one command.

When you add a Python package, pip can replace the kit's cuBLAS with an older one. If so, reinstall the version that pip removed.

Our GPU code could hang, so give unattended runs a time limit.

| In the kits' messages | Meaning |
|---|---|
| `ACTIVE`, `Running with ...` | Our optimizations are on, unless the mode is `off` or a warning says otherwise. |
| `NOT ACTIVE` | They are off, and the message says why. Unless you chose `off`, the run may stop with exit code 3. |
| `stock`, `upstream` | The original |
| `lever` | An optimization |
| `pin` | An expected version or checksum |

Exit code 3 can also mean that the results may be wrong, or that the kit stopped before [contacting a server](SECURITY.md#network).

Some warnings, even about possibly wrong results, don't appear until Python exits, so you can miss them in a notebook.

Set `MODEL_OPT_VERBOSE=1` to print more details, such as which optimizations ran.
