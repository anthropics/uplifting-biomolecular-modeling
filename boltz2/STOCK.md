# Boltz-2: versions and other ways to install

## Pin

`stock/` contains an unmodified copy of [`boltz`](https://github.com/jwohlwend/boltz) 2.2.1 (commit `cb04aecc`). `run.sh install --weights` downloads `boltz2_conf.ckpt`, `boltz2_aff.ckpt`, `ccd.pkl` and `mols.tar` from Boltz's server and Hugging Face. Boltz-2's code and weights are under the MIT license.

## Stack

The kit uses Python 3.11, PyTorch 2.12 and CUDA 13.0.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), gcc and g++, but no CUDA toolkit. Run this from `boltz2/`:

```bash
uv venv --seed --managed-python --python 3.11.12 ~/venvs/boltz2
source ~/venvs/boltz2/bin/activate
python -m pip install -U pip
tmp=$(mktemp -d) && printf 'setuptools==82.0.1\n' > "$tmp/bc.txt" && grep -v -E '^(#|pip==|boltz==)' environment/requirements.lock > "$tmp/stack.txt"
python -m pip install --no-deps --build-constraint "$tmp/bc.txt" -r "$tmp/stack.txt"
python -m pip install --no-deps stock/boltz-2.2.1-py3-none-any.whl
bash run.sh install --weights ~/weights/boltz2
mkdir -p -m 700 ~/kit-cache
```

Run this now, and in each new shell or job:

```bash
source ~/venvs/boltz2/bin/activate
export BOLTZ_CACHE=~/weights/boltz2 MODEL_OPT_JIT_ROOT=~/kit-cache
export LD_LIBRARY_PATH=$(python -c 'import site; print(site.getsitepackages()[0])')/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
```

Then follow [Run](README.md#run) from `boltz2/`, replacing `/data` with your own folder.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build boltz2-kit.sif boltz2/environment/apptainer.def
```

Copy `boltz2-kit.sif` to your cluster, and run this in its folder:

```bash
mkdir -p out weights
mkdir -p -m 700 jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights":/weights/boltz2 --bind "$PWD/out":/kit/boltz2/out boltz2-kit.sif "$@"; }
export BOLTZ_CACHE=/weights/boltz2 MODEL_OPT_JIT_ROOT="$PWD/jit"
kit install --weights /weights/boltz2
```

From that folder, type `kit` instead of `bash run.sh`, with absolute paths for your own files. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

## GPU cards

The speedups need compute capability 8.0 or higher, which the V100 and T4 lack.

## Your own MSAs

Give each protein a file, as in `msa: /data/target.a3m`. You can make these locally with [`colabfold_search`](https://github.com/sokrypton/ColabFold), searching each protein separately.

To pair MSAs across chains, use `.csv` files, like those that `--use_msa_server` saves in `OUT_DIR/boltz_results_*/msa/`. Don't mix files from different complexes.

To use a private MSA server, add `--msa_server_url` to every run.

## Variables

`BOLTZ_CACHE` names the weights folder. To reuse `~/.boltz`, pass it to `install --weights` (in Docker, mount it at `/weights/boltz2`).

## Reruns

If you change an input or option, every mode but `off` moves the affected results to `OUT_DIR/replaced_*/`. `--override` overwrites them instead.

## Comparing with the original (how stock is run)

`--mode off` runs `boltz predict`, so it takes one input path and one `--seed`, and writes to `boltz_results_*/predictions/`. Give each run a new `--out_dir`.

On an H100, `exact` matches it for one input at the same seed, except with `--use_potentials`, forced constraints or very large inputs.
