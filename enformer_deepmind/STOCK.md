# Enformer (TensorFlow): versions and other ways to install

## Pin

The kit runs DeepMind's saved model [`deepmind/enformer/1`](https://tfhub.dev/deepmind/enformer/1), which `tensorflow_hub` downloads on first use. Its files aren't modified, and their checksums are in `stock/PINS.json`. If a run warns that it didn't check the weights, verify them with `python -I enformer_deepmind/stock/check_pins.py --weights FOLDER`.

Enformer's source code is in [`deepmind-research`](https://github.com/google-deepmind/deepmind-research) (commit `f5de0ede`), and isn't included here. It asks for TensorFlow 2.5.

## Stack

Both modes use Python 3.11, TensorFlow 2.17.1 and CUDA 12.3, and `exact` only works with that TensorFlow. All versions are in `environment/requirements.lock`.

### Install without Docker

You need NVIDIA driver 545 or newer, but not the CUDA toolkit. You can install on a login node with no GPU, and then run offline.

Unless you have [uv](../INSTALL.md#without-docker) 0.13.4 or newer, install it:

```bash
mkdir -p -m 700 ~/.cache
f=$(mktemp) && \
  curl -LsSf -o "$f" https://astral.sh/uv/0.13.4/install.sh && \
  echo "1f5390d273b0158bd5eaa3527ae049f3667baa881abb1e7c883dd637d84432f9  $f" | sha256sum -c - && \
  sh "$f" && rm -f "$f" && export PATH="$HOME/.local/bin:$PATH"
```

From the top of this repository, install the kit and download the model:

```bash
uv venv --seed --managed-python --python 3.11 ~/venvs/enformer_deepmind
source ~/venvs/enformer_deepmind/bin/activate
pip install --no-deps $(grep -E '^(wheel|setuptools)==' enformer_deepmind/environment/requirements.lock)
pip install --no-deps -r <(grep -v '^pip==' enformer_deepmind/environment/requirements.lock)
export TFHUB_CACHE_DIR=~/weights/tfhub
python -c "import tensorflow_hub as hub; hub.resolve('https://tfhub.dev/deepmind/enformer/1')"
bash enformer_deepmind/run.sh install
```

To add a package, run `uv pip install -c enformer_deepmind/environment/requirements.lock NAME`.

Then continue with [Run](README.md#run). In each new shell or job script, go to the top of this repository and repeat the `source` and `export` lines.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup), then run this from the top of the repository:

```bash
apptainer build enformer-deepmind-kit.sif docker-daemon://enformer-deepmind-kit:dev
```

To convert a saved `kit.tar` instead, replace the last argument with `docker-archive:kit.tar`.

Copy the `.sif` file to the top of this repository on your cluster. Download and check the model there:

```bash
mkdir -p weights
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer exec --nv --bind "$PWD/weights":/weights --env TFHUB_CACHE_DIR=/weights --env PYTHONNOUSERSITE=1 --bind "$PWD":/work --pwd /work enformer-deepmind-kit.sif "$@"; }
kit python -c "import tensorflow_hub as hub; hub.resolve('https://tfhub.dev/deepmind/enformer/1')"
kit python -I /kit/enformer_deepmind/stock/check_pins.py --weights /weights
```

Then continue with [Run](README.md#run), putting `kit` before each `python`, as in `ENFORMER_DEEPMIND_OPT=exact kit python enformer_deepmind/examples/predict.py`. In each new shell or job script, go to the top of this repository and repeat the `unset` and `kit()` lines.

## Reproducing the original

Predictions can vary between runs, even in the original. To compare `exact` with `off`, first run `export TF_CUDNN_USE_AUTOTUNE=0`, and use the same batch size. Check that the results are identical, especially if your GPU isn't an H100. If they differ and you need the original's numbers, use `off`.
