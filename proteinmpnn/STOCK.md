# ProteinMPNN: versions and other ways to install

## Pin

`run.sh install --weights` clones [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) at commit `8907e667`, with its weights, and doesn't patch it. Both are under the MIT license. The default and soluble `v_48_020` weights are checked against the checksums in `stock/PINS.json`. The clone's code and other weights aren't verified. The kit also includes three of the original's source files, unmodified, in `stock/src/`.

## Stack

The kit uses Python 3.11, PyTorch 2.5 and CUDA 12.4. All versions are in `environment/requirements-mpnn.lock`.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), git and gcc, but no CUDA toolkit. A cluster's GPU nodes need gcc too. Run this from `proteinmpnn/`:

```bash
uv venv --seed --managed-python --python 3.11.5 ~/venvs/proteinmpnn
source ~/venvs/proteinmpnn/bin/activate
python -m pip install --no-deps -r environment/requirements-mpnn.lock
export MPNN_DIR=~/mpnn_weights
bash run.sh install --weights "$MPNN_DIR"
```

Then follow [Run](README.md#run) from `proteinmpnn/`, with your own folder in place of `/inputs`. Repeat the `source` and `export` lines in each new shell or job.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build proteinmpnn-kit.sif proteinmpnn/environment/apptainer.def
```

Copy that file to your cluster, and run this next to it:

```bash
mkdir -p mpnn_weights inputs out
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/mpnn_weights":/opt/ProteinMPNN --bind "$PWD/inputs":/inputs --bind "$PWD/out":/kit/proteinmpnn/out proteinmpnn-kit.sif "$@"; }
export MPNN_DIR=/opt/ProteinMPNN
kit install --weights "$MPNN_DIR"
```

Then follow [Run](README.md#run), typing `kit` in place of `bash run.sh`. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

## Variables

`MPNN_DIR` is the folder with the original code and weights. The Docker image sets it, and so do the `export` lines above. If you edit the scripts in that folder (other than to add `weights_only`), `exact` runs your version, with no speedup.

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

These notes are about `opt/forward/mpnn_exact_worker/addon/mpnn_worker2.py`, and "stock" means the original.

- Equality with the stock command's bytes is obtained by executing the layers' GEMMs / reductions on tensors of the stock shape (8 clone rows x 48 neighbours per backbone), so the libraries pick the same kernels as in the stock process on the same machine; this holds on any GPU and is what `--x_all` does. The optional `--hybrid_gemm` additionally batches the three message GEMMs of each decoder layer over backbones; that is result-neutral only if the kernel cuBLAS selects for the larger M accumulates identically — a property of the full execution cell (GPU model / sm arch / torch + CUDA / cuBLAS version / dtype / step shapes). When `--hybrid_gemm` is requested the worker therefore probes, once at start-up and before any output, every (B, K, Kn) decode-step cell the job will use (each decoder layer batched vs. the per-backbone call on random tensors of exactly those shapes, private RNG) and prints one line `hybrid_gemm: PROBE PASS ...` or `hybrid_gemm: PROBE FAIL ...` (the job then runs without the lever); the verdict is recorded in `worker_timing.json["hybrid_gemm_probe"]` (cell description + per-shape results). On a card with a row ceiling in the worker's `HYBRID_GROUP_ROWS` (sm_80: 112 rows, i.e. 14 backbones at B = 8, so a 16-backbone batch runs as two groups of 8; larger groups select a different sgemm kernel there and differ by ~1e-6) the batched GEMM serves the batch in groups under the ceiling and the probe judges those group cells. The probe is judged for the job's own `--batch_size`; the cells listed here are B = 8. Observed: H100 80GB HBM3 (sm_90), H200, B200, A100-SXM4-80GB (sm_80): PASS; L40S (sm_89): FAIL. Stock outputs are per machine: stock itself is not bit-identical across GPU models or library versions.
- `--fused_draw` — the decode step's per-backbone `torch.multinomial` calls replaced by one Triton kernel per step that computes torch's own sampler: Philox4x32-10 at each backbone's generator (seed, offset), curand's uniform, ATen's exponential transform (`__logf` in float32, `log` in float64 — upstream's probabilities are float64), IEEE quotient (approximate in float32), leftmost argmax; a per-backbone draw counter advances the offset by the increment one torch draw consumes; the tile is `--batch_size` rounded up to a power of two with the extra lanes masked. Numerics: bitwise by construction, and probed at start-up against `torch.multinomial` on the device in the job's dtype.

| lever (flag) | what it does | why the outputs do not move |
|---|---|---|
| `--x_all` = `--chunk_gemm --cache_enc_ctx --graph_rng --single_graph --fused_draw --analytic_offsets --stock_shape_enc` | every decode-step GEMM at the stock per-backbone shape (8 clone rows x 48 neighbours); the decoder's encoder context assembled per decoded position from h_V / h_E (never for all positions at once) with its masks indexed directly; the WHOLE autoregressive decode step (3 decoder layers, output head, softmax, the `--fused_draw` kernel, the state commit) captured in a CUDA graph and replayed with a device-side step counter; each backbone's stream offset computed from per-call Philox increments; the encoder and the two scoring forwards per backbone on exactly the stock tensors | same shapes, so the libraries select the same kernels as the stock process on the same machine; graph replay runs the captured kernels; extra draws for already-finished shorter backbones touch only their own generator, which is reset analytically; the rest is data movement |
| `--hybrid_gemm` (probe-gated) | the three message GEMMs of each decoder layer (M = 8*48 rows per backbone) run on all backbones of a batch in one call; the M = 8 GEMMs (position-wise feed-forward, output head) stay per backbone | applied only when an on-device start-up probe of every decode-step cell of the job finds the batched call bit-identical to the per-backbone call (hardware note above); `--hybrid_gemm 0` leaves it out |

</details>
