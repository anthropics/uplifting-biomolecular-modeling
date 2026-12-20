# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the
# License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# To request access to the AlphaFold 3 model parameters, follow the process set
# out at https://github.com/google-deepmind/alphafold3. You may only use these
# if received directly from Google. Use is subject to terms of use available at
# https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md

# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11):
# adds feature prefetching and a background output writer, tries autotuning only
# once, and fixes bugs.

"""AlphaFold 3 structure prediction script.

AlphaFold 3 source code is licensed under Apache License, Version 2.0. To view a
copy of this license, visit http://www.apache.org/licenses/LICENSE-2.0

To request access to the AlphaFold 3 model parameters, follow the process set
out at https://github.com/google-deepmind/alphafold3. You may only use these
if received directly from Google. Use is subject to terms of use available at
https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md
"""

from collections.abc import Callable, Sequence
import atexit
import bz2
import collections
import concurrent.futures
import contextlib
import csv
import ctypes
import dataclasses
import datetime
import enum
import functools
import gc
import gzip
import io
import logging
import lzma
import multiprocessing.connection
import os
import pathlib

# Silence tokamax CPU-fallback errors before any other imports fire them.
# tokamax logs at ERROR when a GPU kernel isn't available, then falls back
# silently — these are not real errors on CPU-only machines.
logging.getLogger('tokamax').setLevel(logging.CRITICAL)
import shutil
import string
import textwrap
import threading
import time
import typing
from typing import overload
import warnings
import zipfile

from absl import app
from absl import flags
from absl import logging as absl_logging
from alphafold3.common import folding_input
from alphafold3.common import resources
from alphafold3.constants import chemical_components
import alphafold3.cpp
from alphafold3.data import featurisation
from alphafold3.data import pipeline
from alphafold3.data.tools import shards
from alphafold3.model import features
from alphafold3.model import model
from alphafold3.model import params
from alphafold3.model import post_processing
from alphafold3.model.components import utils
from etils import epath
import haiku as hk
# Suppress "Unable to initialize backend 'tpu'" at JAX import time.
logging.getLogger('jax._src.xla_bridge').setLevel(logging.ERROR)
# Suppress XLA C++ delay-kernel timing noise (cuda_timer.cc).
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import jax
from jax import numpy as jnp
import numpy as np
import tokamax
import zstandard


@atexit.register
def _finish_open_files():
  """Flush plain files and close compressed ones at exit.

  When run by the kit's launchers, Python doesn't close files left open here.
  """
  plain = io.TextIOWrapper, io.BufferedWriter, io.BufferedRandom
  compressed = gzip.GzipFile, zipfile.ZipFile, bz2.BZ2File, lzma.LZMAFile
  files = gc.get_referrers(*plain, *compressed)
  # A zstd writer can be reached only through its text wrapper.
  files += [each.buffer for each in files if type(each) is io.TextIOWrapper]
  compressed += (zstandard.ZstdCompressionWriter,)
  # Flush twice, since compressed files can wrap plain files and be wrapped by them.
  for kinds, method in (plain, 'flush'), (compressed, 'close'), (plain, 'flush'):
    for file in (each for each in files if type(each) in kinds):
      with contextlib.suppress(OSError, ValueError):
        getattr(file, method)()


_HOME_DIR = epath.Path('~').expanduser()
_DEFAULT_MODEL_DIR = _HOME_DIR / 'models'
_DEFAULT_DB_DIR = _HOME_DIR / 'public_databases'


@enum.unique
class JaxBackend(enum.StrEnum):
  AUTO = enum.auto()
  CPU = enum.auto()
  GPU = enum.auto()


# Input and output paths.
_JSON_PATH = epath.DEFINE_path(
    'json_path',
    None,
    'Path to the input JSON file.',
)
_INPUT_DIR = epath.DEFINE_path(
    'input_dir',
    None,
    'Path to the directory containing input JSON files.',
)
_OUTPUT_DIR = epath.DEFINE_path(
    'output_dir',
    None,
    'Path to a directory where the results will be saved.',
)
MODEL_DIR = epath.DEFINE_path(
    'model_dir',
    _DEFAULT_MODEL_DIR.as_posix(),
    'Path to the model to use for inference.',
)

# Control which stages to run.
_RUN_DATA_PIPELINE = flags.DEFINE_bool(
    'run_data_pipeline',
    True,
    'Whether to run the data pipeline on the fold inputs.',
)
_RUN_INFERENCE = flags.DEFINE_bool(
    'run_inference',
    True,
    'Whether to run inference on the fold inputs.',
)

# Binary paths.
_JACKHMMER_BINARY_PATH = flags.DEFINE_string(
    'jackhmmer_binary_path',
    shutil.which('jackhmmer'),
    'Path to the Jackhmmer binary.',
)
_NHMMER_BINARY_PATH = flags.DEFINE_string(
    'nhmmer_binary_path',
    shutil.which('nhmmer'),
    'Path to the Nhmmer binary.',
)
_HMMALIGN_BINARY_PATH = flags.DEFINE_string(
    'hmmalign_binary_path',
    shutil.which('hmmalign'),
    'Path to the Hmmalign binary.',
)
_HMMSEARCH_BINARY_PATH = flags.DEFINE_string(
    'hmmsearch_binary_path',
    shutil.which('hmmsearch'),
    'Path to the Hmmsearch binary.',
)
_HMMBUILD_BINARY_PATH = flags.DEFINE_string(
    'hmmbuild_binary_path',
    shutil.which('hmmbuild'),
    'Path to the Hmmbuild binary.',
)

# Database paths.
DB_DIR = flags.DEFINE_multi_string(
    'db_dir',
    (_DEFAULT_DB_DIR.as_posix(),),
    'Path to the directory containing the databases. Can be specified multiple'
    ' times to search multiple directories in order.',
)
_SMALL_BFD_DATABASE_PATH = flags.DEFINE_string(
    'small_bfd_database_path',
    '${DB_DIR}/bfd-first_non_consensus_sequences.fasta',
    'Small BFD database path, used for protein MSA search.',
)
_SMALL_BFD_Z_VALUE = flags.DEFINE_integer(
    'small_bfd_z_value',
    None,
    'The Z-value representing the database size in number of sequences for'
    ' E-value calculation. Must be set for sharded databases.',
    lower_bound=0,
)
_MGNIFY_DATABASE_PATH = flags.DEFINE_string(
    'mgnify_database_path',
    '${DB_DIR}/mgy_clusters_2022_05.fa',
    'Mgnify database path, used for protein MSA search.',
)
_MGNIFY_Z_VALUE = flags.DEFINE_integer(
    'mgnify_z_value',
    None,
    'The Z-value representing the database size in number of sequences for'
    ' E-value calculation. Must be set for sharded databases.',
    lower_bound=0,
)
_UNIPROT_CLUSTER_ANNOT_DATABASE_PATH = flags.DEFINE_string(
    'uniprot_cluster_annot_database_path',
    '${DB_DIR}/uniprot_all_2021_04.fa',
    'UniProt database path, used for protein paired MSA search.',
)
_UNIPROT_CLUSTER_ANNOT_Z_VALUE = flags.DEFINE_integer(
    'uniprot_cluster_annot_z_value',
    None,
    'The Z-value representing the database size in number of sequences for'
    ' E-value calculation. Must be set for sharded databases.',
    lower_bound=0,
)
_UNIREF90_DATABASE_PATH = flags.DEFINE_string(
    'uniref90_database_path',
    '${DB_DIR}/uniref90_2022_05.fa',
    'UniRef90 database path, used for MSA search. The MSA obtained by '
    'searching it is used to construct the profile for template search.',
)
_UNIREF90_Z_VALUE = flags.DEFINE_integer(
    'uniref90_z_value',
    None,
    'The Z-value representing the database size in number of sequences for'
    ' E-value calculation. Must be set for sharded databases.',
    lower_bound=0,
)
_NTRNA_DATABASE_PATH = flags.DEFINE_string(
    'ntrna_database_path',
    '${DB_DIR}/nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta',
    'NT-RNA database path, used for RNA MSA search.',
)
_NTRNA_Z_VALUE = flags.DEFINE_float(
    'ntrna_z_value',
    None,
    'The Z-value representing the database size in megabases for E-value'
    ' calculation. Must be set for sharded databases.',
    lower_bound=0.0,
)
_RFAM_DATABASE_PATH = flags.DEFINE_string(
    'rfam_database_path',
    '${DB_DIR}/rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta',
    'Rfam database path, used for RNA MSA search.',
)
_RFAM_Z_VALUE = flags.DEFINE_float(
    'rfam_z_value',
    None,
    'The Z-value representing the database size in megabases for E-value'
    ' calculation. Must be set for sharded databases.',
    lower_bound=0.0,
)
_RNA_CENTRAL_DATABASE_PATH = flags.DEFINE_string(
    'rna_central_database_path',
    '${DB_DIR}/rnacentral_active_seq_id_90_cov_80_linclust.fasta',
    'RNAcentral database path, used for RNA MSA search.',
)
_RNA_CENTRAL_Z_VALUE = flags.DEFINE_float(
    'rna_central_z_value',
    None,
    'The Z-value representing the database size in megabases for E-value'
    ' calculation. Must be set for sharded databases.',
    lower_bound=0.0,
)
_PDB_DATABASE_PATH = epath.DEFINE_path(
    'pdb_database_path',
    '${DB_DIR}/mmcif_files',
    'PDB database directory with mmCIF files path, used for template search.',
)
_SEQRES_DATABASE_PATH = flags.DEFINE_string(
    'seqres_database_path',
    '${DB_DIR}/pdb_seqres_2022_09_28.fasta',
    'PDB sequence database path, used for template search.',
)


def _resolve_jax_backend() -> JaxBackend:
  """Returns the backend to run on, auto-detecting a GPU if --jax_backend=auto."""
  if _JAX_BACKEND.value != JaxBackend.AUTO:
    return _JAX_BACKEND.value
  try:
    has_gpu = bool(jax.local_devices(backend='gpu'))
  except RuntimeError:
    has_gpu = False  # JAX has no GPU backend registered at all.
  if has_gpu:
    return JaxBackend.GPU
  print('No JAX GPU backend found, falling back to CPU-only inference.')
  return JaxBackend.CPU


def _num_cpus_for_msa_tools() -> int:
  try:
    # Unfortunately, os.process_cpu_count() is only available in Python 3.13+.
    num_cpus = len(os.sched_getaffinity(0))
  except AttributeError:
    num_cpus = os.cpu_count()  # MacOS doesn't have os.sched_getaffinity().
  return min(num_cpus if num_cpus is not None else 8, 8)


# Number of CPUs to use for MSA tools.
_JACKHMMER_N_CPU = flags.DEFINE_integer(
    'jackhmmer_n_cpu',
    _num_cpus_for_msa_tools(),
    'Number of CPUs to use for Jackhmmer. Defaults to min(cpu_count, 8). Going'
    ' above 8 CPUs provides very little additional speedup.',
    lower_bound=0,
)
_JACKHMMER_MAX_PARALLEL_SHARDS = flags.DEFINE_integer(
    'jackhmmer_max_parallel_shards',
    None,
    'Maximum number of shards to search against in parallel. If unset, one'
    ' Jackhmmer instance will be run per shard. Only applicable if the'
    ' database is sharded.',
    lower_bound=1,
)
_NHMMER_N_CPU = flags.DEFINE_integer(
    'nhmmer_n_cpu',
    _num_cpus_for_msa_tools(),
    'Number of CPUs to use for Nhmmer. Defaults to min(cpu_count, 8). Going'
    ' above 8 CPUs provides very little additional speedup.',
    lower_bound=0,
)
_NHMMER_MAX_PARALLEL_SHARDS = flags.DEFINE_integer(
    'nhmmer_max_parallel_shards',
    None,
    'Maximum number of shards to search against in parallel. If unset, one'
    ' Nhmmer instance will be run per shard. Only applicable if the'
    ' database is sharded.',
    lower_bound=1,
)

# Data pipeline configuration.
_RESOLVE_MSA_OVERLAPS = flags.DEFINE_bool(
    'resolve_msa_overlaps',
    True,
    'Whether to deduplicate unpaired MSA against paired MSA. The default'
    ' behaviour matches the method described in the AlphaFold 3 paper. Set this'
    ' to false if providing custom paired MSA using the unpaired MSA field to'
    ' keep it exactly as is as deduplication against the paired MSA could break'
    ' the manually crafted pairing between MSA sequences.',
)
_MAX_TEMPLATE_DATE = flags.DEFINE_string(
    'max_template_date',
    '2021-09-30',  # By default, use the date from the AlphaFold 3 paper.
    'Maximum template release date to consider. Format: YYYY-MM-DD. All'
    ' templates released after this date will be ignored. Controls also whether'
    ' to allow use of model coordinates for a chemical component from the CCD'
    ' if RDKit conformer generation fails and the component does not have ideal'
    ' coordinates set. Only for components that have been released before this'
    ' date the model coordinates can be used as a fallback.',
)
_CONFORMER_MAX_ITERATIONS = flags.DEFINE_integer(
    'conformer_max_iterations',
    None,  # Default to RDKit default parameters value.
    'Optional override for maximum number of iterations to run for RDKit '
    'conformer search.',
    lower_bound=0,
)
_FIX_STANDALONE_GLYCANS = flags.DEFINE_bool(
    'fix_standalone_glycans',
    False,
    'AlphaFold 3 model training and evaluation filtered out leaving atoms from'
    ' glycan ligands even if they were not bonded to anything ("standalone"'
    ' glycans). Setting this flag to True fixes this undesirable behavior, but'
    ' moves away from the regime where AlphaFold 3 was trained and evaluated.',
)

# JAX inference performance tuning.
_CACHE_DIR = flags.DEFINE_string(
    'cache_dir',
    '/tmp/alphafold_cache',
    'Directory for all inference caches (JAX compilation and tokamax'
    ' autotuning). Persists within a session. For cross-session persistence on'
    ' Colab, point to a mounted Google Drive path.',
)
_GPU_DEVICE = flags.DEFINE_integer(
    'gpu_device',
    0,
    'Optional override for the GPU device to use for inference, uses zero-based'
    ' indexing. Defaults to the 0th GPU on the system. Useful on multi-GPU'
    ' systems to pin each run to a specific GPU. Note that if GPUs are already'
    ' pre-filtered by the environment (e.g. by using CUDA_VISIBLE_DEVICES),'
    ' this flag refers to the GPU index after the filtering has been done.',
)
_JAX_BACKEND = flags.DEFINE_enum_class(
    'jax_backend',
    default=JaxBackend.AUTO,
    enum_class=JaxBackend,
    help=(
        'JAX backend to use. "gpu" uses a GPU for inference. "cpu" uses a CPU'
        ' only for inference. This is much slower than using a GPU, but can be'
        ' useful for testing or running on systems without a GPU supported by'
        ' JAX. If you set this flag to "cpu", you must also set'
        ' --flash_attention_implementation=xla. "auto" (the default) uses a GPU'
        ' if JAX exposes one and otherwise falls back to the CPU, setting'
        ' --flash_attention_implementation=xla for you.'
    ),
)
_FEATURISATION_WORKERS = flags.DEFINE_integer(
    'featurisation_workers',
    0,
    'Fast-inference patch: number of CPU worker processes that featurise'
    ' upcoming (fold input, seed) items ahead of time while the GPU runs the'
    ' current one (0 = upstream behaviour: featurise all seeds of an input,'
    ' then run inference). Outputs are identical: each item is featurised by'
    ' exactly the same call with the same per-seed RandomState.',
)
_FEATURISATION_PREFETCH = flags.DEFINE_integer(
    'featurisation_prefetch',
    4,
    'Fast-inference patch: how many (fold input, seed) items to featurise'
    ' ahead of the GPU when --featurisation_workers > 0.',
)
_OUTPUT_WRITER = flags.DEFINE_bool(
    'output_writer',
    False,
    'Fast-inference patch: extract each fold job\'s inference results and'
    ' write its output files on one writer thread while the next fold job\'s'
    ' inference runs on the GPU (the same extraction and writing calls, the'
    ' same files byte for byte; they leave the GPU\'s critical path). Every'
    ' pending job is written before the process reports done.',
)
_BUCKETS = flags.DEFINE_list(
    'buckets',
    # pyformat: disable
    ['32', '64', '128', '256', '512', '768', '1024', '1280', '1536', '2048',
     '2560', '3072', '3584', '4096', '4608', '5120'],
    # pyformat: enable
    'Strictly increasing order of token sizes for which to cache compilations.'
    ' For any input with more tokens than the largest bucket size, a new bucket'
    ' is created for exactly that number of tokens.',
)
_FLASH_ATTENTION_IMPLEMENTATION = flags.DEFINE_enum(
    'flash_attention_implementation',
    default='triton',
    enum_values=['triton', 'cudnn', 'xla'],
    help=(
        "Flash attention implementation to use. 'triton' and 'cudnn' uses a"
        ' Triton and cuDNN flash attention implementation, respectively. The'
        ' Triton kernel is fastest and has been tested more thoroughly. The'
        " Triton and cuDNN kernels require Ampere GPUs or later. 'xla' uses an"
        ' XLA attention implementation (no flash attention) and is portable'
        ' across GPU devices.'
    ),
)
_NUM_RECYCLES = flags.DEFINE_integer(
    'num_recycles',
    10,
    'Number of recycles to use during inference.',
    lower_bound=1,
)
_NUM_DIFFUSION_SAMPLES = flags.DEFINE_integer(
    'num_diffusion_samples',
    5,
    'Number of diffusion samples to generate.',
    lower_bound=1,
)
_NUM_SEEDS = flags.DEFINE_integer(
    'num_seeds',
    None,
    'Number of seeds to use for inference. If set, only a single seed must be'
    ' provided in the input JSON. AlphaFold 3 will then generate random seeds'
    ' in sequence, starting from the single seed specified in the input JSON.'
    ' The full input JSON produced by AlphaFold 3 will include the generated'
    ' random seeds. If not set, AlphaFold 3 will use the seeds as provided in'
    ' the input JSON.',
    lower_bound=1,
)

# Output controls.
_SAVE_EMBEDDINGS = flags.DEFINE_bool(
    'save_embeddings',
    False,
    'Whether to save the final trunk single and pair embeddings in the output.'
    ' Note that the embeddings are large float16 arrays: num_tokens * 384'
    ' + num_tokens * num_tokens * 128.',
)
_SAVE_DISTOGRAM = flags.DEFINE_bool(
    'save_distogram',
    False,
    'Whether to save the final distogram in the output. Note that the distogram'
    ' is a large float16 array: num_tokens * num_tokens * 64.',
)
_SAVE_TERMS_OF_USE = flags.DEFINE_bool(
    'save_terms_of_use',
    True,
    'Whether to save the terms of use as an MD file in the output directory.',
)
_FORCE_OUTPUT_DIR = flags.DEFINE_bool(
    'force_output_dir',
    False,
    'Whether to force the output directory to be used even if it already exists'
    ' and is non-empty. Useful to set this to True to run the data pipeline and'
    ' the inference separately, but use the same output directory.',
)
_COMPRESS_LARGE_OUTPUT_FILES = flags.DEFINE_bool(
    'compress_large_output_files',
    False,
    'If True, compresses the output mmCIF and confidences JSON files (the two'
    ' largest files) using zstandard. Note that embeddings and distogram, if'
    ' saved, are already stored in a compressed format.',
)

# OpenFold3 weight support.
_OF3_CHECKPOINT = flags.DEFINE_string(
    'of3_checkpoint',
    None,
    'Path to an OpenFold3 .pt checkpoint file. When provided, the weights are'
    ' converted to AF3 format on first use and cached in --model_dir. The model'
    ' is then run with OF3-compatible settings (of3_weights=True). Weights are'
    ' freely available from the public AWS bucket:\n'
    '  aws s3 cp s3://openfold/staging/of3-p2-155k.pt ./of3-p2-155k.pt'
    ' --no-sign-request',
)
_OF3_WEIGHTS = flags.DEFINE_bool(
    'of3_weights',
    False,
    'Use OF3-compatible model settings (of3_weights=True). Set automatically'
    ' when --of3_checkpoint is provided. Also set this flag when --model_dir'
    ' already points to a directory of pre-converted OF3 weights.',
)
_NOJIT = flags.DEFINE_bool(
    'nojit',
    False,
    'Disable JAX JIT compilation. Useful for debugging.',
)

_USE_MSA_SERVER = flags.DEFINE_bool(
    'use_msa_server',
    False,
    'Query the ColabFold/MMseqs2 server to generate MSAs for protein and RNA'
    ' chains that are missing them. Requires internet access. Results are'
    ' cached in --cache_dir so subsequent runs skip the network.',
)

_MSA_SERVER_URL = flags.DEFINE_string(
    'msa_server_url',
    'https://api.colabfold.com',
    'URL of the ColabFold MSA server.',
)

_MSA_SERVER_USER_AGENT = flags.DEFINE_string(
    'msa_server_user_agent',
    'alphafold3/1.0',
    'HTTP User-Agent string sent to the MSA server.',
)


def _maybe_convert_of3_weights(of3_checkpoint: str, model_dir: str) -> str:
  """Convert OF3 checkpoint to AF3 format if not already done.

  Converts on first call; subsequent calls reuse the cached result.
  Returns the model_dir to use (may differ from the input if weights are
  written to a sub-directory of model_dir).
  """
  import time
  from alphafold3.model.of3_weight_converter import (
      load_of3_checkpoint,
      map_of3_to_af3,
      save_af3_params,
  )

  out_dir = pathlib.Path(model_dir)
  marker = out_dir / 'of3_ported_weights.bin.zst'
  if marker.exists():
    print(f'OF3 weights already converted at {out_dir}, skipping conversion.')
    return str(out_dir)

  print(f'Converting OF3 checkpoint: {of3_checkpoint}')
  t0 = time.perf_counter()
  sd = load_of3_checkpoint(of3_checkpoint)
  print(f'  Loaded {len(sd)} tensors ({time.perf_counter()-t0:.1f}s)')

  t0 = time.perf_counter()
  af3_params = map_of3_to_af3(sd)
  n = sum(v.size for s in af3_params.values() for v in s.values())
  print(f'  Converted {len(af3_params)} scopes, {n:,} elements ({time.perf_counter()-t0:.1f}s)')

  t0 = time.perf_counter()
  out = save_af3_params(af3_params, out_dir)
  print(f'  Saved {out}  ({out.stat().st_size/1e6:.0f} MB, {time.perf_counter()-t0:.1f}s)')
  return str(out_dir)


def make_model_config(
    *,
    flash_attention_implementation: tokamax.DotProductAttentionImplementation = 'triton',
    num_diffusion_samples: int = 5,
    num_recycles: int = 10,
    return_embeddings: bool = False,
    return_distogram: bool = False,
    of3_weights: bool = False,
) -> model.Model.Config:
  """Returns a model config with some defaults overridden."""
  config = model.Model.Config()
  config.global_config.flash_attention_implementation = (
      flash_attention_implementation
  )
  config.heads.diffusion.eval.num_samples = num_diffusion_samples
  config.num_recycles = num_recycles
  config.return_embeddings = return_embeddings
  config.return_distogram = return_distogram
  config.global_config.of3_weights = of3_weights
  return config


class ModelRunner:
  """Helper class to run structure prediction stages."""

  def __init__(
      self,
      config: model.Model.Config,
      device: jax.Device,
      model_dir: epath.PathLike,
  ):
    self._model_config = config
    self._device = device
    self._model_dir = epath.Path(model_dir)
    self._autotune_result = self._load_autotune_cache()

  @property
  def _autotune_cache_path(self) -> str | None:
    return (
        os.path.join(_CACHE_DIR.value, 'tokamax_autotune.json')
        if _CACHE_DIR.value else None
    )

  def _load_autotune_cache(self):
    path = self._autotune_cache_path
    if path and os.path.exists(path):
      print(f'Loading tokamax autotune cache from {path}')
      with open(path) as f:
        return tokamax.AutotuningResult.load(f)
    return None

  @functools.cached_property
  def model_params(self) -> hk.Params:
    """Loads model parameters from the model directory."""
    return params.get_model_haiku_params(model_dir=self._model_dir)

  @functools.cached_property
  def _jitted_apply(self):
    @hk.transform
    def forward_fn(batch):
      return model.Model(self._model_config)(batch)

    apply_fn = forward_fn.apply
    if not _NOJIT.value:
      apply_fn = jax.jit(apply_fn, device=self._device)
    return apply_fn

  @functools.cached_property
  def _model(
      self,
  ) -> Callable[[jnp.ndarray, features.BatchDict], model.ModelResult]:
    """Loads model parameters and returns a jitted model forward pass."""
    return functools.partial(self._jitted_apply, self.model_params)

  def run_inference(
      self, featurised_example: features.BatchDict, rng_key: jnp.ndarray
  ) -> model.ModelResult:
    """Computes a forward pass of the model on a featurised example."""
    featurised_example = jax.device_put(
        jax.tree_util.tree_map(
            jnp.asarray, utils.remove_invalidly_typed_feats(featurised_example)
        ),
        self._device,
    )

    if (
        self._autotune_result is None
        and self._autotune_cache_path
        and not getattr(self, '_autotune_failed', False)
    ):
      try:
        self._autotune_result = tokamax.autotune(self._model, rng_key, featurised_example)
        os.makedirs(os.path.dirname(os.path.abspath(self._autotune_cache_path)), exist_ok=True)
        with open(self._autotune_cache_path, 'w') as f:
          self._autotune_result.dump(f)
        print(f'Tokamax autotune cache saved to {self._autotune_cache_path}')
        print('Subsequent runs will load this cache and skip autotuning.')
      except Exception as e:  # pylint: disable=broad-except
        # Autotuning may be unsupported on this device or jaxlib version. Inference works without it.
        # Fast-inference patch: remember the failure so autotuning is not retried.
        self._autotune_failed = True
        try:
          from tokamax import config as tokamax_config  # pylint: disable=g-import-not-at-top
          policy = tokamax_config.autotuning_cache_miss_fallback.value
        except Exception:  # pylint: disable=broad-except
          policy = 'unknown'
        cause = (str(e).strip().splitlines() or [''])[-1][:200]
        print(f'Tokamax autotune unavailable ({type(e).__name__}: {cause}); kernel configs from '
              f"tokamax's packaged tables, else tokamax_autotuning_cache_miss_fallback={policy}.")

    if self._autotune_result is not None:
      with self._autotune_result:
        result = self._model(rng_key, featurised_example)
    else:
      result = self._model(rng_key, featurised_example)
    result = jax.tree.map(np.asarray, result)
    result = jax.tree.map(
        lambda x: x.astype(jnp.float32) if x.dtype == jnp.bfloat16 else x,
        result,
    )
    result = dict(result)
    identifier = self.model_params['__meta__']['__identifier__'].tobytes()
    result['__identifier__'] = identifier
    return result

  def extract_inference_results(
      self,
      batch: features.BatchDict,
      result: model.ModelResult,
      target_name: str,
  ) -> list[model.InferenceResult]:
    """Extracts inference results from model outputs."""
    return list(
        model.Model.get_inference_result(
            batch=batch, result=result, target_name=target_name
        )
    )

  def extract_embeddings(
      self, result: model.ModelResult, num_tokens: int
  ) -> dict[str, np.ndarray] | None:
    """Extracts embeddings from model outputs."""
    embeddings = {}
    if 'single_embeddings' in result:
      embeddings['single_embeddings'] = result['single_embeddings'][
          :num_tokens
      ].astype(np.float16)
    if 'pair_embeddings' in result:
      embeddings['pair_embeddings'] = result['pair_embeddings'][
          :num_tokens, :num_tokens
      ].astype(np.float16)
    return embeddings or None

  def extract_distogram(
      self, result: model.ModelResult, num_tokens: int
  ) -> np.ndarray | None:
    """Extracts distogram from model outputs."""
    if 'distogram' not in result['distogram']:
      return None
    distogram = result['distogram']['distogram'][:num_tokens, :num_tokens, :]
    return distogram


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ResultsForSeed:
  """Stores the inference results (diffusion samples) for a single seed.

  Attributes:
    seed: The seed used to generate the samples.
    inference_results: The inference results, one per sample.
    full_fold_input: The fold input that must also include the results of
      running the data pipeline - MSA and templates.
    embeddings: The final trunk single and pair embeddings, if requested.
    distogram: The token distance histogram, if requested.
  """

  seed: int
  inference_results: Sequence[model.InferenceResult]
  full_fold_input: folding_input.Input
  embeddings: dict[str, np.ndarray] | None = None
  distogram: np.ndarray | None = None


# Keep each input's userCCD entries out of the shared CCD cache.
_load_ccd = chemical_components._load_ccd_pickle_cached
chemical_components._load_ccd_pickle_cached = lambda path: (
    collections.ChainMap({}, _load_ccd(path))
)


def _featurise_one_seed(
    fold_input: folding_input.Input,
    seed: int,
    buckets: Sequence[int] | None,
    ref_max_modified_date: datetime.date | None,
    conformer_max_iterations: int | None,
    resolve_msa_overlaps: bool,
    fix_standalone_glycans: bool,
) -> features.BatchDict:
  """Featurise one seed of a fold input exactly as `featurise_input` does."""
  ccd = chemical_components.Ccd(user_ccd=fold_input.user_ccd)
  single_seed_input = dataclasses.replace(fold_input, rng_seeds=(seed,))
  return featurisation.featurise_input(
      fold_input=single_seed_input,
      buckets=buckets,
      ccd=ccd,
      verbose=False,
      ref_max_modified_date=ref_max_modified_date,
      conformer_max_iterations=conformer_max_iterations,
      resolve_msa_overlaps=resolve_msa_overlaps,
      fix_standalone_glycans=fix_standalone_glycans,
  )[0]


def _end_with_a_worker(pool):
  """Break the pool if a worker dies, so callers don't hang on a partial result."""
  workers, pipe = [*pool._processes.values()], pool._result_queue._writer

  def watch():
    ended = multiprocessing.connection.wait([w.sentinel for w in workers])
    if any(w.join() or w.exitcode for w in workers if w.sentinel in ended):
      for worker in workers:
        worker.kill()
      pipe.close()

  threading.Thread(target=watch, daemon=True).start()


class FeaturisationPrefetcher:
  """Featurise (fold input, seed) items in worker processes ahead of the GPU.

  Items must be enqueued in the order that `get` will request them.
  """

  def __init__(self, num_workers: int, prefetch: int):
    import concurrent.futures
    import multiprocessing

    self._pool = concurrent.futures.ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=multiprocessing.get_context('fork'),
        # Set PR_SET_PDEATHSIG to SIGKILL, so that workers end with this process.
        initializer=lambda: ctypes.CDLL(None).prctl(1, 9),
    )
    # Workers could hang freeing the parent's GPU arrays.
    os.register_at_fork(after_in_child=gc.freeze)
    self._prefetch = max(1, prefetch)
    self._pending = collections.OrderedDict()
    self._queue = collections.deque()

  def enqueue(self, key, fold_input, seed, **featurise_kwargs):
    # The pool forks all its workers on the first submit, so call `_end_with_a_worker` after it.
    first = not self._pool._processes
    self._queue.append((key, fold_input, seed, featurise_kwargs))
    self._top_up()
    if first:
      _end_with_a_worker(self._pool)

  def _top_up(self):
    while self._queue and len(self._pending) < self._prefetch:
      if self._queue[0][0] in self._pending:
        break  # Wait for the earlier item with the same key.
      key, fold_input, seed, kw = self._queue.popleft()
      self._pending[key] = (fold_input, kw), self._pool.submit(_featurise_one_seed, fold_input, seed, **kw)

  def get(self, key, fold_input, options) -> features.BatchDict:
    self._top_up()
    if key not in self._pending:
      raise KeyError(f'Featurisation item {key} was never enqueued.')
    requested, future = self._pending.pop(key)
    if requested != (fold_input, options):
      raise ValueError(
          'The script changes a job after its features are requested. Pass'
          ' --featurisation_workers=0 to turn off feature prefetching.'
      )
    example = future.result()
    self._top_up()
    return example

  def shutdown(self):
    self._pool.shutdown(wait=False, cancel_futures=True)


_AT_END = contextlib.ExitStack()


class OutputWriter:
  """Run result extraction and output writing on a single background thread.

  Tasks run in submission order. A task's exception is re-raised by a later `submit` or by `drain`.
  """

  def __init__(self):
    self._pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=1, thread_name_prefix='output_writer'
    )
    self._pending: list[concurrent.futures.Future] = []
    # Finish pending writes even if a later input fails.
    _AT_END.callback(self._pool.shutdown)

  def submit(self, fn, *args, **kwargs) -> concurrent.futures.Future:
    for done in [f for f in self._pending if f.done()]:
      self._pending.remove(done)
      done.result()  # Re-raise an earlier failure from the writer thread.
    future = self._pool.submit(fn, *args, **kwargs)
    self._pending.append(future)
    return future

  def submit_job(self, fn) -> concurrent.futures.Future:
    """Submit a job's last task, and wait for earlier jobs if over 4 GiB is queued."""
    future = self.submit(fn)
    future.ends_job = True
    if sum(getattr(f, 'nbytes', 0) for f in self._pending) > 4 << 30:
      concurrent.futures.wait([f for f in self._pending if hasattr(f, 'ends_job')][:-4])
    return future

  def drain(self) -> None:
    """Block until every submitted task has finished."""
    pending, self._pending = self._pending, []
    for future in pending:
      future.result()

  def shutdown(self) -> None:
    self.drain()
    self._pool.shutdown(wait=True)


def predict_structure(
    fold_input: folding_input.Input,
    model_runner: ModelRunner,
    *,
    buckets: Sequence[int] | None = None,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    resolve_msa_overlaps: bool = True,
    fix_standalone_glycans: bool = False,
    prefetcher: 'FeaturisationPrefetcher | None' = None,
    writer: OutputWriter | None = None,
) -> Sequence[ResultsForSeed] | Sequence[concurrent.futures.Future]:
  """Runs the full inference pipeline to predict structures for each seed.

  With a `writer`, return futures of ResultsForSeed, extracted on the writer thread.
  """

  print(f'Featurising data with {len(fold_input.rng_seeds)} seed(s)...')
  featurisation_start_time = time.time()
  options = dict(
      buckets=buckets,
      ref_max_modified_date=ref_max_modified_date,
      conformer_max_iterations=conformer_max_iterations,
      resolve_msa_overlaps=resolve_msa_overlaps,
      fix_standalone_glycans=fix_standalone_glycans,
  )
  if prefetcher is None:
    featurised_examples = [
        _featurise_one_seed(fold_input, seed, **options)
        for seed in fold_input.rng_seeds
    ]
  else:
    # Fetch each seed's example lazily from the worker processes.
    featurised_examples = (
        prefetcher.get((fold_input.name, seed_idx), fold_input, options)
        for seed_idx in range(len(fold_input.rng_seeds))
    )
  print(
      f'Featurising data with {len(fold_input.rng_seeds)} seed(s) took'
      f' {time.time() - featurisation_start_time:.2f} seconds.'
  )
  print(
      'Running model inference and extracting output structure samples with'
      f' {len(fold_input.rng_seeds)} seed(s)...'
  )
  all_inference_start_time = time.time()
  all_inference_results = []
  for seed, example in zip(fold_input.rng_seeds, featurised_examples):
    print(f'Running model inference with seed {seed}...')
    inference_start_time = time.time()
    rng_key = jax.random.PRNGKey(seed)
    result = model_runner.run_inference(example, rng_key)
    print(
        f'Running model inference with seed {seed} took'
        f' {time.time() - inference_start_time:.2f} seconds.'
    )

    def extract(seed=seed, example=example, result=result) -> ResultsForSeed:
      print(f'Extracting inference results with seed {seed}...')
      extract_structures = time.time()
      inference_results = model_runner.extract_inference_results(
          batch=example, result=result, target_name=fold_input.name
      )
      num_tokens = len(inference_results[0].metadata['token_chain_ids'])  # pyrefly: ignore[bad-argument-type]
      embeddings = model_runner.extract_embeddings(
          result=result, num_tokens=num_tokens
      )
      distogram = model_runner.extract_distogram(
          result=result, num_tokens=num_tokens
      )
      print(
          f'Extracting {len(inference_results)} inference samples with'
          f' seed {seed} took {time.time() - extract_structures:.2f}'
          ' seconds.'
      )
      return ResultsForSeed(
          seed=seed,
          inference_results=inference_results,
          full_fold_input=fold_input,
          embeddings=embeddings,
          distogram=distogram,
      )

    if writer is None:
      all_inference_results.append(extract())
    else:
      # Extract on the writer thread while the next seed or fold job runs.
      all_inference_results.append(writer.submit(extract))
      all_inference_results[-1].nbytes = sum(
          getattr(x, 'nbytes', 0) for x in jax.tree.leaves((example, result))
      )
      del example, result
  print(
      'Running model inference and extracting output structures with'
      f' {len(fold_input.rng_seeds)} seed(s) took'
      f' {time.time() - all_inference_start_time:.2f} seconds.'
  )
  return all_inference_results


def write_fold_input_json(
    fold_input: folding_input.Input,
    output_dir: epath.PathLike,
) -> None:
  """Writes the input JSON to the output directory."""
  output_dir = epath.Path(output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  path = output_dir / f'{fold_input.sanitised_name()}_data.json'
  print(f'Writing model input JSON to {path}')
  path.write_text(fold_input.to_json())


def write_outputs(
    all_inference_results: Sequence[ResultsForSeed],
    output_dir: epath.PathLike,
    job_name: str,
    *,
    compress_large_output_files: bool = False,
    save_terms_of_use: bool = True,
) -> None:
  """Writes outputs to the specified output directory."""
  ranking_scores = []
  max_ranking_score = None
  max_ranking_result = None

  if _OF3_WEIGHTS.value:
    output_terms = (
        '# OUTPUT TERMS OF USE\n\n'
        'These structure predictions were generated using OpenFold3 model weights,\n'
        'which are licensed under the Apache License, Version 2.0.\n\n'
        'The AlphaFold 3 Output Terms of Use (which restrict commercial use) do NOT\n'
        'apply to outputs generated with OpenFold3 weights. You are free to use these\n'
        'outputs for any purpose, including commercial applications, subject only to\n'
        'the Apache 2.0 license.\n\n'
        'OpenFold3 weights: https://github.com/aqlaboratory/openfold\n'
        'Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0\n\n'
        'AlphaFold 3 code is copyright Google DeepMind, also Apache 2.0:\n'
        'https://github.com/google-deepmind/alphafold3\n'
    )
  else:
    output_terms = (
        epath.Path(alphafold3.cpp.__file__).parent / 'OUTPUT_TERMS_OF_USE.md'
    ).read_text()

  output_dir = epath.Path(output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  for results_for_seed in all_inference_results:
    seed = results_for_seed.seed
    for sample_idx, result in enumerate(results_for_seed.inference_results):
      sample_dir = output_dir / f'seed-{seed}_sample-{sample_idx}'
      sample_dir.mkdir(parents=True, exist_ok=True)
      post_processing.write_output(
          inference_result=result,
          output_dir=sample_dir,
          name=f'{job_name}_seed-{seed}_sample-{sample_idx}',
          compress=compress_large_output_files,
      )
      ranking_score = float(result.metadata['ranking_score'])
      ranking_scores.append((seed, sample_idx, ranking_score))
      if max_ranking_score is None or ranking_score > max_ranking_score:
        max_ranking_score = ranking_score
        max_ranking_result = result

    if embeddings := results_for_seed.embeddings:
      embeddings_dir = output_dir / f'seed-{seed}_embeddings'
      embeddings_dir.mkdir(parents=True, exist_ok=True)
      post_processing.write_embeddings(
          embeddings=embeddings,
          output_dir=embeddings_dir,
          name=f'{job_name}_seed-{seed}',
      )

    if (distogram := results_for_seed.distogram) is not None:
      distogram_dir = output_dir / f'seed-{seed}_distogram'
      distogram_dir.mkdir(parents=True, exist_ok=True)
      distogram_path = distogram_dir / f'{job_name}_seed-{seed}_distogram.npz'
      with io.BytesIO() as bio:
        np.savez_compressed(bio, distogram=distogram.astype(np.float16))
        distogram_path.write_bytes(bio.getvalue())

  if max_ranking_result is not None:  # True iff ranking_scores non-empty.
    post_processing.write_output(
        inference_result=max_ranking_result,
        output_dir=output_dir,
        # The output terms of use are the same for all seeds/samples.
        terms_of_use=output_terms if save_terms_of_use else None,
        name=job_name,
        compress=compress_large_output_files,
    )
    # Save csv of ranking scores with seeds and sample indices, to allow easier
    # comparison of ranking scores across different runs.
    ranking_scores_csv_path = output_dir / f'{job_name}_ranking_scores.csv'
    with ranking_scores_csv_path.open('w') as f:
      writer = csv.writer(f)
      writer.writerow(['seed', 'sample', 'ranking_score'])
      writer.writerows(ranking_scores)


def replace_db_dir(
    path_with_db_dir: epath.PathLike, db_dirs: Sequence[str]
) -> str:
  """Replaces the DB_DIR placeholder in a path with the given DB_DIR."""
  path_with_db_dir = os.fspath(path_with_db_dir)
  template = string.Template(path_with_db_dir)
  if 'DB_DIR' in template.get_identifiers():
    for db_dir in db_dirs:
      path = template.substitute(DB_DIR=db_dir)
      if epath.Path(path).exists():
        return path
    raise FileNotFoundError(
        f'{path_with_db_dir} with ${{DB_DIR}} not found in any of {db_dirs}.'
    )
  if (sharded_paths := shards.get_sharded_paths(path_with_db_dir)) is not None:
    db_exists = all(epath.Path(p).exists() for p in sharded_paths)
  else:
    db_exists = epath.Path(path_with_db_dir).exists()
  if not db_exists:
    raise FileNotFoundError(f'{path_with_db_dir} does not exist.')
  return path_with_db_dir


@overload
def process_fold_input(
    fold_input: folding_input.Input,
    data_pipeline_config: pipeline.DataPipelineConfig | None,
    *,
    model_runner: None,
    output_dir: epath.PathLike,
    buckets: Sequence[int] | None = None,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    resolve_msa_overlaps: bool = True,
    fix_standalone_glycans: bool = False,
    force_output_dir: bool = False,
    compress_large_output_files: bool = False,
    save_terms_of_use: bool = True,
) -> folding_input.Input:
  ...


@overload
def process_fold_input(
    fold_input: folding_input.Input,
    data_pipeline_config: pipeline.DataPipelineConfig | None,
    *,
    model_runner: ModelRunner,
    output_dir: epath.PathLike,
    buckets: Sequence[int] | None = None,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    resolve_msa_overlaps: bool = True,
    fix_standalone_glycans: bool = False,
    force_output_dir: bool = False,
    compress_large_output_files: bool = False,
    save_terms_of_use: bool = True,
) -> Sequence[ResultsForSeed]:
  ...


def process_fold_input(
    fold_input: folding_input.Input,
    data_pipeline_config: pipeline.DataPipelineConfig | None,
    *,
    model_runner: ModelRunner | None,
    output_dir: epath.PathLike,
    buckets: Sequence[int] | None = None,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    resolve_msa_overlaps: bool = True,
    fix_standalone_glycans: bool = False,
    force_output_dir: bool = False,
    compress_large_output_files: bool = False,
    save_terms_of_use: bool = True,
    prefetcher: 'FeaturisationPrefetcher | None' = None,
    writer: OutputWriter | None = None,
) -> folding_input.Input | Sequence[ResultsForSeed] | concurrent.futures.Future:
  """Runs data pipeline and/or inference on a single fold input.

  With a `writer` (--output_writer) the job's result extraction and output
  writing are submitted to the writer thread and the return value is the
  Future of its Sequence[ResultsForSeed], resolved once the outputs are written.

  Args:
    fold_input: Fold input to process.
    data_pipeline_config: Data pipeline config to use. If None, skip the data
      pipeline.
    model_runner: Model runner to use. If None, skip inference.
    output_dir: Output directory to write to.
    buckets: Bucket sizes to pad the data to, to avoid excessive re-compilation
      of the model. If None, calculate the appropriate bucket size from the
      number of tokens. If not None, must be a sequence of at least one integer,
      in strictly increasing order. Will raise an error if the number of tokens
      is more than the largest bucket size.
    ref_max_modified_date: Optional maximum date that controls whether to allow
      use of model coordinates for a chemical component from the CCD if RDKit
      conformer generation fails and the component does not have ideal
      coordinates set. Only for components that have been released before this
      date the model coordinates can be used as a fallback.
    conformer_max_iterations: Optional override for maximum number of iterations
      to run for RDKit conformer search.
    resolve_msa_overlaps: Whether to deduplicate unpaired MSA against paired
      MSA. The default behaviour matches the method described in the AlphaFold 3
      paper. Set this to false if providing custom paired MSA using the unpaired
      MSA field to keep it exactly as is as deduplication against the paired MSA
      could break the manually crafted pairing between MSA sequences.
    fix_standalone_glycans: If True, standalone glycans are preserved when
      filter_leaving_atoms is True. This is False by default to match the
      AlphaFold 3 paper. Note that the model has been trained with the default
      setting, so setting this to True may cause non-standard behaviour of the
      model.
    force_output_dir: If True, do not create a new output directory even if the
      existing one is non-empty. Instead use the existing output directory and
      potentially overwrite existing files. If False, create a new timestamped
      output directory instead if the existing one is non-empty.
    compress_large_output_files: If True, compress large output files (mmCIF and
      confidences JSON) using zstandard.
    save_terms_of_use: If True, write the terms of use to the output directory.

  Returns:
    The processed fold input, or the inference results for each seed.

  Raises:
    ValueError: If the fold input has no chains.
  """
  print(f'\nRunning fold job {fold_input.name}...')

  if not fold_input.chains:
    raise ValueError('Fold input has no chains.')

  output_dir = epath.Path(output_dir)
  if not force_output_dir and output_dir.exists() and any(output_dir.iterdir()):
    new_output_dir = (
        output_dir.parent
        / f'{output_dir.name}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
    )
    print(
        f'Output will be written in {new_output_dir} since {output_dir} is'
        ' non-empty.'
    )
    output_dir = new_output_dir
  else:
    print(f'Output will be written in {output_dir}')

  if data_pipeline_config is None:
    print('Skipping data pipeline...')
  else:
    print('Running data pipeline...')
    fold_input = pipeline.DataPipeline(data_pipeline_config).process(fold_input)

  if _USE_MSA_SERVER.value:
    from alphafold3.data import msa_server as _msa_server
    _msa_server.save_msas(fold_input, output_dir)

  write_fold_input_json(fold_input, output_dir)
  if model_runner is None:
    print('Skipping model inference...')
    output = fold_input
  else:
    print(
        f'Predicting 3D structure for {fold_input.name} with'
        f' {len(fold_input.rng_seeds)} seed(s)...'
    )
    all_inference_results = predict_structure(
        fold_input=fold_input,
        model_runner=model_runner,
        buckets=buckets,
        ref_max_modified_date=ref_max_modified_date,
        conformer_max_iterations=conformer_max_iterations,
        resolve_msa_overlaps=resolve_msa_overlaps,
        fix_standalone_glycans=fix_standalone_glycans,
        prefetcher=prefetcher,
        writer=writer,
    )
    print(f'Writing outputs with {len(fold_input.rng_seeds)} seed(s)...')

    def write(results: Sequence[ResultsForSeed]) -> Sequence[ResultsForSeed]:
      write_outputs(
          all_inference_results=results,
          output_dir=output_dir,
          job_name=fold_input.sanitised_name(),
          compress_large_output_files=compress_large_output_files,
          save_terms_of_use=save_terms_of_use,
      )
      print(f'Fold job {fold_input.name} done, output written to {output_dir}\n')
      return results

    if writer is None:
      return write(all_inference_results)
    # The per-seed futures finish first, since the writer runs tasks in order on one thread.
    return writer.submit_job(
        lambda futures=all_inference_results: write(
            [f.result() for f in futures]
        )
    )

  print(f'Fold job {fold_input.name} done, output written to {output_dir}\n')
  return output


@contextlib.contextmanager
def _finishing_writes():
  with _AT_END:
    yield


@_finishing_writes()
def main(_):
  # Suppress tokamax noise: autotuning cache-miss spam and CPU-fallback errors
  # for gated_linear_unit (tokamax logs at ERROR but handles the fallback).
  # tokamax uses absl logging, which has its own handler that doesn't propagate
  # to the root logger — so we attach the filter to both.
  class _SuppressTokamax(logging.Filter):
    def filter(self, record):
      msg = record.getMessage()
      return 'Autotuning cache miss' not in msg and 'Failed to run implementation' not in msg
  _tokamax_filter = _SuppressTokamax()
  logging.getLogger().addFilter(_tokamax_filter)
  logging.getLogger('absl').addFilter(_tokamax_filter)
  try:
    absl_logging.get_absl_handler().addFilter(_tokamax_filter)
  except Exception:
    pass

  # Suppress int64-truncation UserWarning from featurization (expected without
  # JAX_ENABLE_X64).
  warnings.filterwarnings('ignore', message='.*int64.*')

  # Reduce absl verbosity so pipeline INFO logs (bucket sizes etc.) are hidden.
  absl_logging.set_verbosity(absl_logging.WARNING)

  if _CACHE_DIR.value is not None:
    _jax_cache = os.path.join(_CACHE_DIR.value, 'jax')
    os.makedirs(_jax_cache, exist_ok=True)
    jax.config.update('jax_compilation_cache_dir', _jax_cache)

  if _JSON_PATH.value is None == _INPUT_DIR.value is None:
    raise ValueError(
        'Exactly one of --json_path or --input_dir must be specified.'
    )

  if not _RUN_INFERENCE.value and not _RUN_DATA_PIPELINE.value:
    raise ValueError(
        'At least one of --run_inference or --run_data_pipeline must be'
        ' set to true.'
    )

  if _INPUT_DIR.value is not None:
    fold_inputs = folding_input.load_fold_inputs_from_dir(_INPUT_DIR.value)
  elif _JSON_PATH.value is not None:
    fold_inputs = folding_input.load_fold_inputs_from_path(_JSON_PATH.value)
  else:
    raise AssertionError(
        'Exactly one of --json_path or --input_dir must be specified.'
    )

  if _OUTPUT_DIR.value is None:
    raise ValueError('Output directory must be specified with --output_dir.')

  # Make sure we can create the output directory before running anything.
  try:
    _OUTPUT_DIR.value.mkdir(parents=True, exist_ok=True)
  except OSError as e:
    print(f'Failed to create output directory {_OUTPUT_DIR.value}: {e}')
    raise

  jax_backend = _resolve_jax_backend() if _RUN_INFERENCE.value else None
  if _RUN_INFERENCE.value:
    # Fail early on incompatible devices, but only if we're running inference.
    if jax_backend == JaxBackend.CPU:
      if _FLASH_ATTENTION_IMPLEMENTATION.value != 'xla':
        if _JAX_BACKEND.value == JaxBackend.AUTO:
          # The CPU was auto-detected rather than asked for, so pick the only
          # flash attention implementation that can run on it.
          print(
              'Setting --flash_attention_implementation=xla, required for'
              ' CPU-only inference.'
          )
          _FLASH_ATTENTION_IMPLEMENTATION.value = 'xla'
        else:
          raise ValueError(
              'For CPU-only inference, the --flash_attention_implementation'
              ' must be set to "xla".'
          )
    elif jax_backend == JaxBackend.GPU:
      gpu_devices = jax.local_devices(backend='gpu')
      if gpu_devices:
        compute_capability = float(
            gpu_devices[_GPU_DEVICE.value].compute_capability
        )
        if compute_capability < 6.0:
          raise ValueError(
              'AlphaFold 3 requires at least GPU compute capability 6.0 (see'
              ' https://developer.nvidia.com/cuda-gpus).'
          )
        elif 7.0 <= compute_capability < 8.0:
          xla_flags = os.environ.get('XLA_FLAGS')
          required_flag = (
              '--xla_disable_hlo_passes=custom-kernel-fusion-rewriter'
          )
          if not xla_flags or required_flag not in xla_flags:
            raise ValueError(
                'For devices with GPU compute capability 7.x (see'
                ' https://developer.nvidia.com/cuda-gpus) the ENV XLA_FLAGS'
                f' must include "{required_flag}".'
            )
          if _FLASH_ATTENTION_IMPLEMENTATION.value != 'xla':
            raise ValueError(
                'For devices with GPU compute capability 7.x (see'
                ' https://developer.nvidia.com/cuda-gpus) the'
                ' --flash_attention_implementation must be set to "xla".'
            )
    else:
      raise ValueError(f'Unsupported JAX backend: {jax_backend}')

  max_template_date = datetime.date.fromisoformat(_MAX_TEMPLATE_DATE.value)
  if _RUN_DATA_PIPELINE.value:
    expand_path = lambda x: replace_db_dir(x, DB_DIR.value)
    data_pipeline_config = pipeline.DataPipelineConfig(
        jackhmmer_binary_path=_JACKHMMER_BINARY_PATH.value,  # pyrefly: ignore[bad-argument-type]
        nhmmer_binary_path=_NHMMER_BINARY_PATH.value,  # pyrefly: ignore[bad-argument-type]
        hmmalign_binary_path=_HMMALIGN_BINARY_PATH.value,  # pyrefly: ignore[bad-argument-type]
        hmmsearch_binary_path=_HMMSEARCH_BINARY_PATH.value,  # pyrefly: ignore[bad-argument-type]
        hmmbuild_binary_path=_HMMBUILD_BINARY_PATH.value,  # pyrefly: ignore[bad-argument-type]
        small_bfd_database_path=expand_path(_SMALL_BFD_DATABASE_PATH.value),
        small_bfd_z_value=_SMALL_BFD_Z_VALUE.value,
        mgnify_database_path=expand_path(_MGNIFY_DATABASE_PATH.value),
        mgnify_z_value=_MGNIFY_Z_VALUE.value,
        uniprot_cluster_annot_database_path=expand_path(
            _UNIPROT_CLUSTER_ANNOT_DATABASE_PATH.value
        ),
        uniprot_cluster_annot_z_value=_UNIPROT_CLUSTER_ANNOT_Z_VALUE.value,
        uniref90_database_path=expand_path(_UNIREF90_DATABASE_PATH.value),
        uniref90_z_value=_UNIREF90_Z_VALUE.value,
        ntrna_database_path=expand_path(_NTRNA_DATABASE_PATH.value),
        ntrna_z_value=_NTRNA_Z_VALUE.value,
        rfam_database_path=expand_path(_RFAM_DATABASE_PATH.value),
        rfam_z_value=_RFAM_Z_VALUE.value,
        rna_central_database_path=expand_path(_RNA_CENTRAL_DATABASE_PATH.value),
        rna_central_z_value=_RNA_CENTRAL_Z_VALUE.value,
        pdb_database_path=expand_path(_PDB_DATABASE_PATH.value),
        seqres_database_path=expand_path(_SEQRES_DATABASE_PATH.value),
        jackhmmer_n_cpu=_JACKHMMER_N_CPU.value,
        jackhmmer_max_parallel_shards=_JACKHMMER_MAX_PARALLEL_SHARDS.value,
        nhmmer_n_cpu=_NHMMER_N_CPU.value,
        nhmmer_max_parallel_shards=_NHMMER_MAX_PARALLEL_SHARDS.value,
        max_template_date=max_template_date,
    )
  else:
    data_pipeline_config = None

  # Handle OF3 weight conversion before inference.
  model_dir = MODEL_DIR.value
  use_of3_weights = _OF3_WEIGHTS.value
  if _OF3_CHECKPOINT.value:
    model_dir = _maybe_convert_of3_weights(_OF3_CHECKPOINT.value, model_dir)
    use_of3_weights = True

  if not use_of3_weights:
    notice = textwrap.wrap(
        'Running AlphaFold 3. Please note that standard AlphaFold 3 model'
        ' parameters are only available under terms of use provided at'
        ' https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md.'
        ' If you do not agree to these terms and are using AlphaFold 3 derived'
        ' model parameters, cancel execution of AlphaFold 3 inference with'
        ' CTRL-C, and do not use the model parameters.',
        break_long_words=False,
        break_on_hyphens=False,
        width=80,
    )
    print('\n' + '\n'.join(notice) + '\n')

  if _RUN_INFERENCE.value:
    devices = jax.local_devices(backend=jax_backend)
    if jax_backend == JaxBackend.CPU:
      device = devices[0]
      print(f'Found local CPU devices: {devices}, using device 0: {device}')
    elif jax_backend == JaxBackend.GPU:
      print(
          f'Found local GPU devices: {devices}, using device '
          f'{_GPU_DEVICE.value}: {devices[_GPU_DEVICE.value]}'
      )
      device = devices[_GPU_DEVICE.value]
    else:
      raise ValueError(f'Unsupported JAX backend: {jax_backend}')

    print('Building model from scratch...')
    model_runner = ModelRunner(
        config=make_model_config(
            flash_attention_implementation=typing.cast(
                tokamax.DotProductAttentionImplementation,
                _FLASH_ATTENTION_IMPLEMENTATION.value,
            ),
            num_diffusion_samples=_NUM_DIFFUSION_SAMPLES.value,
            num_recycles=_NUM_RECYCLES.value,
            return_embeddings=_SAVE_EMBEDDINGS.value,
            return_distogram=_SAVE_DISTOGRAM.value,
            of3_weights=use_of3_weights,
        ),
        device=device,
        model_dir=model_dir,
    )
    # Check we can load the model parameters before launching anything.
    print('Checking that model parameters can be loaded...')
    _ = model_runner.model_params
  else:
    model_runner = None

  prefetcher = None
  buckets_for_inference = (
      None if _NOJIT.value else tuple(int(bucket) for bucket in _BUCKETS.value)
  )
  if (
      _FEATURISATION_WORKERS.value > 0
      and model_runner is not None
      and data_pipeline_config is None
      and not _USE_MSA_SERVER.value
  ):
    # Fast-inference patch: featurise in worker processes ahead of the GPU. Only for inference-only runs.
    prefetcher = FeaturisationPrefetcher(
        num_workers=_FEATURISATION_WORKERS.value,
        prefetch=_FEATURISATION_PREFETCH.value,
    )

    def requested_ahead(inputs):
      ahead = collections.deque()
      try:
        for fi in inputs:
          if _NUM_SEEDS.value is not None:
            fi = fi.with_multiple_seeds(_NUM_SEEDS.value)
          for seed_idx, seed in enumerate(fi.rng_seeds):
            prefetcher.enqueue(
                (fi.name, seed_idx),
                fi,
                seed,
                buckets=buckets_for_inference,
                ref_max_modified_date=max_template_date,
                conformer_max_iterations=_CONFORMER_MAX_ITERATIONS.value,
                resolve_msa_overlaps=_RESOLVE_MSA_OVERLAPS.value,
                fix_standalone_glycans=_FIX_STANDALONE_GLYCANS.value,
            )
          ahead.append(fi)
          if len(ahead) > _FEATURISATION_PREFETCH.value:
            yield ahead.popleft()
      except Exception:
        yield from ahead  # Still fold the inputs that loaded before the one that failed.
        raise
      yield from ahead

    fold_inputs = requested_ahead(fold_inputs)
    print(
        f'Featurisation prefetch enabled: {_FEATURISATION_WORKERS.value} worker'
        f' process(es), {_FEATURISATION_PREFETCH.value} item(s) ahead.'
    )

  writer = None
  if _OUTPUT_WRITER.value and model_runner is not None:
    writer = OutputWriter()
    print(
        'Output writer enabled: result extraction and output writing run on'
        ' one writer thread behind the next fold job.'
    )

  num_fold_inputs = 0
  folders = set()
  for fold_input in fold_inputs:
    # Output directories for repeated names get a timestamp in whole seconds, so wait to avoid reusing one.
    if fold_input.sanitised_name() in folders:
      time.sleep(1)
    folders.add(fold_input.sanitised_name())
    if _NUM_SEEDS.value is not None and prefetcher is None:
      print(f'Expanding fold job {fold_input.name} to {_NUM_SEEDS.value} seeds')
      fold_input = fold_input.with_multiple_seeds(_NUM_SEEDS.value)
    if _USE_MSA_SERVER.value:
      from alphafold3.data import msa_server as _msa_server
      fold_input = _msa_server.fill_missing_msas(
          fold_input,
          host_url=_MSA_SERVER_URL.value,
          user_agent=_MSA_SERVER_USER_AGENT.value,
      )
    process_fold_input(
        fold_input=fold_input,
        data_pipeline_config=data_pipeline_config,
        model_runner=model_runner,
        output_dir=_OUTPUT_DIR.value / fold_input.sanitised_name(),
        buckets=buckets_for_inference,
        ref_max_modified_date=max_template_date,
        conformer_max_iterations=_CONFORMER_MAX_ITERATIONS.value,
        resolve_msa_overlaps=_RESOLVE_MSA_OVERLAPS.value,
        fix_standalone_glycans=_FIX_STANDALONE_GLYCANS.value,
        force_output_dir=_FORCE_OUTPUT_DIR.value,
        compress_large_output_files=_COMPRESS_LARGE_OUTPUT_FILES.value,
        save_terms_of_use=_SAVE_TERMS_OF_USE.value,
        prefetcher=prefetcher,
        writer=writer,
    )
    num_fold_inputs += 1

  if writer is not None:
    writer.shutdown()  # Write every pending job before reporting done.
  if prefetcher is not None:
    prefetcher.shutdown()
  print(f'Done running {num_fold_inputs} fold jobs.')


def run():
  flags.mark_flags_as_required(['output_dir'])
  app.run(main)


if __name__ == '__main__':
  run()
