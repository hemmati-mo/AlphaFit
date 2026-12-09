# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/
#
# To request access to the AlphaFold 3 model parameters, follow the process set
# out at https://github.com/google-deepmind/alphafold3. You may only use these
# if received directly from Google. Use is subject to terms of use available at
# https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md

"""AlphaFold 3 structure prediction script.

AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/

To request access to the AlphaFold 3 model parameters, follow the process set
out at https://github.com/google-deepmind/alphafold3. You may only use these
if received directly from Google. Use is subject to terms of use available at
https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md
"""

from collections.abc import Callable, Sequence
import csv
import dataclasses
import datetime
import functools
import json
import multiprocessing
import os
import pathlib
import shutil
import string
import textwrap
import time
import typing
from typing import overload

from absl import app
from absl import flags
from alphafold3.common import folding_input
from alphafold3.common import resources
from alphafold3.constants import chemical_components
import alphafold3.cpp
from alphafold3.data import featurisation
from alphafold3.data import pipeline
from alphafold3.jax.attention import attention
from alphafold3.model import features
from alphafold3.model import model
from alphafold3.model import params
from alphafold3.model import post_processing
from alphafold3.model.components import utils
import haiku as hk
import jax
from jax import numpy as jnp
import numpy as np


_HOME_DIR = pathlib.Path(os.environ.get('HOME'))
_DEFAULT_MODEL_DIR = _HOME_DIR / 'models'
_DEFAULT_DB_DIR = _HOME_DIR / 'public_databases'


# Input and output paths.
_JSON_PATH = flags.DEFINE_string(
    'json_path',
    None,
    'Path to the input JSON file.',
)
_INPUT_DIR = flags.DEFINE_string(
    'input_dir',
    None,
    'Path to the directory containing input JSON files.',
)
_OUTPUT_DIR = flags.DEFINE_string(
    'output_dir',
    None,
    'Path to a directory where the results will be saved.',
)
MODEL_DIR = flags.DEFINE_string(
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
_MGNIFY_DATABASE_PATH = flags.DEFINE_string(
    'mgnify_database_path',
    '${DB_DIR}/mgy_clusters_2022_05.fa',
    'Mgnify database path, used for protein MSA search.',
)
_UNIPROT_CLUSTER_ANNOT_DATABASE_PATH = flags.DEFINE_string(
    'uniprot_cluster_annot_database_path',
    '${DB_DIR}/uniprot_all_2021_04.fa',
    'UniProt database path, used for protein paired MSA search.',
)
_UNIREF90_DATABASE_PATH = flags.DEFINE_string(
    'uniref90_database_path',
    '${DB_DIR}/uniref90_2022_05.fa',
    'UniRef90 database path, used for MSA search. The MSA obtained by '
    'searching it is used to construct the profile for template search.',
)
_NTRNA_DATABASE_PATH = flags.DEFINE_string(
    'ntrna_database_path',
    '${DB_DIR}/nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta',
    'NT-RNA database path, used for RNA MSA search.',
)
_RFAM_DATABASE_PATH = flags.DEFINE_string(
    'rfam_database_path',
    '${DB_DIR}/rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta',
    'Rfam database path, used for RNA MSA search.',
)
_RNA_CENTRAL_DATABASE_PATH = flags.DEFINE_string(
    'rna_central_database_path',
    '${DB_DIR}/rnacentral_active_seq_id_90_cov_80_linclust.fasta',
    'RNAcentral database path, used for RNA MSA search.',
)
_PDB_DATABASE_PATH = flags.DEFINE_string(
    'pdb_database_path',
    '${DB_DIR}/mmcif_files',
    'PDB database directory with mmCIF files path, used for template search.',
)
_SEQRES_DATABASE_PATH = flags.DEFINE_string(
    'seqres_database_path',
    '${DB_DIR}/pdb_seqres_2022_09_28.fasta',
    'PDB sequence database path, used for template search.',
)

# Number of CPUs to use for MSA tools.
_JACKHMMER_N_CPU = flags.DEFINE_integer(
    'jackhmmer_n_cpu',
    min(multiprocessing.cpu_count(), 8),
    'Number of CPUs to use for Jackhmmer. Default to min(cpu_count, 8). Going'
    ' beyond 8 CPUs provides very little additional speedup.',
)
_NHMMER_N_CPU = flags.DEFINE_integer(
    'nhmmer_n_cpu',
    min(multiprocessing.cpu_count(), 8),
    'Number of CPUs to use for Nhmmer. Default to min(cpu_count, 8). Going'
    ' beyond 8 CPUs provides very little additional speedup.',
)

# Template search configuration.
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
)

# JAX inference performance tuning.
_JAX_COMPILATION_CACHE_DIR = flags.DEFINE_string(
    'jax_compilation_cache_dir',
    None,
    'Path to a directory for the JAX compilation cache.',
)
_GPU_DEVICE = flags.DEFINE_integer(
    'gpu_device',
    0,
    'Optional override for the GPU device to use for inference. Defaults to the'
    ' 1st GPU on the system. Useful on multi-GPU systems to pin each run to a'
    ' specific GPU.',
)
_BUCKETS = flags.DEFINE_list(
    'buckets',
    # pyformat: disable
    ['256', '512', '768', '1024', '1280', '1536', '2048', '2560', '3072',
     '3584', '4096', '4608', '5120'],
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
_FORCE_OUTPUT_DIR = flags.DEFINE_bool(
    'force_output_dir',
    False,
    'Whether to force the output directory to be used even if it already exists'
    ' and is non-empty. Useful to set this to True to run the data pipeline and'
    ' the inference separately, but use the same output directory.',
)


def make_model_config(
    *,
    flash_attention_implementation: attention.Implementation = 'triton',
    num_diffusion_samples: int = 5,
    num_recycles: int = 10,
    return_embeddings: bool = False,
    return_distogram: bool = False,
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
  # AlphaFit: opt-in config overrides via env (no effect when unset).
  shard_spec = os.environ.get('LPAF_PAIR_TRANSITION_SHARD_SPEC')
  if shard_spec:
    config.global_config.pair_transition_shard_spec = tuple(
        tuple(x) for x in json.loads(shard_spec)
    )
  attn_chunk = os.environ.get('LPAF_PAIR_ATTENTION_CHUNK_SIZE')
  if attn_chunk:
    config.global_config.pair_attention_chunk_size = tuple(
        tuple(x) for x in json.loads(attn_chunk)
    )
  print(
      'LPAF global_config:'
      f' pair_transition_shard_spec={config.global_config.pair_transition_shard_spec}'
      f' pair_attention_chunk_size={config.global_config.pair_attention_chunk_size}'
      f' flash={config.global_config.flash_attention_implementation}'
      f' bfloat16={config.global_config.bfloat16}',
      flush=True,
  )
  try:
    from alphafold3.model import lpaf  # pylint: disable=g-import-not-at-top
    print(f'LPAF flags: {lpaf.summary()}', flush=True)
  except ImportError:
    print('LPAF flags: stock tree (no lpaf module)', flush=True)
  return config


class ModelRunner:
  """Helper class to run structure prediction stages."""

  def __init__(
      self,
      config: model.Model.Config,
      device: jax.Device,
      model_dir: pathlib.Path,
  ):
    self._model_config = config
    self._device = device
    self._model_dir = model_dir

  @functools.cached_property
  def model_params(self) -> hk.Params:
    """Loads model parameters from the model directory."""
    return params.get_model_haiku_params(model_dir=self._model_dir)

  @functools.cached_property
  def _model(
      self,
  ) -> Callable[[jnp.ndarray, features.BatchDict], model.ModelResult]:
    """Loads model parameters and returns a jitted model forward pass."""

    @hk.transform
    def forward_fn(batch):
      return model.Model(self._model_config)(batch)

    return functools.partial(
        jax.jit(forward_fn.apply, device=self._device), self.model_params
    )

  def _stage_fn(self, stage: str):
    """AlphaFit: jitted apply of one model stage (trunk/diffusion/heads)."""
    cfg = self._model_config
    if stage == 'trunk':
      fn = hk.transform(lambda b: model.Model(cfg)(b, stage='trunk'))
    elif stage in ('diffusion', 'diffusion_pre'):
      fn = hk.transform(
          lambda b, e: model.Model(cfg)(b, stage=stage, stage_inputs=e)
      )
    elif stage == 'heads':
      fn = hk.transform(
          lambda b, e, smp: model.Model(cfg)(
              b, stage='heads', stage_inputs=(e, smp)
          )
      )
    else:
      raise ValueError(stage)
    return fn.apply

  def _run_trunk_executor(self, batch, rng_key, compile_only):
    """AlphaFit: trunk stage via the op-level executor (LPAF_EXECUTOR=1).

    LPAF_EXEC_COMPARE=1 also runs the single-program trunk stage and compares
    the trunk outputs and the diffusion key bit for bit (validation only).
    """
    from alphafold3.model import lpaf_executor  # pylint: disable=g-import-not-at-top

    ex = lpaf_executor.TrunkExecutor(
        self._model_config, self.model_params, self._device,
        compile_only=compile_only,
    )
    t0 = time.time()
    embeddings, diffusion_key = ex.run(batch, rng_key)
    if not compile_only:
      jax.block_until_ready(embeddings)
      print(f'LPAF stage trunk execute took {time.time() - t0:.2f} seconds.'
            ' (executor)', flush=True)
    if os.environ.get('LPAF_EXEC_COMPARE') and not compile_only:
      host = jax.device_get((embeddings, diffusion_key))
      ref_fn = jax.jit(self._stage_fn('trunk'), device=self._device)
      ref_emb, ref_key = jax.device_get(ref_fn(self.model_params, rng_key, batch))
      for k in ('pair', 'single', 'target_feat'):
        a = np.asarray(ref_emb[k], np.float32)
        b = np.asarray(host[0][k], np.float32)
        print(f'LPAF exec compare {k}: bit-identical='
              f'{np.mean(a == b) * 100:.4f}% max|d|={np.abs(a - b).max():.3e}'
              f' dtype ref={ref_emb[k].dtype} exec={host[0][k].dtype}',
              flush=True)
      same_key = bool(np.array_equal(np.asarray(ref_key), np.asarray(host[1])))
      print(f'LPAF exec compare diffusion_key equal={same_key}', flush=True)
      if not same_key:
        keys = hk.transform(
            lambda: [hk.next_rng_key() for _ in range(400)]).apply({}, rng_key)
        hits = [i for i, k in enumerate(keys)
                if np.array_equal(np.asarray(k), np.asarray(ref_key))]
        print(f'LPAF exec compare: stock diffusion key = pop index {hits}',
              flush=True)
      bad = not same_key or any(
          not np.array_equal(np.asarray(ref_emb[k]), np.asarray(host[0][k]))
          for k in ('pair', 'single', 'target_feat'))
      del ref_emb
      if bad and os.environ.get('LPAF_EXEC_COMPARE_STRICT'):
        raise RuntimeError('LPAF executor trunk differs from single program')
    return embeddings, diffusion_key

  def _run_heads_executor(self, batch, rng_key, embeddings, host_pair,
                          samples, compile_only):
    """AlphaFit: heads stage via the op-level executor."""
    from alphafold3.model import lpaf_executor  # pylint: disable=g-import-not-at-top

    ex = lpaf_executor.HeadsExecutor(
        self._model_config, self.model_params, self._device,
        compile_only=compile_only,
    )
    t0 = time.time()
    out = ex.run(batch, embeddings, host_pair, samples)
    if compile_only:
      return out
    jax.block_until_ready(out)
    print(f'LPAF stage heads execute took {time.time() - t0:.2f} seconds.'
          ' (executor)', flush=True)
    if os.environ.get('LPAF_EXEC_COMPARE'):
      host = jax.device_get(out)
      ref_fn = jax.jit(self._stage_fn('heads'), device=self._device)
      emb = dict(embeddings, pair=jax.device_put(host_pair, self._device))
      ref = jax.device_get(ref_fn(self.model_params, rng_key, batch, emb,
                                  samples))
      del emb
      flat_ref = jax.tree_util.tree_flatten_with_path(ref)[0]
      flat_out = dict(jax.tree_util.tree_flatten_with_path(host)[0])
      n_same = 0
      for path, a in flat_ref:
        b = flat_out.get(path)
        if b is None:
          print(f'LPAF exec compare heads MISSING {path}', flush=True)
          continue
        a = np.asarray(a)
        b = np.asarray(b)
        if a.shape == b.shape and np.array_equal(a, b):
          n_same += 1
        else:
          d = (np.abs(a.astype(np.float64) - b.astype(np.float64)).max()
               if a.shape == b.shape else 'shape')
          print(f'LPAF exec compare heads DIFF {jax.tree_util.keystr(path)}'
                f' max|d|={d}', flush=True)
      print(f'LPAF exec compare heads: {n_same}/{len(flat_ref)} outputs'
            ' bit-identical', flush=True)
    return out

  def _run_auto(self, batch, rng_key):
    """AlphaFit LPAF_AUTO=1: pick the execution plan from the free memory.

    1. The unchanged stock program, if its XLA memory analysis fits the
       device budget (identical program and results to stock AF3).
    2. Otherwise the patched staged path (op-level executor), each program
       compiled at the lowest blocking level that fits (lpaf_plan).
    LPAF_AUTO_PREFER=patched skips step 1.
    """
    from alphafold3.model import lpaf  # pylint: disable=g-import-not-at-top
    from alphafold3.model import lpaf_plan  # pylint: disable=g-import-not-at-top
    gib = 2**30
    compile_only = bool(os.environ.get('LPAF_COMPILE_ONLY'))
    budget = lpaf_plan.Budget(self._device)
    lpaf_plan.BUDGET = budget
    n = int(batch['token_index'].shape[-1])
    # The stock program needs well over this many bytes per token pair
    # (measured 3.3-6.5 kB); skip its compile when it clearly cannot fit.
    coef = float(os.environ.get('LPAF_AUTO_STOCK_MIN_BYTES', 2500))
    prefer = os.environ.get('LPAF_AUTO_PREFER', 'stock').strip()
    if prefer == 'stock' and coef * n * n <= budget.bytes:
      lpaf.apply_preset('stock')
      jax.clear_caches()
      t0 = time.time()
      compiled = self._model.func.lower(
          self.model_params, rng_key, batch).compile()
      temp, _, out_b, alias = lpaf_plan.program_bytes(compiled)
      need = lpaf_plan.live_bytes(self._device) + temp + out_b - alias
      fits = need <= budget.bytes
      print(f'LPAF auto: {n} tokens; stock program needs {need / gib:.2f} GiB'
            f' of {budget.bytes / gib:.2f} GiB -> '
            f'{"stock" if fits else "patched"}'
            f' (compile {time.time() - t0:.1f} s)', flush=True)
      if fits:
        ma = compiled.memory_analysis()
        print('LPAF memory_analysis:'
              f' temp_size_in_bytes={ma.temp_size_in_bytes}'
              f' argument_size_in_bytes={ma.argument_size_in_bytes}'
              f' output_size_in_bytes={ma.output_size_in_bytes}'
              f' alias_size_in_bytes={ma.alias_size_in_bytes}', flush=True)
        if compile_only:
          print('LPAF compile-only mode: exiting before execution.',
                flush=True)
          raise SystemExit(0)
        t0 = time.time()
        result = compiled(self.model_params, rng_key, batch)
        jax.block_until_ready(result)
        print(f'LPAF execute took {time.time() - t0:.2f} seconds. (auto:'
              ' stock)', flush=True)
        return result
      del compiled
    else:
      print(f'LPAF auto: {n} tokens; stock program skipped (prefer={prefer},'
            f' estimate >= {coef * n * n / gib:.2f} GiB of'
            f' {budget.bytes / gib:.2f} GiB)', flush=True)
    lpaf.apply_preset('patched')
    jax.clear_caches()
    print(f'LPAF auto: patched plan; flags: {lpaf.summary()}', flush=True)
    return self._run_staged(batch, rng_key, split=True, executor='auto')

  def _run_staged(self, batch, rng_key, split=None, executor=None):
    """AlphaFit: run trunk, diffusion and heads as separate XLA programs.

    Each program gets its own temporary buffer, released before the next one
    runs; only the trunk embeddings and the samples are passed between them.
    All stages use the same rng, consuming keys in the stock order.

    split: diffusion split into pair-conditioning precompute and sampling, the
      trunk pair waiting in host memory during sampling (default: env
      LPAF_STAGED=2).
    executor: True = op-level executor for trunk / streamed precompute /
      heads; False = one program per stage; 'auto' = per stage, the single
      program if it fits the device budget at a low blocking level, else the
      executor variant (default: env LPAF_EXECUTOR).
    """
    from alphafold3.model import lpaf_plan  # pylint: disable=g-import-not-at-top
    compile_only = bool(os.environ.get('LPAF_COMPILE_ONLY'))
    if split is None:
      split = os.environ.get('LPAF_STAGED', '').strip() == '2'
    if executor is None:
      executor = bool(os.environ.get('LPAF_EXECUTOR'))
    stages = (('trunk', 'diffusion_pre', 'diffusion', 'heads') if split
              else ('trunk', 'diffusion', 'heads'))
    params = self.model_params
    n = int(batch['token_index'].shape[-1])
    gib = 2**30

    def compile_stage(stage, extra, max_level=None, must_fit=False):
      """(compiled, level) of a single-program stage; None if must_fit and it
      does not fit the budget."""
      t0 = time.time()
      compiled, level = lpaf_plan.compile_fit(
          f'stage {stage}',
          lambda: jax.jit(self._stage_fn(stage), device=self._device).lower(
              params, rng_key, batch, *extra).compile(),
          extra, max_level=max_level)
      ma = compiled.memory_analysis()
      print(
          f'LPAF stage {stage} compile took {time.time() - t0:.2f} seconds;'
          f' memory_analysis: temp_size_in_bytes={ma.temp_size_in_bytes}'
          f' argument_size_in_bytes={ma.argument_size_in_bytes}'
          f' output_size_in_bytes={ma.output_size_in_bytes}'
          f' alias_size_in_bytes={ma.alias_size_in_bytes} level={level}'
          f'{"" if lpaf_plan.LAST_FITS else " (does not fit)"}',
          flush=True,
      )
      if must_fit and not lpaf_plan.LAST_FITS:
        return None
      return compiled, level

    def run_stage(stage, compiled, extra):
      if compile_only:
        return jax.eval_shape(self._stage_fn(stage), params, rng_key, batch,
                              *extra)
      t0 = time.time()
      out = compiled(params, rng_key, batch, *extra)
      jax.block_until_ready(out)
      print(f'LPAF stage {stage} execute took {time.time() - t0:.2f} seconds.',
            flush=True)
      return out

    def single_first(stage, extra, min_bytes_per_pair):
      """'auto': the single program if it fits at level <= 1, else None. A
      cheap lower bound skips the compile when it clearly cannot fit."""
      budget = lpaf_plan.BUDGET
      if budget is not None and min_bytes_per_pair * n * n > budget.bytes:
        print(f'LPAF auto: {stage} single program skipped (needs >='
              f' {min_bytes_per_pair * n * n / gib:.2f} GiB)', flush=True)
        return None
      return compile_stage(stage, extra, max_level=1, must_fit=True)

    # Per-stage switches (fast mode): each stage is compiled with its own
    # options (lpaf.apply_stage); a stage switched off (LPAF_STOCK_STAGES)
    # runs AF3's original code as one program at the original settings.
    from alphafold3.model import lpaf  # pylint: disable=g-import-not-at-top
    per_stage = lpaf.AUTO

    def fit(stage):
      return (not per_stage) or lpaf.stage_fit(stage)

    def use(stage):
      if per_stage:
        lpaf.apply_stage(stage)
        jax.clear_caches()
        print(f'LPAF stage {stage}: '
              f'{"AlphaFit" if fit(stage) else "original AF3 code"}; '
              f'flags: {lpaf.summary()}', flush=True)

    def levels(stage):
      return None if fit(stage) else 0   # a stage switched off: no level search

    def as_dtype(x, dtype):
      if x.dtype == dtype:
        return x
      if isinstance(x, jax.ShapeDtypeStruct):
        return jax.ShapeDtypeStruct(x.shape, dtype)
      if isinstance(x, np.ndarray):
        return x.astype(dtype)
      y = x.astype(dtype)
      x.delete()
      return y

    def pair_for(emb, stage):
      """The pair in the dtype `stage` expects: bfloat16 for AlphaFit code,
      float32 for AF3's original code. Exact both ways (bfloat16 values)."""
      if not per_stage:
        return emb
      want = jnp.bfloat16 if fit(stage) else jnp.float32
      return dict(emb, pair=as_dtype(emb['pair'], want))

    # ---------------------------------------------------------------- trunk
    use('trunk')
    got = None
    if executor == 'auto' and fit('trunk'):
      got = single_first('trunk', (), 1024)
    if got is not None or executor is False or not fit('trunk'):
      compiled, _ = got or compile_stage('trunk', (), max_level=levels('trunk'))
      embeddings, diffusion_key = run_stage('trunk', compiled, ())
      del compiled
    else:
      embeddings, diffusion_key = self._run_trunk_executor(
          batch, rng_key, compile_only)

    def run_heads(no_pair, host_pair, samples):
      """Heads stage from a host-resident pair (single program or executor)."""
      use('heads')
      if per_stage and not fit('heads'):
        host_pair = as_dtype(host_pair, np.float32)
      pair_spec = jax.ShapeDtypeStruct(host_pair.shape, host_pair.dtype)
      got = None
      if executor == 'auto' and fit('heads'):
        got = single_first('heads', (dict(no_pair, pair=pair_spec), samples), 0)
      if got is not None or executor is False or not fit('heads'):
        if compile_only:
          emb = dict(no_pair, pair=pair_spec)
        else:
          emb = dict(no_pair, pair=jax.device_put(host_pair, self._device))
          del host_pair
        compiled, _ = got or compile_stage('heads', (emb, samples),
                                           max_level=levels('heads'))
        return run_stage('heads', compiled, (emb, samples))
      return self._run_heads_executor(
          batch, rng_key, no_pair, host_pair, samples, compile_only)

    if not split or not fit('cond'):
      # Conditioning computed inside the diffusion stage (AF3's order); the
      # trunk pair stays on the device through sampling.
      use('diffusion')
      embeddings = pair_for(embeddings, 'diffusion')
      extra = ((embeddings, diffusion_key),)
      compiled, _ = compile_stage('diffusion', extra,
                                  max_level=levels('diffusion'))
      samples = run_stage('diffusion', compiled, extra)
      del compiled, extra
      if per_stage and fit('heads') and executor == 'auto':
        host = (embeddings['pair'] if compile_only
                else jax.device_get(embeddings['pair']))
        if not compile_only:
          embeddings['pair'].delete()
        out = run_heads({k: v for k, v in embeddings.items() if k != 'pair'},
                        host, samples)
      else:
        use('heads')
        embeddings = pair_for(embeddings, 'heads')
        extra = (embeddings, samples)
        compiled, _ = compile_stage('heads', extra, max_level=levels('heads'))
        out = run_stage('heads', compiled, extra)
      if compile_only:
        print('LPAF compile-only mode: exiting before execution.', flush=True)
        raise SystemExit(0)
      return out

    # -------------------------------------------- diffusion pair precompute
    use('diffusion_pre')
    embeddings = pair_for(embeddings, 'diffusion_pre')

    def park_pair():
      """The trunk pair waits in host memory (exact copy) until the heads."""
      if compile_only:
        return embeddings['pair']
      host = jax.device_get(embeddings['pair'])
      embeddings['pair'].delete()
      return host

    no_pair = {k: v for k, v in embeddings.items() if k != 'pair'}
    got = None
    if executor == 'auto':
      got = single_first('diffusion_pre', (embeddings,), 640)
    if got is not None or executor is False:
      compiled, _ = got or compile_stage('diffusion_pre', (embeddings,))
      pair_pre = run_stage('diffusion_pre', compiled, (embeddings,))
      host_pair = park_pair()
    else:
      from alphafold3.model import lpaf_executor  # pylint: disable=g-import-not-at-top
      t0 = time.time()
      host_pair = park_pair()
      pair_pre = lpaf_executor.diffusion_pre_streamed(
          self._model_config, params, self._device, batch, host_pair,
          compile_only)
      pair_pre = lpaf_executor.diffusion_pre_atom(
          self._model_config, params, self._device, batch, no_pair,
          pair_pre, compile_only)
      if not compile_only:
        jax.block_until_ready(pair_pre)
        print(f'LPAF stage diffusion_pre execute took {time.time() - t0:.2f}'
              ' seconds. (executor, streamed)', flush=True)

    # ------------------------------------------------------------ diffusion
    use('diffusion')
    extra = ((no_pair, diffusion_key, pair_pre),)
    compiled, _ = compile_stage('diffusion', extra,
                                max_level=levels('diffusion'))
    samples = run_stage('diffusion', compiled, extra)
    del pair_pre, extra, compiled

    # ---------------------------------------------------------------- heads
    out = run_heads(no_pair, host_pair, samples)
    if compile_only:
      print('LPAF compile-only mode: exiting before execution.', flush=True)
      raise SystemExit(0)
    return out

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

    from alphafold3.model import lpaf  # pylint: disable=g-import-not-at-top
    if lpaf.AUTO:
      result = self._run_auto(featurised_example, rng_key)
    elif lpaf.MODE == 'manual' and os.environ.get('LPAF_STAGED'):
      result = self._run_staged(featurised_example, rng_key)
    elif os.environ.get('LPAF_AOT_COMPILE'):
      # AlphaFit: time compilation separately from execution (same program).
      jitted = self._model.func
      t0 = time.time()
      compiled = jitted.lower(
          self.model_params, rng_key, featurised_example
      ).compile()
      print(f'LPAF compile took {time.time() - t0:.2f} seconds.', flush=True)
      try:
        ma = compiled.memory_analysis()
        print(
            'LPAF memory_analysis:'
            f' temp_size_in_bytes={ma.temp_size_in_bytes}'
            f' argument_size_in_bytes={ma.argument_size_in_bytes}'
            f' output_size_in_bytes={ma.output_size_in_bytes}'
            f' alias_size_in_bytes={ma.alias_size_in_bytes}'
            f' generated_code_size_in_bytes={ma.generated_code_size_in_bytes}',
            flush=True,
        )
      except Exception as e:  # pylint: disable=broad-except
        print(f'LPAF memory_analysis unavailable: {e}', flush=True)
      if os.environ.get('LPAF_COMPILE_ONLY'):
        print('LPAF compile-only mode: exiting before execution.', flush=True)
        raise SystemExit(0)
      t0 = time.time()
      result = compiled(self.model_params, rng_key, featurised_example)
      jax.block_until_ready(result)
      print(f'LPAF execute took {time.time() - t0:.2f} seconds.', flush=True)
    else:
      result = self._model(rng_key, featurised_example)
    try:
      stats = self._device.memory_stats() or {}
      print(
          'LPAF device_memory_stats:'
          f" peak_bytes_in_use={stats.get('peak_bytes_in_use', 'NA')}"
          f" bytes_limit={stats.get('bytes_limit', 'NA')}"
          f" largest_alloc_size={stats.get('largest_alloc_size', 'NA')}",
          flush=True,
      )
    except Exception as e:  # pylint: disable=broad-except
      print(f'LPAF device_memory_stats unavailable: {e}', flush=True)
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


def predict_structure(
    fold_input: folding_input.Input,
    model_runner: ModelRunner,
    buckets: Sequence[int] | None = None,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
) -> Sequence[ResultsForSeed]:
  """Runs the full inference pipeline to predict structures for each seed."""

  print(f'Featurising data with {len(fold_input.rng_seeds)} seed(s)...')
  featurisation_start_time = time.time()
  ccd = chemical_components.cached_ccd(user_ccd=fold_input.user_ccd)
  featurised_examples = featurisation.featurise_input(
      fold_input=fold_input,
      buckets=buckets,
      ccd=ccd,
      verbose=True,
      ref_max_modified_date=ref_max_modified_date,
      conformer_max_iterations=conformer_max_iterations,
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
    print(f'Extracting inference results with seed {seed}...')
    extract_structures = time.time()
    inference_results = model_runner.extract_inference_results(
        batch=example, result=result, target_name=fold_input.name
    )
    num_tokens = len(inference_results[0].metadata['token_chain_ids'])
    embeddings = model_runner.extract_embeddings(
        result=result, num_tokens=num_tokens
    )
    distogram = model_runner.extract_distogram(
        result=result, num_tokens=num_tokens
    )
    print(
        f'Extracting {len(inference_results)} inference samples with'
        f' seed {seed} took {time.time() - extract_structures:.2f} seconds.'
    )

    all_inference_results.append(
        ResultsForSeed(
            seed=seed,
            inference_results=inference_results,
            full_fold_input=fold_input,
            embeddings=embeddings,
            distogram=distogram,
        )
    )
  print(
      'Running model inference and extracting output structures with'
      f' {len(fold_input.rng_seeds)} seed(s) took'
      f' {time.time() - all_inference_start_time:.2f} seconds.'
  )
  return all_inference_results


def write_fold_input_json(
    fold_input: folding_input.Input,
    output_dir: os.PathLike[str] | str,
) -> None:
  """Writes the input JSON to the output directory."""
  os.makedirs(output_dir, exist_ok=True)
  path = os.path.join(output_dir, f'{fold_input.sanitised_name()}_data.json')
  print(f'Writing model input JSON to {path}')
  with open(path, 'wt') as f:
    f.write(fold_input.to_json())


def write_outputs(
    all_inference_results: Sequence[ResultsForSeed],
    output_dir: os.PathLike[str] | str,
    job_name: str,
) -> None:
  """Writes outputs to the specified output directory."""
  ranking_scores = []
  max_ranking_score = None
  max_ranking_result = None

  output_terms = (
      pathlib.Path(alphafold3.cpp.__file__).parent / 'OUTPUT_TERMS_OF_USE.md'
  ).read_text()

  os.makedirs(output_dir, exist_ok=True)
  for results_for_seed in all_inference_results:
    seed = results_for_seed.seed
    for sample_idx, result in enumerate(results_for_seed.inference_results):
      sample_dir = os.path.join(output_dir, f'seed-{seed}_sample-{sample_idx}')
      os.makedirs(sample_dir, exist_ok=True)
      post_processing.write_output(
          inference_result=result,
          output_dir=sample_dir,
          name=f'{job_name}_seed-{seed}_sample-{sample_idx}',
      )
      ranking_score = float(result.metadata['ranking_score'])
      ranking_scores.append((seed, sample_idx, ranking_score))
      if max_ranking_score is None or ranking_score > max_ranking_score:
        max_ranking_score = ranking_score
        max_ranking_result = result

    if embeddings := results_for_seed.embeddings:
      embeddings_dir = os.path.join(output_dir, f'seed-{seed}_embeddings')
      os.makedirs(embeddings_dir, exist_ok=True)
      post_processing.write_embeddings(
          embeddings=embeddings,
          output_dir=embeddings_dir,
          name=f'{job_name}_seed-{seed}',
      )

    if (distogram := results_for_seed.distogram) is not None:
      distogram_dir = os.path.join(output_dir, f'seed-{seed}_distogram')
      os.makedirs(distogram_dir, exist_ok=True)
      distogram_path = os.path.join(
          distogram_dir, f'{job_name}_seed-{seed}_distogram.npz'
      )
      with open(distogram_path, 'wb') as f:
        np.savez_compressed(f, distogram=distogram.astype(np.float16))

  if max_ranking_result is not None:  # True iff ranking_scores non-empty.
    post_processing.write_output(
        inference_result=max_ranking_result,
        output_dir=output_dir,
        # The output terms of use are the same for all seeds/samples.
        terms_of_use=output_terms,
        name=job_name,
    )
    # Save csv of ranking scores with seeds and sample indices, to allow easier
    # comparison of ranking scores across different runs.
    with open(
        os.path.join(output_dir, f'{job_name}_ranking_scores.csv'), 'wt'
    ) as f:
      writer = csv.writer(f)
      writer.writerow(['seed', 'sample', 'ranking_score'])
      writer.writerows(ranking_scores)


def replace_db_dir(path_with_db_dir: str, db_dirs: Sequence[str]) -> str:
  """Replaces the DB_DIR placeholder in a path with the given DB_DIR."""
  template = string.Template(path_with_db_dir)
  if 'DB_DIR' in template.get_identifiers():
    for db_dir in db_dirs:
      path = template.substitute(DB_DIR=db_dir)
      if os.path.exists(path):
        return path
    raise FileNotFoundError(
        f'{path_with_db_dir} with ${{DB_DIR}} not found in any of {db_dirs}.'
    )
  if not os.path.exists(path_with_db_dir):
    raise FileNotFoundError(f'{path_with_db_dir} does not exist.')
  return path_with_db_dir


@overload
def process_fold_input(
    fold_input: folding_input.Input,
    data_pipeline_config: pipeline.DataPipelineConfig | None,
    model_runner: None,
    output_dir: os.PathLike[str] | str,
    buckets: Sequence[int] | None = None,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    force_output_dir: bool = False,
) -> folding_input.Input:
  ...


@overload
def process_fold_input(
    fold_input: folding_input.Input,
    data_pipeline_config: pipeline.DataPipelineConfig | None,
    model_runner: ModelRunner,
    output_dir: os.PathLike[str] | str,
    buckets: Sequence[int] | None = None,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    force_output_dir: bool = False,
) -> Sequence[ResultsForSeed]:
  ...


def process_fold_input(
    fold_input: folding_input.Input,
    data_pipeline_config: pipeline.DataPipelineConfig | None,
    model_runner: ModelRunner | None,
    output_dir: os.PathLike[str] | str,
    buckets: Sequence[int] | None = None,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    force_output_dir: bool = False,
) -> folding_input.Input | Sequence[ResultsForSeed]:
  """Runs data pipeline and/or inference on a single fold input.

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
    force_output_dir: If True, do not create a new output directory even if the
      existing one is non-empty. Instead use the existing output directory and
      potentially overwrite existing files. If False, create a new timestamped
      output directory instead if the existing one is non-empty.

  Returns:
    The processed fold input, or the inference results for each seed.

  Raises:
    ValueError: If the fold input has no chains.
  """
  print(f'\nRunning fold job {fold_input.name}...')

  if not fold_input.chains:
    raise ValueError('Fold input has no chains.')

  if (
      not force_output_dir
      and os.path.exists(output_dir)
      and os.listdir(output_dir)
  ):
    new_output_dir = (
        f'{output_dir}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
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
    )
    print(f'Writing outputs with {len(fold_input.rng_seeds)} seed(s)...')
    write_outputs(
        all_inference_results=all_inference_results,
        output_dir=output_dir,
        job_name=fold_input.sanitised_name(),
    )
    output = all_inference_results

  print(f'Fold job {fold_input.name} done, output written to {output_dir}\n')
  return output


def main(_):
  # AlphaFit run mode (see alphafold3/model/lpaf.py); must be set up before
  # the GPU backend starts. Explicit environment settings win.
  from alphafold3.model import lpaf  # pylint: disable=g-import-not-at-top
  from alphafold3.model import lpaf_plan  # pylint: disable=g-import-not-at-top
  print(f'LPAF mode: {lpaf.MODE}', flush=True)
  if lpaf.MODE == 'fast':
    # The planner measures free device memory and needs freed buffers
    # returned to the driver: no pool, no preallocation.
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    os.environ.setdefault('XLA_PYTHON_CLIENT_ALLOCATOR', 'platform')
  if _JAX_COMPILATION_CACHE_DIR.value is not None:
    jax.config.update(
        'jax_compilation_cache_dir', _JAX_COMPILATION_CACHE_DIR.value
    )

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
    fold_inputs = folding_input.load_fold_inputs_from_dir(
        pathlib.Path(_INPUT_DIR.value)
    )
  elif _JSON_PATH.value is not None:
    fold_inputs = folding_input.load_fold_inputs_from_path(
        pathlib.Path(_JSON_PATH.value)
    )
  else:
    raise AssertionError(
        'Exactly one of --json_path or --input_dir must be specified.'
    )

  # Make sure we can create the output directory before running anything.
  try:
    os.makedirs(_OUTPUT_DIR.value, exist_ok=True)
  except OSError as e:
    print(f'Failed to create output directory {_OUTPUT_DIR.value}: {e}')
    raise

  if _RUN_INFERENCE.value:
    # Fail early on incompatible devices, but only if we're running inference.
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
        required_flag = '--xla_disable_hlo_passes=custom-kernel-fusion-rewriter'
        if not xla_flags or required_flag not in xla_flags:
          raise ValueError(
              'For devices with GPU compute capability 7.x (see'
              ' https://developer.nvidia.com/cuda-gpus) the ENV XLA_FLAGS must'
              f' include "{required_flag}".'
          )
        if _FLASH_ATTENTION_IMPLEMENTATION.value != 'xla':
          raise ValueError(
              'For devices with GPU compute capability 7.x (see'
              ' https://developer.nvidia.com/cuda-gpus) the'
              ' --flash_attention_implementation must be set to "xla".'
          )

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

  max_template_date = datetime.date.fromisoformat(_MAX_TEMPLATE_DATE.value)
  if _RUN_DATA_PIPELINE.value:
    expand_path = lambda x: replace_db_dir(x, DB_DIR.value)
    data_pipeline_config = pipeline.DataPipelineConfig(
        jackhmmer_binary_path=_JACKHMMER_BINARY_PATH.value,
        nhmmer_binary_path=_NHMMER_BINARY_PATH.value,
        hmmalign_binary_path=_HMMALIGN_BINARY_PATH.value,
        hmmsearch_binary_path=_HMMSEARCH_BINARY_PATH.value,
        hmmbuild_binary_path=_HMMBUILD_BINARY_PATH.value,
        small_bfd_database_path=expand_path(_SMALL_BFD_DATABASE_PATH.value),
        mgnify_database_path=expand_path(_MGNIFY_DATABASE_PATH.value),
        uniprot_cluster_annot_database_path=expand_path(
            _UNIPROT_CLUSTER_ANNOT_DATABASE_PATH.value
        ),
        uniref90_database_path=expand_path(_UNIREF90_DATABASE_PATH.value),
        ntrna_database_path=expand_path(_NTRNA_DATABASE_PATH.value),
        rfam_database_path=expand_path(_RFAM_DATABASE_PATH.value),
        rna_central_database_path=expand_path(_RNA_CENTRAL_DATABASE_PATH.value),
        pdb_database_path=expand_path(_PDB_DATABASE_PATH.value),
        seqres_database_path=expand_path(_SEQRES_DATABASE_PATH.value),
        jackhmmer_n_cpu=_JACKHMMER_N_CPU.value,
        nhmmer_n_cpu=_NHMMER_N_CPU.value,
        max_template_date=max_template_date,
    )
  else:
    data_pipeline_config = None

  if _RUN_INFERENCE.value:
    devices = jax.local_devices(backend='gpu')
    print(
        f'Found local devices: {devices}, using device {_GPU_DEVICE.value}:'
        f' {devices[_GPU_DEVICE.value]}'
    )

    print('Building model from scratch...')
    model_runner = ModelRunner(
        config=make_model_config(
            flash_attention_implementation=typing.cast(
                attention.Implementation, _FLASH_ATTENTION_IMPLEMENTATION.value
            ),
            num_diffusion_samples=_NUM_DIFFUSION_SAMPLES.value,
            num_recycles=_NUM_RECYCLES.value,
            return_embeddings=_SAVE_EMBEDDINGS.value,
            return_distogram=_SAVE_DISTOGRAM.value,
        ),
        device=devices[_GPU_DEVICE.value],
        model_dir=pathlib.Path(MODEL_DIR.value),
    )
    # Check we can load the model parameters before launching anything.
    print('Checking that model parameters can be loaded...')
    _ = model_runner.model_params
  else:
    model_runner = None

  num_fold_inputs = 0
  for fold_input in fold_inputs:
    if _NUM_SEEDS.value is not None:
      print(f'Expanding fold job {fold_input.name} to {_NUM_SEEDS.value} seeds')
      fold_input = fold_input.with_multiple_seeds(_NUM_SEEDS.value)
    process_fold_input(
        fold_input=fold_input,
        data_pipeline_config=data_pipeline_config,
        model_runner=model_runner,
        output_dir=os.path.join(_OUTPUT_DIR.value, fold_input.sanitised_name()),
        buckets=tuple(int(bucket) for bucket in _BUCKETS.value),
        ref_max_modified_date=max_template_date,
        conformer_max_iterations=_CONFORMER_MAX_ITERATIONS.value,
        force_output_dir=_FORCE_OUTPUT_DIR.value,
    )
    num_fold_inputs += 1

  print(f'Done running {num_fold_inputs} fold jobs.')


if __name__ == '__main__':
  flags.mark_flags_as_required(['output_dir'])
  app.run(main)
