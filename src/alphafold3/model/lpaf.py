# AlphaFit: memory optimisations for long inputs.
#
# Default (LPAF_MODE=fast): run the unchanged AF3 program when it fits in GPU
# memory, otherwise the memory-adaptive path; see MODE below. Options are read
# from environment variables once, at import time (i.e. before tracing), so they
# are part of the compiled program.

"""Feature flags for AlphaFit memory optimisations."""

import os


def _flag(name: str) -> bool:
  return os.environ.get(name, '0').strip().lower() not in ('', '0', 'false', 'no')


def _int(name: str, default: int = 0) -> int:
  v = os.environ.get(name, '').strip()
  return int(v) if v else default


# P1a: keep the recycled / final trunk pair embedding in bfloat16 instead of
# float32. The trunk computes the pair in bf16, so the f32 copy only holds
# bf16-representable values; consumers cast back to f32 where stock used f32.
BF16_PAIR_CARRY = _flag('LPAF_BF16_PAIR_CARRY')

# P1b: compute the diffusion pair conditioning (and the per-pair tensors derived
# from it: transformer pair LayerNorm, atom-pair conditioning) ONCE before the
# denoising loop, in row chunks of this many tokens. 0 = stock behaviour.
DIFF_COND_CHUNK = _int('LPAF_DIFF_COND_CHUNK', 0)

# P1c: diffusion-transformer self-attention evaluated in query chunks of this
# many tokens (row-wise softmax is exact). 0 = stock (full [h, N, N] logits).
DIFF_ATTN_CHUNK = _int('LPAF_DIFF_ATTN_CHUNK', 0)


# P1f: triangle multiplication evaluated over output row blocks of this many
# tokens (trunk Pairformer, MSA module, templates, confidence head). Each output
# still contracts over the full k dimension. 0 = stock.
TRI_MULT_CHUNK = _int('LPAF_TRI_MULT_CHUNK', 0)


# P1d/P1e: distogram head and confidence-head output logits evaluated in row
# blocks of this many tokens. The half-logits that get symmetrised are computed
# once in full (as in stock); softmax / expectations / PAE / TM terms per block.
HEADS_CHUNK = _int('LPAF_HEADS_CHUNK', 0)


# P1g: pair self-attention (row/column) and pair transition applied as in-place
# residual updates over blocks (block sizes = stock sub-batch / shard sizes).
PAIR_INPLACE = _flag('LPAF_PAIR_INPLACE')


# P1h: initial trunk pair embedding (single->pair, previous-recycle pair,
# relative position, bonds) built in row blocks of this many tokens. 0 = stock.
EMBED_CHUNK = _int('LPAF_EMBED_CHUNK', 0)


# P1i: optimization barriers that pin the stock op order around the in-place
# loops so XLA does not keep extra copies of the pair (no arithmetic change).
ORDER_BARRIERS = _flag('LPAF_ORDER_BARRIERS')


# P1j: how the full triangle-multiplication operand b is materialised.
#   ''     : [C, N, N] via sharded_apply (XLA stores it channel-last, then makes a
#            second, channel-major copy for the batched GEMM).
#   'flat' : row blocks written into a channel-major [C, N*N] buffer.
#   'jck'  : row blocks stacked as [N, C, N] (j, c, k).
#   'pin'  : as 'flat', each block copied through a Pallas kernel to pin the
#            channel-major layout.
# Same values in every case; only the storage layout differs.
TRI_MULT_B_LAYOUT = os.environ.get('LPAF_TRI_MULT_B_LAYOUT', '').strip()


# P1k: MSA-stack pair updates without full-size temporaries: the outer product
# mean is added into the pair row block by row block (same chunks as stock),
# and the MSA-attention pair logits are computed from row blocks of
# LayerNorm(pair). Same per-element arithmetic.
MSA_INPLACE = _flag('LPAF_MSA_INPLACE')


# P1l: diffusion-transformer super-block pair logits (Linear of the
# precomputed LayerNorm(pair cond)) computed in row blocks of this many tokens,
# written directly in the [blocks, heads, N, N] layout the attention reads
# (no separate transposed copy). 0 = stock.
DIFF_LOGITS_CHUNK = _int('LPAF_DIFF_LOGITS_CHUNK', 0)


# P1m: with HEADS_CHUNK, the confidence-head PDE half logits are computed per
# row block for the block's rows and columns (LayerNorm + Linear per pair, same
# arithmetic) instead of being stored for all pairs.
HEADS_COLS = _flag('LPAF_HEADS_COLS')


# P1n: diffusion-transformer pair logits computed inside the query-chunked
# attention from row blocks of the precomputed LayerNorm(pair cond), with the
# stock super-block projection (same einsum, all 4 blocks' heads, then the
# block's slice), so no [blocks, heads, N, N] tensor is stored. Needs
# DIFF_ATTN_CHUNK. Costs one extra read of the LayerNorm(pair cond) per block.
DIFF_LOGITS_FUSED = _flag('LPAF_DIFF_LOGITS_FUSED')


# P1o: Pairformer single-attention pair logits (Linear(LayerNorm(pair))) from
# row blocks of the pair (same per-pair arithmetic; no pair-sized temporary).
PAIR_LOGITS_ROWS = _flag('LPAF_PAIR_LOGITS_ROWS')


# P1p: the diffusion atom transformers' pair logits (encoder and decoder
# LayerNorm(atom pair cond) -> Linear) do not depend on the noisy positions;
# compute them once before the denoising loop (same code) instead of keeping
# XLA-hoisted f32 copies of the atom pair conditioning. Needs DIFF_COND_CHUNK.
ATOM_PAIR_PRE = _flag('LPAF_ATOM_PAIR_PRE')


# ---------------------------------------------------------------------------
# Automatic memory planning (LPAF_AUTO=1).
#
# With LPAF_AUTO=1 nothing has to be chosen by hand: run_alphafold measures the
# GPU memory it can use, runs the unchanged stock program when that fits, and
# otherwise runs the patched (staged, op-level executor) path below, where every
# XLA program is compiled at the lowest LEVEL whose XLA memory analysis fits
# next to the arrays already on the device (lpaf_plan.compile_fit). LEVEL 0 is
# the patched preset (all memory-saving options on); each further level
# halves every row-block / chunk size and caps the stock shard sizes, which
# changes only how the work is blocked, not the per-element arithmetic.
# Explicitly set LPAF_* variables still override the preset values.

# Run mode (LPAF_MODE):
#   fast   (default) automatic memory planner (LPAF_AUTO=1 is an alias): stock when it
#          fits, else the patched staged/op-level path with blocking levels.
#          Far faster for long inputs; outputs match stock to within the
#          GPU-to-GPU numerical noise, not bit for bit.
#   manual the individual LPAF_* options below as set in the environment
#          (chosen automatically when any of them is set and LPAF_MODE is not).
# Original AF3 code in every stage (outputs identical to AF3 on the same GPU):
# LPAF_STOCK_STAGES=trunk,cond,diffusion,heads.
_OPTION_VARS = (
    'BF16_PAIR_CARRY', 'DIFF_COND_CHUNK', 'DIFF_ATTN_CHUNK', 'TRI_MULT_CHUNK',
    'HEADS_CHUNK', 'PAIR_INPLACE', 'EMBED_CHUNK', 'ORDER_BARRIERS',
    'TRI_MULT_B_LAYOUT', 'MSA_INPLACE', 'DIFF_LOGITS_CHUNK', 'HEADS_COLS',
    'DIFF_LOGITS_FUSED', 'PAIR_LOGITS_ROWS', 'ATOM_PAIR_PRE',
    'DIFF_SAMPLE_SHARD', 'STAGED', 'EXECUTOR',
    'PAIR_TRANSITION_SHARD_SPEC', 'PAIR_ATTENTION_CHUNK_SIZE')


def _mode() -> str:
  m = os.environ.get('LPAF_MODE', '').strip().lower()
  if m:
    if m == 'exact':
      raise ValueError(
          'LPAF_MODE=exact has been removed. For original AlphaFold 3 code in '
          'every stage set LPAF_STOCK_STAGES=trunk,cond,diffusion,heads.')
    if m not in ('fast', 'manual'):
      raise ValueError(f'LPAF_MODE must be fast or manual, not {m!r}')
    return m
  if _flag('LPAF_AUTO'):
    return 'fast'
  if any(os.environ.get('LPAF_' + k, '').strip() not in ('', '0')
         for k in _OPTION_VARS):
    return 'manual'
  return 'fast'  # AlphaFit default


MODE = _mode()
AUTO = MODE == 'fast'

# The patched preset: every memory-saving option on, at the level-0 block sizes.
PATCHED_PRESET = dict(
    BF16_PAIR_CARRY=True, DIFF_COND_CHUNK=256, DIFF_ATTN_CHUNK=256,
    TRI_MULT_CHUNK=256, HEADS_CHUNK=256, PAIR_INPLACE=True, EMBED_CHUNK=256,
    ORDER_BARRIERS=True, TRI_MULT_B_LAYOUT='pin', MSA_INPLACE=True,
    DIFF_LOGITS_CHUNK=0, HEADS_COLS=True, DIFF_LOGITS_FUSED=True,
    PAIR_LOGITS_ROWS=True, ATOM_PAIR_PRE=True,
)
_CHUNK_KNOBS = ('DIFF_COND_CHUNK', 'DIFF_ATTN_CHUNK', 'TRI_MULT_CHUNK',
                'HEADS_CHUNK', 'EMBED_CHUNK')
MIN_CHUNK = 16
MAX_LEVEL = _int('LPAF_AUTO_MAX_LEVEL', 5)
LEVEL = 0
_base = {}  # chunk sizes at LEVEL 0


def _env_set(name):
  return os.environ.get('LPAF_' + name, '').strip() != ''


def apply_preset(name: str) -> None:
  """'stock': every option off (stock program). 'patched': PATCHED_PRESET,
  except options given explicitly in the environment."""
  g = globals()
  for k, v in PATCHED_PRESET.items():
    if name == 'stock':
      g[k] = '' if isinstance(v, str) else (False if isinstance(v, bool) else 0)
    elif not _env_set(k):
      g[k] = v
    elif isinstance(v, bool):
      g[k] = _flag('LPAF_' + k)
    elif isinstance(v, int):
      g[k] = _int('LPAF_' + k)
    else:
      g[k] = os.environ['LPAF_' + k].strip()
  _base.clear()
  _base.update({k: g[k] for k in _CHUNK_KNOBS})
  set_level(0)
  if name == 'patched' and ORDER_BARRIERS:
    _register_optimization_barrier_batching()


def set_level(level: int) -> None:
  """Blocking level used by programs traced from now on (0 = preset sizes)."""
  global LEVEL
  LEVEL = level
  g = globals()
  if not _base:
    _base.update({k: g[k] for k in _CHUNK_KNOBS})
  for k in _CHUNK_KNOBS:
    b = _base[k]
    g[k] = max(min(b, MIN_CHUNK), b >> level) if b else 0
  g['DIFF_SAMPLE_SHARD'] = (max(1, 2 >> (level - 1)) if level > 0
                            else _SAMPLE_SHARD_BASE)


def cap_shard(shard, num_residues: int, kind: str):
  """Stock shard / chunk size (from GlobalConfig) capped at the current LEVEL.

  kind 'transition': pair transition row shards (stock: none up to 2048
  tokens); 'attention': pair self-attention row chunks.
  """
  if LEVEL <= 0:
    return shard
  cap = (2048 >> LEVEL) if kind == 'transition' else (128 >> LEVEL)
  cap = max(cap, 4)
  return min(shard or num_residues, cap)


# Diffusion samples denoised in groups of this many (0 = all samples at once,
# stock). Set by the planner from LEVEL 1 on: atom-level activations of the
# denoiser are held for one group instead of all samples.
DIFF_SAMPLE_SHARD = _int('LPAF_DIFF_SAMPLE_SHARD', 0)
_SAMPLE_SHARD_BASE = DIFF_SAMPLE_SHARD


# ---------------------------------------------------------------------------
# Per-stage switches (fast mode, memory-saving path; added 2026-12-02).
#
# Inference has four stages: trunk, cond (diffusion conditioning), diffusion
# (the denoising loop) and heads. LPAF_STOCK_STAGES lists the stages that run
# AF3's original code (one program, original settings, no memory saving); the
# other stages use AlphaFit's memory-saving code. A stage cannot be skipped.
#   LPAF_STOCK_STAGES=trunk,heads   empty (default) = all stages AlphaFit.
# With cond switched off, the conditioning is computed inside the diffusion
# stage, as in AF3, and the trunk pair stays on the GPU during sampling.
# LPAF_FORCE_LEVEL=k: compile AlphaFit stages from blocking level k on
# (characterisation only; default 0 = the planner's normal search).
STAGES = ('trunk', 'cond', 'diffusion', 'heads')


def _stock_stages() -> frozenset:
  v = os.environ.get('LPAF_STOCK_STAGES', '').strip().lower()
  s = frozenset(x.strip() for x in v.split(',') if x.strip())
  bad = s - set(STAGES)
  if bad:
    raise ValueError(f'LPAF_STOCK_STAGES: unknown stage(s) {sorted(bad)}; '
                     f'use {", ".join(STAGES)}')
  return s


STOCK_STAGES = _stock_stages()
FORCE_LEVEL = _int('LPAF_FORCE_LEVEL', 0)

# The memory-saving options each stage's code reads.
_STAGE_OPTIONS = {
    'trunk': ('BF16_PAIR_CARRY', 'TRI_MULT_CHUNK', 'PAIR_INPLACE', 'EMBED_CHUNK',
              'ORDER_BARRIERS', 'TRI_MULT_B_LAYOUT', 'MSA_INPLACE',
              'PAIR_LOGITS_ROWS'),
    'cond': ('BF16_PAIR_CARRY', 'DIFF_COND_CHUNK', 'ATOM_PAIR_PRE'),
    'diffusion': ('BF16_PAIR_CARRY', 'DIFF_ATTN_CHUNK', 'DIFF_LOGITS_FUSED',
                  'DIFF_LOGITS_CHUNK'),
    # EMBED_CHUNK: required by the heads executor (shares the trunk executor's
    # set-up); the head code itself does not read it.
    'heads': ('BF16_PAIR_CARRY', 'HEADS_CHUNK', 'HEADS_COLS', 'TRI_MULT_CHUNK',
              'PAIR_INPLACE', 'ORDER_BARRIERS', 'TRI_MULT_B_LAYOUT',
              'PAIR_LOGITS_ROWS', 'EMBED_CHUNK'),
}


def stage_key(stage: str) -> str:
  """Switch name of a compiled stage ('diffusion_pre*' belongs to 'cond')."""
  return 'cond' if stage.startswith('diffusion_pre') else stage


def stage_fit(stage: str) -> bool:
  """True if `stage` uses AlphaFit's memory-saving code."""
  return stage_key(stage) not in STOCK_STAGES


def apply_stage(stage: str) -> None:
  """Options for compiling `stage`: the patched preset for the options that
  stage reads if it is switched on, the stock values for everything else."""
  key = stage_key(stage)
  apply_preset('patched')
  keep = set(_STAGE_OPTIONS[key]) if stage_fit(key) else set()
  if key == 'diffusion' and stage_fit('cond'):
    # the conditioning was precomputed by the cond stage; without this the
    # sampling stage would compute it inside the denoising loop (stock).
    keep.add('DIFF_COND_CHUNK')
  g = globals()
  for k, v in PATCHED_PRESET.items():
    if k not in keep:
      g[k] = '' if isinstance(v, str) else (False if isinstance(v, bool) else 0)
  _base.clear()
  _base.update({k: g[k] for k in _CHUNK_KNOBS})
  set_level(0)


def summary() -> str:
  return (
      f'BF16_PAIR_CARRY={BF16_PAIR_CARRY} DIFF_COND_CHUNK={DIFF_COND_CHUNK}'
      f' DIFF_ATTN_CHUNK={DIFF_ATTN_CHUNK} TRI_MULT_CHUNK={TRI_MULT_CHUNK}'
      f' HEADS_CHUNK={HEADS_CHUNK} PAIR_INPLACE={PAIR_INPLACE}'
      f' EMBED_CHUNK={EMBED_CHUNK} ORDER_BARRIERS={ORDER_BARRIERS}'
      f' TRI_MULT_B_LAYOUT={TRI_MULT_B_LAYOUT or "default"}'
      f' MSA_INPLACE={MSA_INPLACE} DIFF_LOGITS_CHUNK={DIFF_LOGITS_CHUNK}'
      f' HEADS_COLS={HEADS_COLS} DIFF_LOGITS_FUSED={DIFF_LOGITS_FUSED}'
      f' PAIR_LOGITS_ROWS={PAIR_LOGITS_ROWS} ATOM_PAIR_PRE={ATOM_PAIR_PRE}'
      f' DIFF_SAMPLE_SHARD={DIFF_SAMPLE_SHARD} MODE={MODE} LEVEL={LEVEL}'
      f' STOCK_STAGES={",".join(sorted(STOCK_STAGES)) or "none"}'
      f' FORCE_LEVEL={FORCE_LEVEL}'
  )


def _register_optimization_barrier_batching():
  """Batching rule for lax.optimization_barrier (added upstream in later JAX).

  The barrier is applied to the batched operands unchanged, which is the
  identity on values; only needed for ORDER_BARRIERS under vmap.
  """
  try:
    from jax._src.lax import lax as _lax_internal  # pylint: disable=g-import-not-at-top
    from jax.interpreters import batching  # pylint: disable=g-import-not-at-top
  except ImportError:
    return
  prim = getattr(_lax_internal, "optimization_barrier_p", None)
  if prim is None or prim in batching.primitive_batchers:
    return

  def _batch(args, dims):
    return prim.bind(*args), dims

  batching.primitive_batchers[prim] = _batch


if AUTO:
  apply_preset('patched')
  # The staged path and the op-level executor are read from the environment.
  os.environ.setdefault('LPAF_STAGED', '2')
  os.environ.setdefault('LPAF_EXECUTOR', '1')

if ORDER_BARRIERS:
  _register_optimization_barrier_batching()
