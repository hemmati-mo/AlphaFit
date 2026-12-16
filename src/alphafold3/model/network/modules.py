# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/
#
# To request access to the AlphaFold 3 model parameters, follow the process set
# out at https://github.com/google-deepmind/alphafold3. You may only use these
# if received directly from Google. Use is subject to terms of use available at
# https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md

"""Haiku modules for the Diffuser model."""

from collections.abc import Sequence
from typing import Literal

from alphafold3.common import base_config
from alphafold3.jax.attention import attention
from alphafold3.jax.gated_linear_unit import gated_linear_unit
from alphafold3.model import lpaf
from alphafold3.model import model_config
from alphafold3.model.components import haiku_modules as hm
from alphafold3.model.components import mapping
from alphafold3.model.network import diffusion_transformer
import haiku as hk
import jax
import jax.numpy as jnp


def get_shard_size(
    num_residues: int, shard_spec: Sequence[tuple[int | None, int | None]]
) -> int | None:
  shard_size = shard_spec[0][-1]
  for num_residues_upper_bound, num_residues_shard_size in shard_spec:
    shard_size = num_residues_shard_size
    if (
        num_residues_upper_bound is None
        or num_residues <= num_residues_upper_bound
    ):
      break
  return shard_size


class TransitionBlock(hk.Module):
  """Transition block for transformer."""

  class Config(base_config.BaseConfig):
    num_intermediate_factor: int = 4
    use_glu_kernel: bool = True

  def __init__(
      self, config: Config, global_config: model_config.GlobalConfig, *, name
  ):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, act, broadcast_dim=0):
    num_channels = act.shape[-1]

    num_intermediate = int(num_channels * self.config.num_intermediate_factor)

    act = hm.LayerNorm(name='input_layer_norm')(act)

    if self.config.use_glu_kernel:
      weights, _ = hm.haiku_linear_get_params(
          act,
          num_output=num_intermediate * 2,
          initializer='relu',
          name='transition1',
      )
      weights = jnp.reshape(weights, (len(weights), 2, num_intermediate))
      c = gated_linear_unit.gated_linear_unit(
          x=act, weight=weights, implementation=None, activation=jax.nn.swish
      )
    else:
      act = hm.Linear(
          num_intermediate * 2, initializer='relu', name='transition1'
      )(act)
      a, b = jnp.split(act, 2, axis=-1)
      c = jax.nn.swish(a) * b

    return hm.Linear(
        num_channels,
        initializer=self.global_config.final_init,
        name='transition2',
    )(c)


class MSAAttention(hk.Module):
  """MSA Attention."""

  class Config(base_config.BaseConfig):
    num_head: int = 8

  def __init__(
      self, config: Config, global_config: model_config.GlobalConfig, *, name
  ):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, act, mask, pair_act):
    act = hm.LayerNorm(name='act_norm')(act)
    if lpaf.MSA_INPLACE:
      # AlphaFit P1k: logits from row blocks of LayerNorm(pair).
      pair_norm = hm.LayerNorm(name='pair_norm')
      pair_logits = hm.Linear(
          self.config.num_head, use_bias=False, name='pair_logits'
      )
      logits = mapping.sharded_apply(
          lambda rows: pair_logits(pair_norm(rows)), 256
      )(pair_act)
    else:
      pair_act = hm.LayerNorm(name='pair_norm')(pair_act)
      logits = hm.Linear(
          self.config.num_head, use_bias=False, name='pair_logits'
      )(pair_act)
    logits = jnp.transpose(logits, [2, 0, 1])
    logits += 1e9 * (jnp.max(mask, axis=0) - 1.0)
    weights = jax.nn.softmax(logits, axis=-1)
    num_channels = act.shape[-1]
    value_dim = num_channels // self.config.num_head
    v = hm.Linear(
        [self.config.num_head, value_dim], use_bias=False, name='v_projection'
    )(act)
    v_avg = jnp.einsum('hqk, bkhc -> bqhc', weights, v)
    v_avg = jnp.reshape(v_avg, v_avg.shape[:-2] + (-1,))
    gate_values = hm.Linear(
        self.config.num_head * value_dim,
        bias_init=1.0,
        initializer='zeros',
        name='gating_query',
    )(act)
    v_avg *= jax.nn.sigmoid(gate_values)

    return hm.Linear(
        num_channels,
        initializer=self.global_config.final_init,
        name='output_projection',
    )(v_avg)


class GridSelfAttention(hk.Module):
  """Self attention that is either per-sequence or per-residue."""

  class Config(base_config.BaseConfig):
    num_head: int = 4

  def __init__(
      self,
      config: Config,
      global_config: model_config.GlobalConfig,
      transpose: bool,
      *,
      name: str,
  ):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config
    self.transpose = transpose

  @hk.transparent
  def _attention(
      self,
      act,
      mask,
      bias,
  ):
    num_channels = act.shape[-1]
    assert num_channels % self.config.num_head == 0
    # Triton requires a minimum dimension of 16 for doing matmul.
    qkv_dim = max(num_channels // self.config.num_head, 16)

    qkv_shape = (self.config.num_head, qkv_dim)
    q = hm.Linear(
        qkv_shape, use_bias=False, name='q_projection', transpose_weights=True
    )(act)
    k = hm.Linear(
        qkv_shape, use_bias=False, name='k_projection', transpose_weights=True
    )(act)
    v = hm.Linear(qkv_shape, use_bias=False, name='v_projection')(act)

    # Dot product attention requires the bias term to have a batch dimension.
    bias = jnp.expand_dims(bias, 0)

    weighted_avg = attention.dot_product_attention(
        q,
        k,
        v,
        mask=mask,
        bias=bias,
        implementation=self.global_config.flash_attention_implementation,
    )
    weighted_avg = jnp.reshape(weighted_avg, weighted_avg.shape[:-2] + (-1,))

    gate_values = hm.Linear(
        self.config.num_head * qkv_dim,
        bias_init=1.0,
        initializer='zeros',
        transpose_weights=True,
        name='gating_query',
    )(act)
    weighted_avg *= jax.nn.sigmoid(gate_values)

    return hm.Linear(
        num_channels,
        initializer=self.global_config.final_init,
        name='output_projection',
    )(weighted_avg)

  def __call__(self, act, pair_mask, residual=False):
    """Builds a module.

    Arguments:
      act: [num_seq, num_res, channels] activations tensor
      pair_mask: [num_seq, num_res] mask of non-padded regions in the tensor.
        Only used in inducing points attention currently.
      residual: AlphaFit. If True return `act + module(act)` (in place over
        blocks when LPAF_PAIR_INPLACE is set).

    Returns:
      Result of the self-attention operation.
    """
    if residual:
      if lpaf.PAIR_INPLACE:
        return self._inplace_residual(act, pair_mask)
      return act + self._stock(act, pair_mask)
    return self._stock(act, pair_mask)

  @hk.transparent
  def _inplace_residual(self, act, pair_mask):
    """AlphaFit P1g: act + attention(act), updated block-wise in place.

    Same arithmetic as stock: the pair bias is computed from LayerNorm(act)
    of the (un-updated) input for all pairs; each row (transpose=False) or
    column (transpose=True) attends independently, in blocks of the stock
    sub-batch size, and is written back after its own update.
    """
    assert len(act.shape) == 3
    assert len(pair_mask.shape) == 2
    num_residues = act.shape[0]
    pair_mask = jnp.swapaxes(pair_mask, -1, -2)
    act_norm = hm.LayerNorm(name='act_norm')
    pair_bias_projection = hm.Linear(
        self.config.num_head, use_bias=False, name='pair_bias_projection'
    )
    chunk_size = lpaf.cap_shard(get_shard_size(
        num_residues, self.global_config.pair_attention_chunk_size
    ), num_residues, 'attention')
    nonbatched_bias = mapping.sharded_apply(
        lambda rows: pair_bias_projection(act_norm(rows)),
        chunk_size, in_axes=0, out_axes=0,
    )(act)
    nonbatched_bias = jnp.transpose(nonbatched_bias, [2, 0, 1])
    block_mask = pair_mask[:, None, None, :].astype(jnp.bool_)

    def update(act_blk, mask_blk):
      if self.transpose:
        x = jnp.swapaxes(act_norm(act_blk), -2, -3)
        out = self._attention(x, mask_blk, nonbatched_bias)
        return act_blk + jnp.swapaxes(out, -2, -3)
      out = self._attention(act_norm(act_blk), mask_blk, nonbatched_bias)
      return act_blk + out

    axis = 1 if self.transpose else 0
    return mapping.inplace_blocks(
        update, act, chunk_size, axis=axis, blocked_extras=((block_mask, 0),)
    )

  @hk.transparent
  def _stock(self, act, pair_mask):
    """Stock AF3 grid self-attention (unchanged)."""
    assert len(act.shape) == 3
    assert len(pair_mask.shape) == 2

    pair_mask = jnp.swapaxes(pair_mask, -1, -2)
    act = hm.LayerNorm(name='act_norm')(act)

    nonbatched_bias = hm.Linear(
        self.config.num_head, use_bias=False, name='pair_bias_projection'
    )(act)
    nonbatched_bias = jnp.transpose(nonbatched_bias, [2, 0, 1])

    num_residues = act.shape[0]

    chunk_size = lpaf.cap_shard(get_shard_size(
        num_residues, self.global_config.pair_attention_chunk_size
    ), num_residues, 'attention')

    if self.transpose:
      act = jnp.swapaxes(act, -2, -3)

    pair_mask = pair_mask[:, None, None, :].astype(jnp.bool_)

    act = mapping.inference_subbatch(
        self._attention,
        chunk_size,
        batched_args=[act, pair_mask],
        nonbatched_args=[nonbatched_bias],
    )

    if self.transpose:
      act = jnp.swapaxes(act, -2, -3)

    return act


class TriangleMultiplication(hk.Module):
  """Triangle Multiplication."""

  class Config(base_config.BaseConfig):
    equation: Literal['ikc,jkc->ijc', 'kjc,kic->ijc']
    use_glu_kernel: bool = True

  def __init__(
      self, config: Config, global_config: model_config.GlobalConfig, *, name
  ):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, act, mask, residual=False):
    """Applies Module.

    Args:
      act: The activation.
      mask: The mask.
      residual: AlphaFit. If True, return `act + module(act)` (computed in
        place, block by block, when LPAF_TRI_MULT_CHUNK is set).

    Returns:
      Outputs, should have same shape/type as output_act
    """
    if residual:
      if lpaf.TRI_MULT_CHUNK and act.shape[0] > lpaf.TRI_MULT_CHUNK:
        return self._chunked_residual(act, mask, lpaf.TRI_MULT_CHUNK)
      return act + self._stock(act, mask)
    return self._stock(act, mask)

  @hk.transparent
  def _stock(self, act, mask):
    """Stock AF3 triangle multiplication (unchanged)."""
    mask = mask[None, ...]
    num_channels = act.shape[-1]
    equation = {
        'ikc,jkc->ijc': 'cik,cjk->cij',
        'kjc,kic->ijc': 'ckj,cki->cij',
    }[self.config.equation]

    act = hm.LayerNorm(name='left_norm_input')(act)
    input_act = act

    if self.config.use_glu_kernel:
      weights_projection, _ = hm.haiku_linear_get_params(
          act, num_output=num_channels * 2, name='projection'
      )
      weights_gate, _ = hm.haiku_linear_get_params(
          act,
          num_output=num_channels * 2,
          initializer=self.global_config.final_init,
          name='gate',
      )
      weights_glu = jnp.stack([weights_gate, weights_projection], axis=1)

      projection = gated_linear_unit.gated_linear_unit(
          x=act,
          weight=weights_glu,
          activation=jax.nn.sigmoid,
          implementation=None,
      )
      projection = jnp.transpose(projection, (2, 0, 1))
      projection *= mask
    else:
      projection = hm.Linear(num_channels * 2, name='projection')(act)
      projection = jnp.transpose(projection, (2, 0, 1))
      projection *= mask

      gate = hm.Linear(
          num_channels * 2,
          name='gate',
          bias_init=1.0,
          initializer=self.global_config.final_init,
      )(act)
      gate = jnp.transpose(gate, (2, 0, 1))
      projection *= jax.nn.sigmoid(gate)

    projection = projection.reshape(num_channels, 2, *projection.shape[1:])
    a, b = jnp.split(projection, 2, axis=1)
    a, b = jnp.squeeze(a, axis=1), jnp.squeeze(b, axis=1)
    act = jnp.einsum(equation, a, b)
    act = hm.LayerNorm(name='center_norm', axis=0, param_axis=0)(act)

    act = jnp.transpose(act, (1, 2, 0))
    act = hm.Linear(
        num_channels,
        initializer=self.global_config.final_init,
        name='output_projection',
    )(act)

    gate_out = hm.Linear(
        num_channels,
        name='gating_linear',
        bias_init=1.0,
        initializer=self.global_config.final_init,
    )(input_act)
    act *= jax.nn.sigmoid(gate_out)

    return act

  # --------------------------------------------------------------------------
  # AlphaFit P1f: blockwise, in-place triangle multiplication (exact math).
  # --------------------------------------------------------------------------
  @hk.transparent
  def _chunked_residual(self, act, mask, chunk):
    """Returns act + TriangleMultiplication(act), updating `act` block-wise.

    Outgoing: out[c,i,j] = sum_k a[c,i,k] b[c,j,k]. The full b is built once
      from the input; output ROW blocks I use a[:, I, :] recomputed from the
      (not yet updated) input rows I, and are written back in place.
    Incoming: out[c,i,j] = sum_k a[c,k,j] b[c,k,i]. The full b is built once;
      output COLUMN blocks J use a[:, :, J] recomputed from the (not yet
      updated) input columns J, and are written back in place.
    Each block only reads input entries that have not been overwritten, every
    output contracts over the full k dimension, and the residual add is done
    in the same fused expression as stock (act + y * sigmoid(gate)).
    """
    assert self.config.use_glu_kernel, 'chunked path implemented for GLU only'
    num_channels = act.shape[-1]
    outgoing = self.config.equation == 'ikc,jkc->ijc'
    equation = 'cik,cjk->cij' if outgoing else 'ckj,cki->cij'
    axis = 0 if outgoing else 1  # block axis of act / mask

    left_norm_input = hm.LayerNorm(name='left_norm_input')
    weights_projection, _ = hm.haiku_linear_get_params(
        act, num_output=num_channels * 2, name='projection'
    )
    weights_gate, _ = hm.haiku_linear_get_params(
        act,
        num_output=num_channels * 2,
        initializer=self.global_config.final_init,
        name='gate',
    )
    weights_glu = jnp.stack([weights_gate, weights_projection], axis=1)
    center_norm = hm.LayerNorm(name='center_norm', axis=0, param_axis=0)
    output_projection = hm.Linear(
        num_channels,
        initializer=self.global_config.final_init,
        name='output_projection',
    )
    gating_linear = hm.Linear(
        num_channels,
        name='gating_linear',
        bias_init=1.0,
        initializer=self.global_config.final_init,
    )

    def project(act_blk, mask_blk):
      x = left_norm_input(act_blk)
      projection = gated_linear_unit.gated_linear_unit(
          x=x,
          weight=weights_glu,
          activation=jax.nn.sigmoid,
          implementation=None,
      )
      projection = jnp.transpose(projection, (2, 0, 1))
      projection *= mask_blk[None, ...]
      projection = projection.reshape(num_channels, 2, *projection.shape[1:])
      a, b = jnp.split(projection, 2, axis=1)
      a, b = jnp.squeeze(a, axis=1), jnp.squeeze(b, axis=1)
      return a, b, x

    def project_half(act_blk, mask_blk, which):
      """a (which=0) or b (which=1) only: the GLU output channels 2c+which.

      Same per-channel dot products as `project` (GLU output channels are
      independent), without the interleaved reshape/split.
      """
      x = left_norm_input(act_blk)
      half = gated_linear_unit.gated_linear_unit(
          x=x,
          weight=weights_glu[:, :, which::2],
          activation=jax.nn.sigmoid,
          implementation=None,
      )
      half = jnp.transpose(half, (2, 0, 1))  # [C, r, s]
      half *= mask_blk[None, ...]
      return half, x

    # Full b [C, N, N] from the un-updated input (row blocks).
    def build_b(act_rows, mask_rows):
      return project_half(act_rows, mask_rows, 1)[0]

    n = act.shape[0]
    if lpaf.TRI_MULT_B_LAYOUT in ('flat', 'pin'):
      # Channel-major [C, N*N] buffer, filled row block by row block.
      def fill_flat(buf, i):
        start = jnp.minimum(i * chunk, n - chunk)
        rows = jax.lax.dynamic_slice_in_dim(act, start, chunk, 0)
        mrows = jax.lax.dynamic_slice_in_dim(mask, start, chunk, 0)
        blk = build_b(rows, mrows).reshape(num_channels, chunk * n)
        if lpaf.TRI_MULT_B_LAYOUT == 'pin':
          blk = mapping.pin_row_major(blk)
        return jax.lax.dynamic_update_slice_in_dim(buf, blk, start * n, 1), None
      full_b, _ = hk.scan(
          fill_flat, jnp.zeros((num_channels, n * n), act.dtype),
          jnp.arange(-(-n // chunk), dtype=jnp.int32))
      full_b = full_b.reshape(num_channels, n, n)
    elif lpaf.TRI_MULT_B_LAYOUT == 'jck':
      full_b = mapping.sharded_apply(
          lambda r, m: jnp.transpose(build_b(r, m), (1, 0, 2)),
          chunk, in_axes=(0, 0), out_axes=0,
      )(act, mask)  # [N(j), C, N(k)]
      full_b = jnp.transpose(full_b, (1, 0, 2))
    else:
      full_b = mapping.sharded_apply(
          build_b, chunk, in_axes=(0, 0), out_axes=1
      )(act, mask)
    if lpaf.ORDER_BARRIERS:
      full_b, act = jax.lax.optimization_barrier((full_b, act))

    def update_block(act_blk, mask_blk):
      a_blk, x_blk = project_half(act_blk, mask_blk, 0)
      out = jnp.einsum(equation, a_blk, full_b)  # outgoing [C,I,N]; incoming [C,N,J]
      y = center_norm(out)
      y = jnp.transpose(y, (1, 2, 0))
      y = output_projection(y)
      gate_out = gating_linear(x_blk)
      y *= jax.nn.sigmoid(gate_out)
      return act_blk + y

    return mapping.inplace_blocks(
        update_block, act, chunk, axis=axis, blocked_extras=((mask, axis),)
    )


class OuterProductMean(hk.Module):
  """Computed mean outer product."""

  class Config(base_config.BaseConfig):
    chunk_size: int = 128
    num_outer_channel: int = 32

  def __init__(
      self,
      config: Config,
      global_config: model_config.GlobalConfig,
      num_output_channel,
      *,
      name,
  ):
    super().__init__(name=name)
    self.global_config = global_config
    self.config = config
    self.num_output_channel = num_output_channel

  def __call__(self, act, mask, residual_into=None):
    """AlphaFit: with `residual_into`, returns residual_into + OPM(act),
    added row block by row block (same chunks as the stock subbatching)."""
    mask = mask[..., None]
    act = hm.LayerNorm(name='layer_norm_input')(act)

    left_act = mask * hm.Linear(
        self.config.num_outer_channel,
        initializer='linear',
        name='left_projection',
    )(act)

    right_act = mask * hm.Linear(
        self.config.num_outer_channel,
        initializer='linear',
        name='right_projection',
    )(act)

    if self.global_config.final_init == 'zeros':
      w_init = hk.initializers.Constant(0.0)
    else:
      w_init = hk.initializers.VarianceScaling(scale=2.0, mode='fan_in')

    output_w = hk.get_parameter(
        'output_w',
        shape=(
            self.config.num_outer_channel,
            self.config.num_outer_channel,
            self.num_output_channel,
        ),
        dtype=act.dtype,
        init=w_init,
    )
    output_b = hk.get_parameter(
        'output_b',
        shape=(self.num_output_channel,),
        dtype=act.dtype,
        init=hk.initializers.Constant(0.0),
    )

    def compute_chunk(left_act):
      # Make sure that the 'b' dimension is the most minor batch like dimension
      # so it will be treated as the real batch by XLA (both during the forward
      # and the backward pass)
      left_act = jnp.transpose(left_act, [0, 2, 1])
      act = jnp.einsum('acb,ade->dceb', left_act, right_act)
      act = jnp.einsum('dceb,cef->dbf', act, output_w) + output_b
      return jnp.transpose(act, [1, 0, 2])

    epsilon = 1e-3
    if residual_into is not None:
      norm = jnp.einsum('abc,adc->bdc', mask, mask)

      def update(pair_rows, left_rows, norm_rows):
        return pair_rows + compute_chunk(left_rows) / (epsilon + norm_rows)

      return mapping.inplace_blocks(
          update, residual_into, self.config.chunk_size, axis=0,
          blocked_extras=((left_act, 1), (norm, 0)),
      )

    act = mapping.inference_subbatch(
        compute_chunk,
        self.config.chunk_size,
        batched_args=[left_act],
        nonbatched_args=[],
        input_subbatch_dim=1,
        output_subbatch_dim=0,
    )

    norm = jnp.einsum('abc,adc->bdc', mask, mask)
    return act / (epsilon + norm)


def _pair_transition(module, act, num_residues):
  """Pair transition residual of Pair/EvoformerIteration (stock code)."""
  transition_block = TransitionBlock(
      module.config.pair_transition, module.global_config, name='pair_transition'
  )
  shard = lpaf.cap_shard(get_shard_size(
      num_residues, module.global_config.pair_transition_shard_spec
  ), num_residues, 'transition')
  if lpaf.PAIR_INPLACE and module.config.shard_transition_blocks and shard:
    # AlphaFit P1g: in-place residual over the stock shard blocks.
    return mapping.inplace_blocks(
        lambda blk: blk + transition_block(blk), act, shard, axis=0
    )
  if module.config.shard_transition_blocks:
    transition_block = mapping.sharded_apply(transition_block, shard)
  return act + transition_block(act)


class PairFormerIteration(hk.Module):
  """Single Iteration of Pair Former."""

  class Config(base_config.BaseConfig):
    """Config for PairFormerIteration."""

    num_layer: int
    pair_attention: GridSelfAttention.Config = base_config.autocreate()
    pair_transition: TransitionBlock.Config = base_config.autocreate()
    single_attention: diffusion_transformer.SelfAttentionConfig | None = None
    single_transition: TransitionBlock.Config | None = None
    triangle_multiplication_incoming: TriangleMultiplication.Config = (
        base_config.autocreate(equation='kjc,kic->ijc')
    )
    triangle_multiplication_outgoing: TriangleMultiplication.Config = (
        base_config.autocreate(equation='ikc,jkc->ijc')
    )
    shard_transition_blocks: bool = True

  def __init__(
      self,
      config: Config,
      global_config: model_config.GlobalConfig,
      with_single=False,
      *,
      name,
  ):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config
    self.with_single = with_single

  def __call__(
      self,
      act,
      pair_mask,
      single_act=None,
      seq_mask=None,
      ops=None,
  ):
    """Build a single iteration of the pair former.

    AlphaFit: `ops` (op-level executor) restricts the iteration to the named
    sub-steps ('tri_out', 'tri_in', 'attn_row', 'attn_col', 'transition',
    'single'); None runs the whole (unchanged) iteration.

    Args:
      act: [num_res, num_res, num_channel] Input pairwise activations.
      pair_mask: [num_res, num_res] padding mask.
      single_act: [num_res, single_channel] Single Input activations, optional
      seq_mask: [num_res] Sequence Mask, optional.

    Returns:
      [num_res, num_res, num_channel] tensor of activations.
    """

    num_residues = act.shape[0]
    run = lambda op: ops is None or op in ops  # pylint: disable=unnecessary-lambda-assignment

    if run('tri_out'):
      act = TriangleMultiplication(
          self.config.triangle_multiplication_outgoing,
          self.global_config,
          name='triangle_multiplication_outgoing',
      )(act, pair_mask, residual=True)

    if run('tri_in'):
      act = TriangleMultiplication(
          self.config.triangle_multiplication_incoming,
          self.global_config,
          name='triangle_multiplication_incoming',
      )(act, pair_mask, residual=True)

    if run('attn_row'):
      act = GridSelfAttention(
          self.config.pair_attention,
          self.global_config,
          name='pair_attention1',
          transpose=False,
      )(act, pair_mask, residual=True)

    if run('attn_col'):
      act = GridSelfAttention(
          self.config.pair_attention,
          self.global_config,
          name='pair_attention2',
          transpose=True,
      )(act, pair_mask, residual=True)

    if run('transition'):
      act = _pair_transition(self, act, num_residues)

    if self.with_single and run('single'):
      assert self.config.single_attention is not None
      if lpaf.PAIR_LOGITS_ROWS:
        # AlphaFit P1o: logits from row blocks of LayerNorm(pair).
        logits_linear = hm.Linear(
            self.config.single_attention.num_head,
            name='single_pair_logits_projection',
        )
        logits_norm = hm.LayerNorm(name='single_pair_logits_norm')
        pair_logits = mapping.sharded_apply(
            lambda rows: logits_linear(logits_norm(rows)), 256
        )(act)
      else:
        pair_logits = hm.Linear(
            self.config.single_attention.num_head,
            name='single_pair_logits_projection',
        )(hm.LayerNorm(name='single_pair_logits_norm')(act))

      pair_logits = jnp.transpose(pair_logits, [2, 0, 1])

      single_act += diffusion_transformer.self_attention(
          single_act,
          seq_mask,
          pair_logits=pair_logits,
          config=self.config.single_attention,
          global_config=self.global_config,
          name='single_attention_',
      )

      single_act += TransitionBlock(
          self.config.single_transition,
          self.global_config,
          name='single_transition',
      )(single_act, broadcast_dim=None)

    if self.with_single:
      return act, single_act
    else:
      return act


class EvoformerIteration(hk.Module):
  """Single Iteration of Evoformer Main Stack."""

  class Config(base_config.BaseConfig):
    """Configuration for EvoformerIteration."""

    num_layer: int = 4
    msa_attention: MSAAttention.Config = base_config.autocreate()
    outer_product_mean: OuterProductMean.Config = base_config.autocreate()
    msa_transition: TransitionBlock.Config = base_config.autocreate()
    pair_attention: GridSelfAttention.Config = base_config.autocreate()
    pair_transition: TransitionBlock.Config = base_config.autocreate()
    triangle_multiplication_incoming: TriangleMultiplication.Config = (
        base_config.autocreate(equation='kjc,kic->ijc')
    )
    triangle_multiplication_outgoing: TriangleMultiplication.Config = (
        base_config.autocreate(equation='ikc,jkc->ijc')
    )
    shard_transition_blocks: bool = True

  def __init__(
      self,
      config: Config,
      global_config: model_config.GlobalConfig,
      name='evoformer_iteration',
  ):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, activations, masks, ops=None):
    """AlphaFit: `ops` restricts to sub-steps ('msa' = outer product mean +
    MSA attention + MSA transition, then the pair ops as in PairFormerIteration);
    None runs the whole (unchanged) iteration."""

    msa_act, pair_act = activations['msa'], activations['pair']

    num_residues = pair_act.shape[0]
    run = lambda op: ops is None or op in ops  # pylint: disable=unnecessary-lambda-assignment

    msa_mask, pair_mask = masks['msa'], masks['pair']

    if run('msa'):
      msa_act, pair_act = self._msa_part(msa_act, pair_act, msa_mask)

    if run('tri_out'):
      pair_act = TriangleMultiplication(
          self.config.triangle_multiplication_outgoing,
          self.global_config,
          name='triangle_multiplication_outgoing',
      )(pair_act, pair_mask, residual=True)

    if run('tri_in'):
      pair_act = TriangleMultiplication(
          self.config.triangle_multiplication_incoming,
          self.global_config,
          name='triangle_multiplication_incoming',
      )(pair_act, pair_mask, residual=True)

    if run('attn_row'):
      pair_act = GridSelfAttention(
          self.config.pair_attention,
          self.global_config,
          name='pair_attention1',
          transpose=False,
      )(pair_act, pair_mask, residual=True)

    if run('attn_col'):
      pair_act = GridSelfAttention(
          self.config.pair_attention,
          self.global_config,
          name='pair_attention2',
          transpose=True,
      )(pair_act, pair_mask, residual=True)

    if run('transition'):
      pair_act = _pair_transition(self, pair_act, num_residues)

    return {'msa': msa_act, 'pair': pair_act}

  @hk.transparent
  def _msa_part(self, msa_act, pair_act, msa_mask):
    """Outer product mean, MSA attention and MSA transition (stock code)."""
    opm = OuterProductMean(
        config=self.config.outer_product_mean,
        global_config=self.global_config,
        num_output_channel=int(pair_act.shape[-1]),
        name='outer_product_mean',
    )
    if lpaf.MSA_INPLACE:
      pair_act = opm(msa_act, msa_mask, residual_into=pair_act)
    else:
      pair_act += opm(msa_act, msa_mask)

    msa_act += MSAAttention(
        self.config.msa_attention, self.global_config, name='msa_attention1'
    )(msa_act, msa_mask, pair_act=pair_act)

    msa_act += TransitionBlock(
        self.config.msa_transition, self.global_config, name='msa_transition'
    )(msa_act)
    if lpaf.ORDER_BARRIERS:
      # MSA attention (reads pair_act) must finish before pair_act is updated
      # in place, so XLA need not keep a copy of the pre-update pair.
      msa_act, pair_act = jax.lax.optimization_barrier((msa_act, pair_act))
    return msa_act, pair_act
