# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/
#
# To request access to the AlphaFold 3 model parameters, follow the process set
# out at https://github.com/google-deepmind/alphafold3. You may only use these
# if received directly from Google. Use is subject to terms of use available at
# https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md

"""Distogram head."""

from typing import Final

from alphafold3.common import base_config
from alphafold3.model import feat_batch
from alphafold3.model import lpaf
from alphafold3.model import model_config
from alphafold3.model.components import haiku_modules as hm
from alphafold3.model.components import mapping
import haiku as hk
import jax
import jax.numpy as jnp


_CONTACT_THRESHOLD: Final[float] = 8.0
_CONTACT_EPSILON: Final[float] = 1e-3


class DistogramHead(hk.Module):
  """Distogram head."""

  class Config(base_config.BaseConfig):
    first_break: float = 2.3125
    last_break: float = 21.6875
    num_bins: int = 64

  def __init__(
      self,
      config: Config,
      global_config: model_config.GlobalConfig,
      name='distogram_head',
  ):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(
      self,
      batch: feat_batch.Batch,
      embeddings: dict[str, jnp.ndarray],
      return_distogram: bool = False,
  ) -> dict[str, jnp.ndarray]:
    pair_act = embeddings['pair']
    seq_mask = batch.token_features.mask.astype(bool)
    pair_mask = seq_mask[:, None] * seq_mask[None, :]

    if lpaf.HEADS_CHUNK and not return_distogram:
      return self._chunked(pair_act, pair_mask, lpaf.HEADS_CHUNK)
    if pair_act.dtype == jnp.bfloat16:
      # AlphaFit P1a: stock receives the (bf16-exact) pair as float32.
      pair_act = pair_act.astype(jnp.float32)

    left_half_logits = hm.Linear(
        self.config.num_bins,
        initializer=self.global_config.final_init,
        name='half_logits',
    )(pair_act)

    right_half_logits = left_half_logits
    logits = left_half_logits + jnp.swapaxes(right_half_logits, -2, -3)
    probs = jax.nn.softmax(logits, axis=-1)
    breaks = jnp.linspace(
        self.config.first_break,
        self.config.last_break,
        self.config.num_bins - 1,
    )

    bin_tops = jnp.append(breaks, breaks[-1] + (breaks[-1] - breaks[-2]))
    threshold = _CONTACT_THRESHOLD + _CONTACT_EPSILON
    is_contact_bin = 1.0 * (bin_tops <= threshold)
    contact_probs = jnp.einsum(
        'ijk,k->ij', probs, is_contact_bin, precision=jax.lax.Precision.HIGHEST
    )
    contact_probs = pair_mask * contact_probs

    return_dict = {'bin_edges': breaks, 'contact_probs': contact_probs}
    if return_distogram:
      return_dict['distogram'] = logits

    return return_dict

  @hk.transparent
  def _chunked(self, pair_act, pair_mask, chunk):
    """AlphaFit P1d: same math as __call__, without [N, N, bins] temporaries
    beyond the (stock) half logits."""
    half_logits_linear = hm.Linear(
        self.config.num_bins,
        initializer=self.global_config.final_init,
        name='half_logits',
    )
    # Half logits for all pairs (row blocks of a per-pair projection; a bf16
    # trunk pair is cast to f32 per block, as stock does for the whole array).
    half_logits = lambda x: half_logits_linear(x.astype(jnp.float32))  # pylint: disable=unnecessary-lambda-assignment
    if lpaf.HEADS_COLS:
      # AlphaFit P1m: half logits recomputed per block (rows and columns).
      left_half_logits = pair_act
    else:
      left_half_logits = mapping.sharded_apply(
          half_logits, chunk, in_axes=0, out_axes=0,
      )(pair_act)
    breaks = jnp.linspace(
        self.config.first_break,
        self.config.last_break,
        self.config.num_bins - 1,
    )
    bin_tops = jnp.append(breaks, breaks[-1] + (breaks[-1] - breaks[-2]))
    threshold = _CONTACT_THRESHOLD + _CONTACT_EPSILON
    is_contact_bin = 1.0 * (bin_tops <= threshold)

    def rows(left_rows, left_cols, pair_mask_rows):
      if lpaf.HEADS_COLS:
        left_rows, left_cols = half_logits(left_rows), half_logits(left_cols)
      logits = left_rows + jnp.swapaxes(left_cols, -2, -3)
      probs = jax.nn.softmax(logits, axis=-1)
      contact_probs = jnp.einsum(
          'ijk,k->ij', probs, is_contact_bin,
          precision=jax.lax.Precision.HIGHEST,
      )
      return pair_mask_rows * contact_probs

    contact_probs = mapping.sharded_apply(
        rows, chunk, in_axes=(0, 1, 0), out_axes=0
    )(left_half_logits, left_half_logits, pair_mask)
    return {'bin_edges': breaks, 'contact_probs': contact_probs}
