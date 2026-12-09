# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/
#
# To request access to the AlphaFold 3 model parameters, follow the process set
# out at https://github.com/google-deepmind/alphafold3. You may only use these
# if received directly from Google. Use is subject to terms of use available at
# https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md

"""Confidence Head."""

from alphafold3.common import base_config
from alphafold3.model import lpaf
from alphafold3.model import model_config
from alphafold3.model.atom_layout import atom_layout
from alphafold3.model.components import haiku_modules as hm
from alphafold3.model.components import mapping
from alphafold3.model.components import utils
from alphafold3.model.network import modules
from alphafold3.model.network import template_modules
import haiku as hk
import jax
import jax.numpy as jnp


def _safe_norm(x, keepdims, axis, eps=1e-8):
  return jnp.sqrt(eps + jnp.sum(jnp.square(x), axis=axis, keepdims=keepdims))


class ConfidenceHead(hk.Module):
  """Head to predict the distance errors in a prediction."""

  class PAEConfig(base_config.BaseConfig):
    max_error_bin: float = 31.0
    num_bins: int = 64

  class Config(base_config.BaseConfig):
    """Configuration for ConfidenceHead."""

    pairformer: modules.PairFormerIteration.Config = base_config.autocreate(
        single_attention=base_config.autocreate(),
        single_transition=base_config.autocreate(),
        num_layer=4,
    )
    max_error_bin: float = 31.0
    num_plddt_bins: int = 50
    num_bins: int = 64
    no_embedding_prob: float = 0.2
    pae: 'ConfidenceHead.PAEConfig' = base_config.autocreate()
    dgram_features: template_modules.DistogramFeaturesConfig = (
        base_config.autocreate()
    )

  def __init__(
      self,
      config: Config,
      global_config: model_config.GlobalConfig,
      name='confidence_head',
  ):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def _embed_features(
      self,
      dense_atom_positions,
      token_atoms_to_pseudo_beta,
      pair_mask,
      pair_act,
      target_feat,
  ):
    out = hm.Linear(pair_act.shape[-1], name='left_target_feat_project')(
        target_feat
    ).astype(pair_act.dtype)
    out += hm.Linear(pair_act.shape[-1], name='right_target_feat_project')(
        target_feat
    ).astype(pair_act.dtype)[:, None]
    positions = atom_layout.convert(
        token_atoms_to_pseudo_beta,
        dense_atom_positions,
        layout_axes=(-3, -2),
    )
    dgram = template_modules.dgram_from_positions(
        positions, self.config.dgram_features
    )
    dgram *= pair_mask[..., None]

    out += hm.Linear(pair_act.shape[-1], name='distogram_feat_project')(
        dgram.astype(pair_act.dtype)
    )
    return out

  def __call__(
      self,
      dense_atom_positions: jnp.ndarray,
      embeddings: dict[str, jnp.ndarray],
      seq_mask: jnp.ndarray,
      token_atoms_to_pseudo_beta: atom_layout.GatherInfo,
      asym_id: jnp.ndarray,
      segment: str | None = None,
      seg_in=None,
  ) -> dict[str, jnp.ndarray]:
    """Builds ConfidenceHead module.

    Arguments:
      dense_atom_positions: [N_res, N_atom, 3] array of positions.
      embeddings: Dictionary of representations.
      seq_mask: Sequence mask.
      token_atoms_to_pseudo_beta: Pseudo beta info for atom tokens.
      asym_id: Asym ID token features.

    Returns:
      Dictionary of results.
    """
    dtype = (
        jnp.bfloat16 if self.global_config.bfloat16 == 'all' else jnp.float32
    )
    with utils.bfloat16_context():
      seq_mask_cast = seq_mask.astype(dtype)
      pair_mask = seq_mask_cast[:, None] * seq_mask_cast[None, :]
      pair_mask = pair_mask.astype(dtype)

      if segment == 'out':
        # AlphaFit executor: output heads on the Pairformer result.
        assert lpaf.HEADS_CHUNK, 'executor heads require LPAF_HEADS_CHUNK'
        pair_act, single_act = seg_in
        pae_outputs = self._chunked_pair_outputs(
            pair_act, pair_mask, seq_mask, asym_id, lpaf.HEADS_CHUNK
        )
        return self._single_outputs(
            single_act, dense_atom_positions, pae_outputs
        )

      pair_act = embeddings['pair'].astype(dtype)
      single_act = embeddings['single'].astype(dtype)
      target_feat = embeddings['target_feat'].astype(dtype)

      num_residues = seq_mask.shape[0]
      num_pair_channels = pair_act.shape[2]

      pair_act += self._embed_features(
          dense_atom_positions,
          token_atoms_to_pseudo_beta,
          pair_mask,
          pair_act,
          target_feat,
      )
      if segment == 'embed':
        # AlphaFit executor: Pairformer input (layers run op by op).
        return pair_act, single_act, pair_mask

      def pairformer_fn(act):
        pair_act, single_act = act
        return modules.PairFormerIteration(
            self.config.pairformer,
            self.global_config,
            with_single=True,
            name='confidence_pairformer',
        )(
            act=pair_act,
            single_act=single_act,
            pair_mask=pair_mask,
            seq_mask=seq_mask,
        )

      pairformer_stack = hk.experimental.layer_stack(
          self.config.pairformer.num_layer
      )(pairformer_fn)

      pair_act, single_act = pairformer_stack((pair_act, single_act))
      if lpaf.HEADS_CHUNK:
        # AlphaFit P1e: pair-output heads in row blocks (exact math).
        assert pair_act.shape == (num_residues, num_residues, num_pair_channels)
        pae_outputs = self._chunked_pair_outputs(
            pair_act, pair_mask, seq_mask, asym_id, lpaf.HEADS_CHUNK
        )
        return self._single_outputs(
            single_act, dense_atom_positions, pae_outputs
        )
      pair_act = pair_act.astype(jnp.float32)
      assert pair_act.shape == (num_residues, num_residues, num_pair_channels)

      # Produce logits to predict a distogram of pairwise distance errors
      # between the input prediction and the ground truth.

      # Shape (num_res, num_res, num_bins)
      left_distance_logits = hm.Linear(
          self.config.num_bins,
          initializer=self.global_config.final_init,
          name='left_half_distance_logits',
      )(hm.LayerNorm(name='logits_ln')(pair_act))
      right_distance_logits = left_distance_logits
      distance_logits = left_distance_logits + jnp.swapaxes(  # Symmetrize.
          right_distance_logits, -2, -3
      )
      # Shape (num_bins,)
      distance_breaks = jnp.linspace(
          0.0, self.config.max_error_bin, self.config.num_bins - 1
      )

      step = distance_breaks[1] - distance_breaks[0]

      # Add half-step to get the center
      bin_centers = distance_breaks + step / 2
      # Add a catch-all bin at the end.
      bin_centers = jnp.concatenate(
          [bin_centers, bin_centers[-1:] + step], axis=0
      )

      distance_probs = jax.nn.softmax(distance_logits, axis=-1)

      pred_distance_error = (
          jnp.sum(distance_probs * bin_centers, axis=-1) * pair_mask
      )
      average_pred_distance_error = jnp.sum(
          pred_distance_error, axis=[-2, -1]
      ) / jnp.sum(pair_mask, axis=[-2, -1])

      # Predicted aligned error
      pae_outputs = {}
      # Shape (num_res, num_res, num_bins)
      pae_logits = hm.Linear(
          self.config.pae.num_bins,
          initializer=self.global_config.final_init,
          name='pae_logits',
      )(hm.LayerNorm(name='pae_logits_ln')(pair_act))
      # Shape (num_bins,)
      pae_breaks = jnp.linspace(
          0.0, self.config.pae.max_error_bin, self.config.pae.num_bins - 1
      )
      step = pae_breaks[1] - pae_breaks[0]
      # Add half-step to get the center
      bin_centers = pae_breaks + step / 2
      # Add a catch-all bin at the end.
      bin_centers = jnp.concatenate(
          [bin_centers, bin_centers[-1:] + step], axis=0
      )
      pae_probs = jax.nn.softmax(pae_logits, axis=-1)

      seq_mask_bool = seq_mask.astype(bool)
      pair_mask_bool = seq_mask_bool[:, None] * seq_mask_bool[None, :]
      pae = jnp.sum(pae_probs * bin_centers, axis=-1) * pair_mask_bool
      pae_outputs.update({
          'full_pae': pae,
      })

    # The pTM is computed outside of bfloat16 context.
    tmscore_adjusted_pae_global, tmscore_adjusted_pae_interface = (
        self._get_tmscore_adjusted_pae(
            asym_id=asym_id,
            seq_mask=seq_mask,
            pair_mask=pair_mask_bool,
            bin_centers=bin_centers,
            pae_probs=pae_probs,
        )
    )
    pae_outputs.update({
        'tmscore_adjusted_pae_global': tmscore_adjusted_pae_global,
        'tmscore_adjusted_pae_interface': tmscore_adjusted_pae_interface,
    })
    return self._single_outputs(
        single_act, dense_atom_positions, pae_outputs,
        pred_distance_error=pred_distance_error,
        average_pred_distance_error=average_pred_distance_error,
    )

  @hk.transparent
  def _single_outputs(
      self,
      single_act,
      dense_atom_positions,
      pae_outputs,
      pred_distance_error=None,
      average_pred_distance_error=None,
  ):
    """Per-token heads (pLDDT, experimentally resolved) and output dict."""
    if pred_distance_error is None:
      pred_distance_error = pae_outputs.pop('full_pde')
      average_pred_distance_error = pae_outputs.pop('average_pde')
    single_act = single_act.astype('float32')

    # pLDDT
    # Shape (num_res, num_atom, num_bins)
    plddt_logits = hm.Linear(
        (dense_atom_positions.shape[-2], self.config.num_plddt_bins),
        initializer=self.global_config.final_init,
        name='plddt_logits',
    )(hm.LayerNorm(name='plddt_logits_ln')(single_act))

    bin_width = 1.0 / self.config.num_plddt_bins
    bin_centers = jnp.arange(0.5 * bin_width, 1.0, bin_width)
    predicted_lddt = jnp.sum(
        jax.nn.softmax(plddt_logits, axis=-1) * bin_centers, axis=-1
    )
    predicted_lddt = predicted_lddt * 100.0

    # Experimentally resolved
    # Shape (num_res, num_atom, 2)
    experimentally_resolved_logits = hm.Linear(
        (dense_atom_positions.shape[-2], 2),
        initializer=self.global_config.final_init,
        name='experimentally_resolved_logits',
    )(hm.LayerNorm(name='experimentally_resolved_ln')(single_act))

    predicted_experimentally_resolved = jax.nn.softmax(
        experimentally_resolved_logits, axis=-1
    )[..., 1]

    return {
        'predicted_lddt': predicted_lddt,
        'predicted_experimentally_resolved': predicted_experimentally_resolved,
        'full_pde': pred_distance_error,
        'average_pde': average_pred_distance_error,
        **pae_outputs,
    }

  @hk.transparent
  def _chunked_pair_outputs(self, pair_act, pair_mask, seq_mask, asym_id, chunk):
    """AlphaFit P1e: PDE / PAE / TM-adjusted PAE in row blocks.

    Same arithmetic as the stock code: the PDE half logits are computed once
    for all pairs (then symmetrised per block); everything else is per pair.
    """
    logits_ln = hm.LayerNorm(name='logits_ln')
    left_half = hm.Linear(
        self.config.num_bins,
        initializer=self.global_config.final_init,
        name='left_half_distance_logits',
    )
    pae_ln = hm.LayerNorm(name='pae_logits_ln')
    pae_linear = hm.Linear(
        self.config.pae.num_bins,
        initializer=self.global_config.final_init,
        name='pae_logits',
    )

    half_logits = lambda x: left_half(logits_ln(x.astype(jnp.float32)))  # pylint: disable=unnecessary-lambda-assignment
    if lpaf.HEADS_COLS:
      # AlphaFit P1m: half logits recomputed per block (rows and columns).
      left_distance_logits = pair_act
    else:
      # PDE half logits for all pairs, [N, N, num_bins] f32 (as stock).
      left_distance_logits = mapping.sharded_apply(
          half_logits, chunk, in_axes=0, out_axes=0,
      )(pair_act)

    distance_breaks = jnp.linspace(
        0.0, self.config.max_error_bin, self.config.num_bins - 1
    )
    step = distance_breaks[1] - distance_breaks[0]
    pde_bin_centers = distance_breaks + step / 2
    pde_bin_centers = jnp.concatenate(
        [pde_bin_centers, pde_bin_centers[-1:] + step], axis=0
    )
    pae_breaks = jnp.linspace(
        0.0, self.config.pae.max_error_bin, self.config.pae.num_bins - 1
    )
    step = pae_breaks[1] - pae_breaks[0]
    pae_bin_centers = pae_breaks + step / 2
    pae_bin_centers = jnp.concatenate(
        [pae_bin_centers, pae_bin_centers[-1:] + step], axis=0
    )

    seq_mask_bool = seq_mask.astype(bool)
    # TM-score token counts (same integer arithmetic as stock, per row block).
    pair_mask_bool_full = seq_mask_bool[:, None] * seq_mask_bool[None, :]
    same_chain = asym_id[None, :] == asym_id[:, None]
    num_chain_tokens = jnp.sum(same_chain * pair_mask_bool_full, axis=-1)
    num_global = seq_mask_bool.sum()

    def tm_term(num_tokens, pae_probs):
      clipped_num_res = jnp.maximum(num_tokens, 19)
      d0 = 1.24 * (clipped_num_res - 15) ** (1.0 / 3) - 1.8
      d0 = d0[:, :, None]
      bc = pae_bin_centers[None, None, :]
      tm_per_bin = 1.0 / (1 + jnp.square(bc) / jnp.square(d0))
      return jnp.sum(pae_probs * tm_per_bin, axis=-1)

    def rows(pair_rows, left_rows, left_cols, pair_mask_rows, seq_mask_rows,
             asym_rows, nct_rows):
      # PDE.
      if lpaf.HEADS_COLS:
        left_rows, left_cols = half_logits(left_rows), half_logits(left_cols)
      distance_logits = left_rows + jnp.swapaxes(left_cols, -2, -3)
      distance_probs = jax.nn.softmax(distance_logits, axis=-1)
      pde = (
          jnp.sum(distance_probs * pde_bin_centers, axis=-1) * pair_mask_rows
      )
      # PAE.
      pae_logits = pae_linear(pae_ln(pair_rows.astype(jnp.float32)))
      pae_probs = jax.nn.softmax(pae_logits, axis=-1)
      pmb_rows = seq_mask_rows[:, None] * seq_mask_bool[None, :]
      pae = jnp.sum(pae_probs * pae_bin_centers, axis=-1) * pmb_rows
      # TM-adjusted PAE (global / interface).
      x = asym_id[None, :] == asym_rows[:, None]
      nit = num_chain_tokens[None, :] + nct_rows[:, None]
      nit -= x * (nit // 2)
      nit = nit * pmb_rows
      ngt = jnp.full(shape=pmb_rows.shape, fill_value=num_global)
      assert ngt.dtype == 'int32'
      assert nit.dtype == 'int32'
      return pde, pae, tm_term(ngt, pae_probs), tm_term(nit, pae_probs)

    pde, pae, apae_global, apae_interface = mapping.sharded_apply(
        rows, chunk, in_axes=(0, 0, 1, 0, 0, 0, 0), out_axes=0
    )(
        pair_act,
        left_distance_logits,
        left_distance_logits,
        pair_mask,
        seq_mask_bool,
        asym_id,
        num_chain_tokens,
    )
    average_pde = jnp.sum(pde, axis=[-2, -1]) / jnp.sum(pair_mask, axis=[-2, -1])
    return {
        'full_pde': pde,
        'average_pde': average_pde,
        'full_pae': pae,
        'tmscore_adjusted_pae_global': apae_global,
        'tmscore_adjusted_pae_interface': apae_interface,
    }

  def _get_tmscore_adjusted_pae(
      self,
      asym_id: jnp.ndarray,
      seq_mask: jnp.ndarray,
      pair_mask: jnp.ndarray,
      bin_centers: jnp.ndarray,
      pae_probs: jnp.ndarray,
  ):
    def get_tmscore_adjusted_pae(num_interface_tokens, bin_centers, pae_probs):
      # Clip to avoid negative/undefined d0.
      clipped_num_res = jnp.maximum(num_interface_tokens, 19)

      # Compute d_0(num_res) as defined by TM-score, eqn. (5) in
      # http://zhanglab.ccmb.med.umich.edu/papers/2004_3.pdf
      # Yang & Skolnick "Scoring function for automated
      # assessment of protein structure template quality" 2004.
      d0 = 1.24 * (clipped_num_res - 15) ** (1.0 / 3) - 1.8

      # Make compatible with [num_tokens, num_tokens, num_bins]
      d0 = d0[:, :, None]
      bin_centers = bin_centers[None, None, :]

      # TM-Score term for every bin.
      tm_per_bin = 1.0 / (1 + jnp.square(bin_centers) / jnp.square(d0))
      # E_distances tm(distance).
      predicted_tm_term = jnp.sum(pae_probs * tm_per_bin, axis=-1)
      return predicted_tm_term

    # Interface version
    x = asym_id[None, :] == asym_id[:, None]
    num_chain_tokens = jnp.sum(x * pair_mask, axis=-1)
    num_interface_tokens = num_chain_tokens[None, :] + num_chain_tokens[:, None]
    # Don't double-count within a single chain
    num_interface_tokens -= x * (num_interface_tokens // 2)
    num_interface_tokens = num_interface_tokens * pair_mask

    num_global_tokens = jnp.full(
        shape=pair_mask.shape, fill_value=seq_mask.sum()
    )

    assert num_global_tokens.dtype == 'int32'
    assert num_interface_tokens.dtype == 'int32'
    global_apae = get_tmscore_adjusted_pae(
        num_global_tokens, bin_centers, pae_probs
    )
    interface_apae = get_tmscore_adjusted_pae(
        num_interface_tokens, bin_centers, pae_probs
    )
    return global_apae, interface_apae
