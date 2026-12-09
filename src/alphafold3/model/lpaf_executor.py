# AlphaFit: op-level trunk executor (LPAF_EXECUTOR=1).
#
# The stock trunk is one XLA program (recycling fori_loop around the template
# module, a 4-layer MSA layer_stack and a 48-layer Pairformer layer_stack). In
# such large programs XLA keeps several extra pair-sized buffers (heap packing
# around while loops, copies at loop boundaries, the loop output). Here the
# same computation is driven from Python: every Pairformer / MSA-stack sub-step
# is its own small XLA program that receives the pair activation as a donated
# argument and returns it updated in place, so device memory is bounded by the
# largest single sub-step. The modules, parameters and per-op arithmetic are
# the stock ones (the `ops=` selector of Pair/EvoformerIteration runs the
# unchanged code of the selected sub-step); random keys are drawn in the stock
# order.

"""Op-level executor for the AF3 trunk (Evoformer recycling)."""

import os
import time

from alphafold3.model import feat_batch
from alphafold3.model import lpaf
from alphafold3.model import lpaf_plan
from alphafold3.model import model as model_lib
from alphafold3.model.components import utils
from alphafold3.model.network import evoformer as evoformer_network
from alphafold3.model.network import modules
import haiku as hk
import jax
import jax.numpy as jnp

GiB = 2**30
PAIR_OPS = ('tri_out', 'tri_in', 'attn_row', 'attn_col', 'transition')


class _Diffuser(hk.Module):
  """Scope with the stock Model name, so parameter paths match the weights."""

  def __init__(self):
    super().__init__(name='diffuser')

  def __call__(self, fn, *args):
    return fn(*args)


def _stack_prefix(params, module_name):
  """'.../__layer_stack_.../' prefix of the stacked parameters of a module."""
  for k in params:
    i = k.find('/' + module_name + '/')
    if i >= 0 and '__layer_stack' in k[:i]:
      return k[:i + 1]
  raise KeyError(f'no stacked parameters for {module_name}')


class _LazyLayers:
  """layers[l] -> parameters of layer l, sliced on access (last one cached)."""

  def __init__(self, ex, name, n):
    self.ex, self.name, self.n = ex, name, n
    self._l, self._p = None, None

  def __len__(self):
    return self.n

  def __getitem__(self, l):
    if l != self._l:
      self._p = None
      self._l, self._p = l, self.ex._slice_layer(self.name, l)  # pylint: disable=protected-access
    return self._p


class TrunkExecutor:
  """Runs the trunk stage ('embeddings, diffusion_key') op by op."""

  def __init__(self, config, params, device, compile_only=False):
    self.config = config
    self.gc = config.global_config
    self.params = params
    self.device = device
    self.compile_only = compile_only
    self.num_iter = config.num_recycles + 1
    self._compiled = {}
    self.mem = {}  # program name -> (temp, args, out, alias) bytes
    self.levels = {}  # program name -> planner level
    self.times = {}
    assert lpaf.BF16_PAIR_CARRY, 'executor requires LPAF_BF16_PAIR_CARRY=1'
    assert lpaf.EMBED_CHUNK, 'executor requires LPAF_EMBED_CHUNK'
    self._layer_params = {}
    for name in ('msa_stack', 'trunk_pairformer'):
      prefix = _stack_prefix(params, name)
      stacked = {k[len(prefix):]: v for k, v in params.items()
                 if k.startswith(prefix)}
      n = jax.tree.leaves(stacked)[0].shape[0]
      self._layer_params[name] = (stacked, n)

  # ------------------------------------------------------------------ programs
  def _segment_fn(self, segment):
    cfg, gc = self.config, self.gc

    def f(batch, *args):
      def inner():
        b = feat_batch.Batch.from_data_dict(batch)
        evo = evoformer_network.Evoformer(cfg.evoformer, gc)
        if segment == 'target_feat':
          return model_lib.create_target_feat_embedding(b, evo.config, gc)
        if segment == 'embed':
          prev_pair, target_feat = args
          return evo(b, {'pair': prev_pair}, target_feat, None,
                     segment='embed')
        if segment == 'template':
          pair, pair_mask, key = args
          return evo(b, None, None, key, segment='template',
                     seg_in=(pair, pair_mask))
        if segment == 'tmpl_query':
          pair, pair_mask, key = args
          return evo(b, None, None, key, segment='tmpl_query',
                     seg_in=(pair, pair_mask))
        if segment == 'tmpl_one':
          query_term, summed, t, pair_mask, key = args
          return evo(b, None, None, key, segment='tmpl_one',
                     seg_in=(query_term, summed, t, pair_mask))
        if segment == 'tmpl_out':
          pair, summed, pair_mask = args
          return evo(b, None, None, None, segment='tmpl_out',
                     seg_in=(pair, summed, pair_mask))
        if segment == 'msa_embed':
          target_feat, key = args
          return evo(b, None, target_feat, key, segment='msa_embed')
        if segment == 'single_init':
          prev_single, target_feat = args
          return evo(b, {'single': prev_single}, target_feat, None,
                     segment='single_init')
        raise ValueError(segment)
      return _Diffuser()(inner)

    return hk.transform(f).apply

  def _pairformer_fn(self, op):
    cfg, gc = self.config, self.gc

    def f(pair, pair_mask, single, seq_mask):
      with utils.bfloat16_context():
        pair, single = modules.PairFormerIteration(
            cfg.evoformer.pairformer, gc, with_single=True,
            name='trunk_pairformer',
        )(act=pair, pair_mask=pair_mask, single_act=single, seq_mask=seq_mask,
          ops=(op,))
      return single if op == 'single' else pair

    return hk.transform(f).apply

  def _msa_fn(self, op):
    cfg, gc = self.config, self.gc

    def f(msa, pair, msa_mask, pair_mask):
      with utils.bfloat16_context():
        out = modules.EvoformerIteration(
            cfg.evoformer.msa_stack, gc, name='msa_stack'
        )({'msa': msa, 'pair': pair}, {'msa': msa_mask, 'pair': pair_mask},
          ops=(op,))
      return (out['msa'], out['pair']) if op == 'msa' else out['pair']

    return hk.transform(f).apply

  def _call(self, name, make_fn, donate, *args):
    """Compiles (once per name) and runs one program; args[0] = params."""
    if os.environ.get('LPAF_EXEC_TRACE_ONLY'):  # CPU name/shape check only
      if name not in self._compiled:
        self._compiled[name] = (None, make_fn())
      return jax.eval_shape(self._compiled[name][1], *args)
    if name not in self._compiled:
      holder = {}

      def build():
        holder['fn'] = make_fn()
        return jax.jit(holder['fn'], donate_argnums=donate).lower(
            *args).compile()

      t0 = time.time()
      compiled, level = lpaf_plan.compile_fit(name, build, args)
      fn = holder['fn']
      self.levels[name] = level
      ma = compiled.memory_analysis()
      self.mem[name] = (ma.temp_size_in_bytes, ma.argument_size_in_bytes,
                        ma.output_size_in_bytes, ma.alias_size_in_bytes)
      tot = (ma.temp_size_in_bytes + ma.argument_size_in_bytes +
             ma.output_size_in_bytes - ma.alias_size_in_bytes)
      print(f'LPAF exec program {name:22s} compile {time.time() - t0:6.2f} s'
            f' temp={ma.temp_size_in_bytes / GiB:7.2f} args='
            f'{ma.argument_size_in_bytes / GiB:7.2f} out='
            f'{ma.output_size_in_bytes / GiB:7.2f} alias='
            f'{ma.alias_size_in_bytes / GiB:7.2f} total={tot / GiB:7.2f} GiB'
            f' level={level}',
            flush=True)
      self._compiled[name] = (compiled, fn)
    compiled, fn = self._compiled[name]
    if self.compile_only:
      return jax.eval_shape(fn, *args)
    return compiled(*args)

  def _slice_layer(self, name, l):
    stacked, _ = self._layer_params[name]
    if self.compile_only:
      return jax.tree.map(
          lambda x: jax.ShapeDtypeStruct(x.shape[1:], x.dtype), stacked)
    if not hasattr(self, '_slicer'):
      self._slicer = jax.jit(lambda t, i: jax.tree.map(lambda x: x[i], t))
    return self._slicer(stacked, l)

  def _templates(self, batch, pair, pair_mask, key):
    """Template module in pieces; the pair waits in host memory meanwhile."""
    p = self.params
    seg = lambda s: (lambda: self._segment_fn(s))  # pylint: disable=unnecessary-lambda-assignment
    query_term, key, subkey = self._call('tmpl_query', seg('tmpl_query'), (),
                                         p, None, batch, pair, pair_mask, key)
    park = (os.environ.get('LPAF_EXEC_PARK', '1') != '0'
            and isinstance(pair, jax.Array))
    if park:
      host_pair = jax.device_get(pair)
      pair.delete()
      del pair
    shape = query_term.shape
    if not isinstance(query_term, jax.Array):
      summed = jax.ShapeDtypeStruct(shape, query_term.dtype)
    else:
      summed = jax.device_put(jnp.zeros(shape, query_term.dtype), self.device)
    num_templates = batch['template_aatype'].shape[0]
    for t in range(num_templates):
      summed = self._call('tmpl_one', seg('tmpl_one'), (4,), p, None, batch,
                          query_term, summed, jnp.int32(t), pair_mask, subkey)
    del query_term
    if park:
      pair = jax.device_put(host_pair, self.device)
      del host_pair
    pair = self._call('tmpl_out', seg('tmpl_out'), (3,), p, None, batch, pair,
                      summed, pair_mask)
    return pair, key

  # ---------------------------------------------------------------------- rng
  @staticmethod
  def rng_keys(rng, num_templates, num_iter):
    """(model key, diffusion key) as drawn by the stock trunk.

    Haiku draws keys from one split chain (rng_reserve_size 1). Each
    hk.experimental.layer_stack call pops two keys (lifted init + per-layer
    keys). The trunk pops: the model key; the target-feature atom transformer
    stack (2); per recycle the template stack once per template, the MSA stack
    and the Pairformer stack (2 each). The diffusion key is the next one.
    Verified against the single-program trunk (LPAF_EXEC_COMPARE): pop 135 for
    4 templates and 11 iterations.
    """
    pops = int(os.environ.get(
        'LPAF_EXEC_RNG_POPS', 1 + 2 + num_iter * 2 * (num_templates + 2)))
    keys = hk.transform(
        lambda: [hk.next_rng_key() for _ in range(pops + 1)]
    ).apply({}, rng)
    return keys[0], keys[pops]

  # ---------------------------------------------------------------------- run
  def run(self, batch, rng):
    p = self.params
    cfg = self.config
    num_templates = batch['template_aatype'].shape[0]
    model_key, diffusion_key = self.rng_keys(rng, num_templates, self.num_iter)

    seg = lambda s: (lambda: self._segment_fn(s))  # pylint: disable=unnecessary-lambda-assignment
    target_feat = self._call('target_feat', seg('target_feat'), (), p, None,
                             batch)
    n = target_feat.shape[0]
    pc, sc = cfg.evoformer.pair_channel, cfg.evoformer.seq_channel
    seq_mask = self._call(
        'seq_mask',
        lambda: (lambda bt: feat_batch.Batch.from_data_dict(bt)
                 .token_features.mask.astype(jnp.bfloat16)),
        (), batch)
    if self.compile_only:
      pair = jax.ShapeDtypeStruct((n, n, pc), jnp.bfloat16)
      single = jax.ShapeDtypeStruct((n, sc), jnp.float32)
    else:
      pair = jax.device_put(jnp.zeros((n, n, pc), jnp.bfloat16), self.device)
      single = jax.device_put(jnp.zeros((n, sc), jnp.float32), self.device)

    key = model_key
    _, num_msa_layers = self._layer_params['msa_stack']
    _, num_pf_layers = self._layer_params['trunk_pairformer']
    # Layer parameters are sliced from the stacked weights when used (a
    # pre-sliced copy of every layer would duplicate them on the device).
    msa_layers = _LazyLayers(self, 'msa_stack', num_msa_layers)
    pf_layers = _LazyLayers(self, 'trunk_pairformer', num_pf_layers)
    t_start = time.time()
    for it in range(self.num_iter):
      t0 = time.time()
      key, subkey = jax.random.split(key)
      pair, pair_mask = self._call('embed', seg('embed'), (3,), p, None, batch,
                                   pair, target_feat)
      if os.environ.get('LPAF_EXEC_TEMPLATE_WHOLE'):
        pair, key2 = self._call('template', seg('template'), (3,), p, None,
                                batch, pair, pair_mask, subkey)
      else:
        pair, key2 = self._templates(batch, pair, pair_mask, subkey)
      msa, msa_mask = self._call('msa_embed', seg('msa_embed'), (), p, None,
                                 batch, target_feat, key2)
      for l in range(num_msa_layers):
        lp = msa_layers[l]
        msa, pair = self._call('msa:msa', lambda: self._msa_fn('msa'), (2, 3),
                               lp, None, msa, pair, msa_mask, pair_mask)
        for op in PAIR_OPS:
          pair = self._call(f'msa:{op}', lambda op=op: self._msa_fn(op), (3,),
                            lp, None, msa, pair, msa_mask, pair_mask)
      del msa, msa_mask
      single = self._call('single_init', seg('single_init'), (), p, None,
                          batch, single, target_feat)
      for l in range(num_pf_layers):
        lp = pf_layers[l]
        for op in PAIR_OPS:
          pair = self._call(f'pf:{op}', lambda op=op: self._pairformer_fn(op),
                            (2,), lp, None, pair, pair_mask, single, seq_mask)
        single = self._call('pf:single', lambda: self._pairformer_fn('single'),
                            (4,), lp, None, pair, pair_mask, single, seq_mask)
      single = self._call('single_f32',
                          lambda: (lambda x: x.astype(jnp.float32)), (), single)
      if not self.compile_only:
        jax.block_until_ready((pair, single))
        print(f'LPAF exec recycle {it} took {time.time() - t0:.2f} s',
              flush=True)
    if not self.compile_only:
      print(f'LPAF exec trunk took {time.time() - t_start:.2f} s', flush=True)
    self.report()
    embeddings = {'pair': pair, 'single': single, 'target_feat': target_feat}
    return embeddings, diffusion_key

  def report(self):
    if not self.mem:
      return
    tot = {k: t + a + o - al for k, (t, a, o, al) in self.mem.items()}
    k = max(tot, key=tot.get)
    print(f'LPAF exec max program total = {tot[k] / GiB:.2f} GiB ({k})',
          flush=True)


class HeadsExecutor(TrunkExecutor):
  """Heads stage op by op: per diffusion sample, the confidence head's
  Pairformer layers run as donated in-place programs; the trunk pair lives in
  host memory and is uploaded once per sample (stock reads it read-only for
  every sample). Stock evaluates the confidence head under a vmap over samples
  with batch size 1 (sharded_map); the per-sample programs here are vmapped
  the same way.
  """

  def __init__(self, config, params, device, compile_only=False):
    self.config = config
    self.gc = config.global_config
    self.params = params
    self.device = device
    self.compile_only = compile_only
    self._compiled = {}
    self.levels = {}
    self.mem = {}
    prefix = _stack_prefix(params, 'confidence_pairformer')
    stacked = {k[len(prefix):]: v for k, v in params.items()
               if k.startswith(prefix)}
    self._layer_params = {
        'confidence_pairformer': (stacked, jax.tree.leaves(stacked)[0].shape[0])
    }

  def _conf_fn(self, segment):
    cfg, gc = self.config, self.gc
    from alphafold3.model.network import confidence_head  # pylint: disable=g-import-not-at-top

    def head(batch, emb, pos, seg_in=None):
      def inner():
        b = feat_batch.Batch.from_data_dict(batch)
        return confidence_head.ConfidenceHead(cfg.heads.confidence, gc)(
            dense_atom_positions=pos,
            embeddings=emb,
            seq_mask=b.token_features.mask,
            token_atoms_to_pseudo_beta=(
                b.pseudo_beta_info.token_atoms_to_pseudo_beta),
            asym_id=b.token_features.asym_id,
            segment=segment,
            seg_in=seg_in,
        )
      return _Diffuser()(inner)

    apply = hk.transform(head).apply
    if segment == 'embed':
      def f(p, rng, batch, pair1, single, target_feat, pos1):
        def one(pair, pos):
          pair_act, single_act, _ = apply(
              p, rng, batch,
              {'pair': pair, 'single': single, 'target_feat': target_feat}, pos)
          return pair_act, single_act
        return jax.vmap(one)(pair1, pos1)
      return f

    def f(p, rng, batch, pair1, single1, pos1):  # segment == 'out'
      return jax.vmap(
          lambda pair, single, pos: apply(p, rng, batch, None, pos,
                                          seg_in=(pair, single))
      )(pair1, single1, pos1)
    return f

  def _conf_layer_fn(self, op):
    cfg, gc = self.config, self.gc

    def layer(pair, pair_mask, single, seq_mask):
      with utils.bfloat16_context():
        pair, single = modules.PairFormerIteration(
            cfg.heads.confidence.pairformer, gc, with_single=True,
            name='confidence_pairformer',
        )(act=pair, pair_mask=pair_mask, single_act=single, seq_mask=seq_mask,
          ops=(op,))
      return single if op == 'single' else pair

    apply = hk.transform(layer).apply

    def f(p, rng, pair1, pair_mask, single1, seq_mask):
      return jax.vmap(
          lambda pair, single: apply(p, rng, pair, pair_mask, single, seq_mask)
      )(pair1, single1)
    return f

  def _distogram_fn(self):
    cfg, gc = self.config, self.gc
    from alphafold3.model.network import distogram_head  # pylint: disable=g-import-not-at-top

    def f(batch, emb):
      def inner():
        b = feat_batch.Batch.from_data_dict(batch)
        return distogram_head.DistogramHead(cfg.heads.distogram, gc)(
            b, emb, return_distogram=cfg.return_distogram)
      return _Diffuser()(inner)
    return hk.transform(f).apply

  def run(self, batch, embeddings, host_pair, samples):
    """embeddings: single/target_feat on device; host_pair: numpy trunk pair."""
    p = self.params
    single, target_feat = embeddings['single'], embeddings['target_feat']
    positions = samples['atom_positions']
    num_samples = positions.shape[0]
    n = target_feat.shape[0]
    stacked, num_layers = self._layer_params['confidence_pairformer']
    layers = [self._slice_layer('confidence_pairformer', l)
              for l in range(num_layers)]
    pair_shape = (1,) + tuple(host_pair.shape)
    seq_mask = self._call(
        'conf_seq_mask',
        lambda: (lambda bt: feat_batch.Batch.from_data_dict(bt)
                 .token_features.mask), (), batch)
    pair_mask = self._call(
        'conf_pair_mask',
        lambda: (lambda m: (m.astype(jnp.bfloat16)[:, None] *
                            m.astype(jnp.bfloat16)[None, :]).astype(jnp.bfloat16)),
        (), seq_mask)
    outs = []
    for s in range(num_samples):
      t0 = time.time()
      if self.compile_only:
        pair1 = jax.ShapeDtypeStruct(pair_shape, host_pair.dtype)
        pos1 = jax.ShapeDtypeStruct((1,) + positions.shape[1:], positions.dtype)
      else:
        pair1 = jax.device_put(host_pair.reshape(pair_shape), self.device)
        pos1 = positions[s:s + 1]
      pair1, single1 = self._call('conf_embed', lambda: self._conf_fn('embed'),
                                  (3,), p, None, batch, pair1, single,
                                  target_feat, pos1)
      for l in range(num_layers):
        lp = layers[l]
        for op in PAIR_OPS:
          pair1 = self._call(f'conf:{op}',
                             lambda op=op: self._conf_layer_fn(op), (2,),
                             lp, None, pair1, pair_mask, single1, seq_mask)
        single1 = self._call('conf:single',
                             lambda: self._conf_layer_fn('single'), (4,),
                             lp, None, pair1, pair_mask, single1, seq_mask)
      out = self._call('conf_out', lambda: self._conf_fn('out'), (3,),
                       p, None, batch, pair1, single1, pos1)
      del pair1, single1
      outs.append(out)
      if not self.compile_only:
        jax.block_until_ready(out)
        print(f'LPAF exec heads sample {s} took {time.time() - t0:.2f} s',
              flush=True)
      if self.compile_only:
        outs = outs * num_samples
        break
    if self.compile_only:
      conf = jax.tree.map(
          lambda x: jax.ShapeDtypeStruct((num_samples,) + x.shape[1:], x.dtype),
          outs[0])
      pair = jax.ShapeDtypeStruct(tuple(host_pair.shape), host_pair.dtype)
    else:
      conf = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *outs)
      pair = jax.device_put(host_pair, self.device)
    del n, stacked
    emb = dict(embeddings, pair=pair)
    distogram = self._call('distogram', self._distogram_fn, (), p, None,
                           batch, emb)
    output = {
        'diffusion_samples': samples,
        'distogram': distogram,
        **conf,
    }
    if self.config.return_embeddings:
      output['single_embeddings'] = embeddings['single']
      output['pair_embeddings'] = pair.astype(jnp.float32)
    self.report()
    return output


def diffusion_pre_streamed(config, params, device, batch, host_pair,
                           compile_only=False):
  """Diffusion pair conditioning from a trunk pair held in host memory.

  Row blocks of the pair are uploaded one at a time; each block's outputs are
  written into donated device buffers (LayerNorm(pair cond) f32 and the atom
  pair conditioning), so the device never holds the trunk pair and the
  outputs at the same time. Each row is computed exactly as in the
  single-program precompute (same 256-row chunks).
  """
  n = host_pair.shape[0]
  base_block = int(os.environ.get('LPAF_EXEC_PRE_BLOCK', 256))
  apply = hk.transform(
      lambda b, e: model_lib.Model(config)(
          b, stage='diffusion_pre_rows', stage_inputs=e)).apply

  def prog(p, rng, bt, pair_rows, start, out_ln, out_atom):
    blk = apply(p, rng, bt, (pair_rows, start))
    return (
        jax.lax.dynamic_update_slice_in_dim(
            out_ln, blk['transformer_pair_act'], start, 0),
        jax.lax.dynamic_update_slice_in_dim(
            out_atom, blk['atom_trunk_pair_cond'], start, 0),
    )

  start_spec = jax.ShapeDtypeStruct((), jnp.int32)

  def rows_spec_for(block):
    return jax.ShapeDtypeStruct((block,) + tuple(host_pair.shape[1:]),
                                host_pair.dtype)

  out_shapes = jax.eval_shape(apply, params, None, batch,
                              (rows_spec_for(min(base_block, n)), start_spec))
  ln_spec = jax.ShapeDtypeStruct(
      (n,) + out_shapes['transformer_pair_act'].shape[1:],
      out_shapes['transformer_pair_act'].dtype)
  atom_spec = jax.ShapeDtypeStruct(
      (n,) + out_shapes['atom_trunk_pair_cond'].shape[1:],
      out_shapes['atom_trunk_pair_cond'].dtype)
  holder = {}

  def build():
    # Row block of the uploaded trunk pair; shrinks with the planner level.
    holder['block'] = block = min(max(base_block >> lpaf.LEVEL, 16), n)
    return jax.jit(prog, donate_argnums=(5, 6)).lower(
        params, None, batch, rows_spec_for(block), start_spec, ln_spec,
        atom_spec).compile()

  t0 = time.time()
  # The outputs and the uploaded row block are not on the device yet (abstract
  # specs here), so they count as live.
  compiled, level = lpaf_plan.compile_fit(
      'diffusion_pre_rows', build,
      (rows_spec_for(min(base_block, n)), ln_spec, atom_spec))
  block = holder['block']
  ma = compiled.memory_analysis()
  tot = (ma.temp_size_in_bytes + ma.argument_size_in_bytes +
         ma.output_size_in_bytes - ma.alias_size_in_bytes)
  print(f'LPAF exec program diffusion_pre_rows     compile '
        f'{time.time() - t0:6.2f} s temp={ma.temp_size_in_bytes / GiB:7.2f} '
        f'args={ma.argument_size_in_bytes / GiB:7.2f} '
        f'out={ma.output_size_in_bytes / GiB:7.2f} '
        f'alias={ma.alias_size_in_bytes / GiB:7.2f} total={tot / GiB:7.2f} GiB'
        f' level={level} block={block}',
        flush=True)
  if compile_only:
    return {'transformer_pair_act': ln_spec, 'atom_trunk_pair_cond': atom_spec}
  out_ln = jax.device_put(jnp.zeros(ln_spec.shape, ln_spec.dtype), device)
  out_atom = jax.device_put(jnp.zeros(atom_spec.shape, atom_spec.dtype), device)
  for i in range(-(-n // block)):
    start = min(i * block, n - block)  # last block clamped (same values)
    rows = jax.device_put(host_pair[start:start + block], device)
    out_ln, out_atom = compiled(params, None, batch, rows,
                                jnp.int32(start), out_ln, out_atom)
  return {'transformer_pair_act': out_ln, 'atom_trunk_pair_cond': out_atom}


def diffusion_pre_atom(config, params, device, batch, embeddings, pair_pre,
                       compile_only=False):
  """Atom transformer pair logits (LPAF_ATOM_PAIR_PRE) as one program; the
  [N, N, 16] atom trunk pair conditioning is released afterwards."""
  if not lpaf.ATOM_PAIR_PRE:
    return pair_pre
  apply = hk.transform(
      lambda b, e: model_lib.Model(config)(
          b, stage='diffusion_pre_atom', stage_inputs=e)).apply
  small = {'atom_trunk_pair_cond': pair_pre['atom_trunk_pair_cond']}

  def prog(p, rng, bt, emb, pre):
    out = apply(p, rng, bt, (emb, dict(pre, transformer_pair_act=None)))
    del out['transformer_pair_act']
    return out

  t0 = time.time()
  compiled, level = lpaf_plan.compile_fit(
      'diffusion_pre_atom',
      lambda: jax.jit(prog).lower(params, None, batch, embeddings, small
                                  ).compile(),
      (embeddings, small, pair_pre['transformer_pair_act']))
  ma = compiled.memory_analysis()
  tot = (ma.temp_size_in_bytes + ma.argument_size_in_bytes +
         ma.output_size_in_bytes - ma.alias_size_in_bytes)
  print(f'LPAF exec program diffusion_pre_atom     compile '
        f'{time.time() - t0:6.2f} s temp={ma.temp_size_in_bytes / GiB:7.2f} '
        f'args={ma.argument_size_in_bytes / GiB:7.2f} '
        f'out={ma.output_size_in_bytes / GiB:7.2f} total={tot / GiB:7.2f} GiB'
        f' level={level}', flush=True)
  # The transformer pair conditioning is not used here: if the program does
  # not fit next to it, it waits in host memory meanwhile (exact copy).
  park = not lpaf_plan.LAST_FITS
  if park:
    print('LPAF plan diffusion_pre_atom: parking the transformer pair '
          'conditioning in host memory', flush=True)
  if compile_only:
    out = jax.eval_shape(prog, params, None, batch, embeddings, small)
    return {'transformer_pair_act': pair_pre['transformer_pair_act'], **out}
  tpa = pair_pre['transformer_pair_act']
  if park:
    host_tpa = jax.device_get(tpa)
    tpa.delete()
  out = compiled(params, None, batch, embeddings, small)
  pair_pre['atom_trunk_pair_cond'].delete()
  if park:
    jax.block_until_ready(out)
    tpa = jax.device_put(host_tpa, device)
    del host_tpa
  return {'transformer_pair_act': tpa, **out}
