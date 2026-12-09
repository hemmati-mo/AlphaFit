# Notice of origin and modifications

This repository contains a modified version of the **AlphaFold 3** source code
(https://github.com/google-deepmind/alphafold3, commit `6207434` of 19 May 2025, package version 3.0.1;
this commit is part of DeepMind's published history and of releases v3.0.2 and later),
© Google DeepMind, licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0
International licence (CC BY-NC-SA 4.0; see [LICENSE](LICENSE)).

The modifications ("AlphaFit") are © 2026 Mohammad Hemmati and Kourosh Zarringhalam, University of
Massachusetts Boston, and are distributed under the same licence, CC BY-NC-SA 4.0.

This repository does **not** contain AlphaFold 3 model parameters, genetic databases, or AlphaFold 3
outputs. AlphaFit is not an official Google product and is not affiliated with or endorsed by Google
DeepMind or Isomorphic Labs.

## New files

| File | Purpose |
| --- | --- |
| `src/alphafold3/model/lpaf.py` | run modes (`LPAF_MODE`) and options of the memory-saving code paths |
| `src/alphafold3/model/lpaf_plan.py` | GPU memory budget and compilation at the coarsest blocking level that fits |
| `src/alphafold3/model/lpaf_executor.py` | layer-by-layer execution of the trunk and confidence-head Pairformer |
| `NOTICE.md` | this file |

## Modified files

| File | Change |
| --- | --- |
| `run_alphafold.py` | run-mode setup; memory planning; staged execution (trunk, diffusion conditioning, diffusion sampling, confidence heads); host parking of the pair representation |
| `src/alphafold3/model/model.py` | entry points for the individual stages; diffusion conditioning and atom-pair logits computed once before the denoising loop; bfloat16 pair carry |
| `src/alphafold3/model/network/modules.py` | in-place, block-wise pair attention, pair transition and triangle multiplication; capped sharding per blocking level; row-wise outer-product-mean update |
| `src/alphafold3/model/network/evoformer.py` | row-blocked pair embedding; selection of individual sub-steps for the layer-by-layer executor |
| `src/alphafold3/model/network/template_modules.py` | template embedding in pieces for staged execution |
| `src/alphafold3/model/network/featurization.py` | relative-position encoding for a block of rows (row-blocked pair embedding) |
| `src/alphafold3/model/network/diffusion_head.py` | precomputed, row-blocked pair conditioning; diffusion samples processed in groups |
| `src/alphafold3/model/network/diffusion_transformer.py` | query-chunked attention with pair logits computed per block |
| `src/alphafold3/model/network/atom_cross_attention.py` | use of precomputed atom-transformer pair logits |
| `src/alphafold3/model/network/distogram_head.py` | row-blocked distogram logits |
| `src/alphafold3/model/network/confidence_head.py` | row-blocked confidence (PAE, PDE, TM) terms |
| `src/alphafold3/model/components/mapping.py` | helpers for in-place block updates and memory-layout pinning |
| `src/alphafold3/jax/attention/flash_attention.py` | optional kernel launch settings |
| `docker/Dockerfile` | memory settings for AlphaFit (no preallocation, platform allocator, `LPAF_MODE=fast`) |
| `README.md` | replaced by the AlphaFit README; the original is kept as `docs/alphafold3_README.md` |

AlphaFit's memory planning (`LPAF_MODE=fast`, the default) runs the unmodified AlphaFold 3 program
when it fits. With `LPAF_STOCK_STAGES=trunk,cond,diffusion,heads`, every stage runs original
AlphaFold 3 code.

All other files are unchanged from AlphaFold 3 commit `6207434`. The git history of this repository
contains Google DeepMind's published history up to that commit, followed by our commits.
