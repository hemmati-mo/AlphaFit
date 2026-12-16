# Benchmark v2: pre-registered analysis plan

Fixed on 2026-11-25, before any benchmark-v2 prediction was run. Seeds: `seeds.tsv` (drawn the same day,
Python `secrets`). Targets: `targets_protein_new.tsv`, `targets_ligand.tsv`, `targets_dna.tsv` plus the
existing protein targets of up to 6,784 tokens (`results/phase3/bench/targets_*.tsv`, Plasmodium excluded).
Changes to this plan after results are seen will be listed at the end of this file with their reason.

## Question

Does AlphaFit change AlphaFold 3's predictions? (1) For inputs that fit in GPU memory, AlphaFit runs the
unmodified program: its output should be identical to original AF3 on the same GPU. (2) For inputs above
the original limit, AlphaFit's restructured computation should change predictions no more than AF3 itself
changes between GPUs, and far less than between random seeds.

## Configurations

GPUs are named by memory size: 24 GB (A30), 40 GB (A100 40 GB), 141 GB (H200); 8 GB and 16 GB are a
24 GB A30 with memory held back (the first benchmark used a 40 GB A100 for 8 GB; see Changes). AlphaFit runs in its default mode (`LPAF_MODE=fast`), exactly as a user
would. Every run: 5 seeds x 5 diffusion samples, default recycling, inputs padded to the next multiple of 128 tokens.

Reference GPU for original AF3: 40 GB for inputs of up to 3,072 tokens, 141 GB above.

| Test | Arm 1 | Arm 2 | Seeds | Inputs |
| --- | --- | --- | --- | --- |
| A identity | AlphaFit, GPU g | original AF3, same GPU g | S0 = S0 | below original AF3's limit on g (g = 24, 40 GB) |
| B hardware | original AF3, GPU g | original AF3, GPU h | S0 = S0 | fitting both (24 vs 40 GB, 40 vs 141 GB) |
| C AlphaFit alone | AlphaFit, reference GPU with memory capped (8 GB, 24 GB) | original AF3, reference GPU | S0 = S0 | up to AlphaFit's limit at the cap |
| D real use | AlphaFit on 8 / 16 / 24 / 40 GB | original AF3, reference GPU | S0 = S0 | up to AlphaFit's limit on each GPU |
| E seed control | original AF3, reference GPU | original AF3, reference GPU | S0 vs S1 | all |
| F distribution | AlphaFit on 8 / 16 / 24 / 40 GB | original AF3, reference GPU | S0 vs S1 | as D |

Target groups: proteins, protein-ligand, protein-DNA; analysed together and per group.

## Outcomes

Per model, against the deposited structure (OpenStructure): lDDT, TM-score (US-align), DockQ (complexes),
and for ligand targets lDDT-PLI and ligand RMSD. AF3 confidence: mean pLDDT, pTM, ipTM, ranking score,
`has_clash`. Model-to-model: TM-score and Cα RMSD between paired models (tests A-D only).

Unit of analysis: the target. For each target, run and seed, the top-ranked of the 5 samples is the
seed's prediction; a run's per-target value is the mean over its 5 seeds. All models are also reported.

## Analyses and decision rules

1. Test A: count of targets whose outputs (coordinates, confidences) are byte-identical. Claim
   "identical" only if all are.
2. Tests B, C, D (paired, same seeds): per-target |Δ| (mean over seeds of the paired top-model
   differences). Report median, 90th percentile and maximum per GPU and target group.
3. Equivalence (tests C, D, F): two one-sided t-tests on the per-target mean difference, margins ±0.02
   (lDDT, TM-score, DockQ, lDDT-PLI, pTM, ipTM), ±1 (mean pLDDT), ±0.5 Å (ligand RMSD); α = 0.05.
4. Relative to the control (F vs E): per-target |AlphaFit(S0) − AF3(S1)| vs |AF3(S0) − AF3(S1)|; one-sided
   Wilcoxon signed-rank test that AlphaFit's differences are larger (expected: not significant), and
   the ratio of medians with a bootstrap 95% CI.
5. Per-target distribution test (F): Mann-Whitney U on the 25 models per arm, Benjamini-Hochberg FDR 5%;
   report the number of targets with a significant difference (expected: about as many as for E).
6. Size dependence: regression of per-target |Δ| (tests C, D) on token count; report slope and 95% CI.
7. Ranking and clashes: fraction of seeds whose top-ranked sample index agrees (tests A-D); `has_clash`
   rate per arm.

Targets that fail in any arm for reasons other than memory are reported and excluded from that test only.

## Changes after this date

- 2026-11-25, before any benchmark-v2 prediction was run: the emulated 8 and 16 GB GPUs use a 24 GB A30
  instead of a 40 GB A100, because A30s are more available. The 8 GB token limits of original AF3 and
  AlphaFit are re-measured on the A30 to test whether emulated limits depend on the card. Token-limit
  measurements at 16 GB on PDB inputs (original AF3 and AlphaFit) are added; they are not part of
  tests A-F.
