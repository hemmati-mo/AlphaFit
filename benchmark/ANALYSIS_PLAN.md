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

## Final design (2026-11-26, before any benchmark-v2 prediction; supersedes the configuration table above)

Groups: single protein (one chain), protein-protein (2-16 protein chains), ligand-protein, DNA-protein.
Phase 1 (single, protein-protein) runs first; phase 2 (ligand, DNA) starts on each GPU type when no
phase-1 run is waiting for it.

Targets: 5 per group and size bin. Bins (padded tokens) follow the measured limits, so each bin lies
entirely inside or outside every GPU x scenario cell: b1 <= original AF3 limit at 8 GB; b2 <= at 16 GB;
b3 <= at 24 GB; b4 <= unified memory at 8 GB; b5 from above the 40 GB limit to unified memory at 16 GB;
b6 <= AlphaFit at 16 GB; b7 <= unified memory at 24 GB; b8 from above AlphaFit at 24 GB to the 141 GB
limit. 8 and 16 GB limits are those measured on the A30 (`limits.json`). Where the PDB has fewer than 5
eligible entries in a bin, all eligible entries are used and the shortfall is reported. Targets with MSAs
from earlier selections are used first; the rest are drawn at random (fixed seed). The registry
(`targets.tsv`) is append-only; later additions are pre-declared here before they run.

Scenarios per target (S0 = 5 seeds, S1 = 5 other seeds, S0a = first S0 seed; 5 diffusion samples each):

| Scenario | GPUs | Inputs | Seeds |
| --- | --- | --- | --- |
| original AF3 | 8 (A30 capped), 16 (A30 capped), 24 (A30), 40 (A100), 141 GB (H200) | up to the GPU's original limit | S0 |
| original AF3, random-seed control | 141 GB | all | S1 |
| original AF3 + unified memory | 8, 16, 24, 40 GB | above the original limit, up to ~20 h per seed | S0a |
| AlphaFit (default mode) | 8, 16, 24, 40 GB | up to AlphaFit's limit | S0 |
| AlphaFit (default mode) | 141 GB | ~8 targets (identity check: runs the unmodified program) | S0 |
| AlphaFit, memory-saving path forced | 40 GB | up to the original 40 GB limit | S0 |
| unified memory | 141 GB | 3 targets above 3,072 tokens (identity check of the unified-memory recipe) | S0a |
| original AF3, repeated | 24, 40, 141 GB | 2 small targets (determinism) | S0a |

Comparisons: same seeds across GPUs and scenarios (all S0); AlphaFit vs original AF3 on the same card
(capped A30 vs uncapped A30; AlphaFit vs unified memory on the same GPU above the limit; forced path on
40 GB); random-seed control S0 vs S1 on 141 GB. Unit of analysis, metrics, margins and tests as above.
A run that exhausts GPU memory, or unified-memory time or host memory, is a result: larger inputs of the
same scenario and GPU are not run. Failed runs for other reasons are retried up to 3 times and reported.

## Changes after this date

- 2026-11-25, before any benchmark-v2 prediction was run: the emulated 8 and 16 GB GPUs use a 24 GB A30
  instead of a 40 GB A100, because A30s are more available. The 8 GB token limits of original AF3 and
  AlphaFit are re-measured on the A30 to test whether emulated limits depend on the card. Token-limit
  measurements at 16 GB on PDB inputs (original AF3 and AlphaFit) are added; they are not part of
  tests A-F.
- 2026-11-26, before any benchmark-v2 prediction was run: final design (section above) after discussion
  with the authors: four groups including single proteins; five GPU sizes x three scenarios; targets
  balanced per group and size bin; unified memory with one seed (it reproduces original AF3, so one seed
  serves as same-GPU reference and runtime measurement); AlphaFit on 141 GB as an identity check only;
  added checks (unified-memory identity above 3,072 tokens, forced memory-saving path on 40 GB, repeats).
- 2026-12-08, after the phase-1 (protein) predictions had been run and inspected: the agreement analyses
  exclude every complex for which original AF3's own predictions differ in chain arrangement (top-ranked
  models of different seeds on one GPU, the same seeds on two GPUs, or samples and seeds of the
  unified-memory reference runs). Two predictions differ in arrangement when, after optimal mapping of
  identical chains, the whole-complex Cα RMSD exceeds 5 Å and three times the RMSD of the worst-matching
  single chain. 15 of 40 complexes are excluded. Reason: for these complexes a difference between AlphaFit
  and AF3 cannot be told apart from AF3's own variation. The rule uses original AF3's outputs only. Capacity,
  runtime and byte-identity analyses keep all targets.
