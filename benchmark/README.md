# Benchmark v2: pre-registration

These files were fixed before any benchmark-v2 prediction was run (25 November 2026), so that the
targets, random seeds and analyses could not be chosen after seeing the results.

| File | Content |
| --- | --- |
| `ANALYSIS_PLAN.md` | tests, metrics, equivalence margins, statistical tests and decision rules |
| `seeds.tsv` | the 10 random model seeds (sets S0 and S1), drawn with Python `secrets` |
| `targets_protein_existing.tsv` | protein targets of the first benchmark (up to 6,784 tokens) |
| `targets_protein_new.tsv` | additional long protein targets (2,500–6,700 tokens) |
| `targets_ligand.tsv` | protein–ligand targets (one drug-like ligand each) |
| `targets_dna.tsv` | protein–DNA targets |

All targets are PDB entries released on or after 1 January 2023, after AlphaFold 3's training cutoff.
Any change to the plan after this date is recorded at the end of `ANALYSIS_PLAN.md`.
