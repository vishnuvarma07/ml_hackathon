# Annual airway and vessel forecast with gradient loss

This development experiment used the original rigid alignment and frozen eight-patient scoring setup. A separate local rigid translation improved automatic structure agreement on six of seven accepted cases. One proposed 12.21 mm shift exceeded the 4 mm cap. Independent landmarks are needed for alignment adoption.

Training used twelve frozen earlier/follow-up pairs, seed 42, batch one, AdamW at 5e-5 and 160 steps on CUDA. The candidate adds a weighted CT gradient agreement term to the existing boundary-weighted HU loss. Forecast inference used earlier CT alone.

CUDA smoke passed. Training took 16.3 seconds and peaked at 1939 MiB allocated. Checkpoint SHA-256 `1752836285342771eeac53bda15c0d82177566c2900f3ef83b37e99f5dc24586`.

Scored 8 of 8 eligible validation patients. All comparators were recomputed against the original target using the same 2 mm scoring rule. The first replay stopped on NIfTI affine round-off. The final run restored the verified float64 grid before replaying cached images. Structure metrics matched the archive and HU error agreed within 0.01 HU.

| Metric | N | Gradient loss | Boundary | Half strength | Annual | Copy-forward | Actual fine |
|---|---:|---:|---:|---:|---:|---:|---:|
| airways recall | 8 | 28.4% | 29.9% | 40.7% | 11.5% | 41.3% | 84.5% |
| airways precision | 8 | 48.3% | 49.5% | 48.4% | 43.4% | 47.2% | 89.4% |
| airways dice | 8 | 44.2% | 45.0% | 45.9% | 32.4% | 45.8% | 100.0% |
| vessels recall | 8 | 31.7% | 33.7% | 42.2% | 19.7% | 44.1% | 88.2% |
| vessels precision | 8 | 42.7% | 43.1% | 44.7% | 40.0% | 44.5% | 80.5% |
| vessels dice | 8 | 48.2% | 48.8% | 50.7% | 36.2% | 50.3% | 100.0% |
| HU mae_hu | 8 | 89.44 | 89.40 | 92.82 | 88.91 | 102.52 | 0.00 |

| Compared with copy-forward | Wins | Losses | Ties | Mean gain | Descriptive 95% interval |
|---|---:|---:|---:|---:|---:|
| airways recall | 0 | 8 | 0 | -12.8 pp | -17.4 pp to -8.3 pp |
| airways precision | 5 | 3 | 0 | +1.1 pp | -0.8 pp to +3.5 pp |
| airways dice | 6 | 2 | 0 | -1.6 pp | -5.9 pp to +1.1 pp |
| vessels recall | 0 | 8 | 0 | -12.3 pp | -15.9 pp to -9.0 pp |
| vessels precision | 1 | 7 | 0 | -1.9 pp | -4.0 pp to -0.0 pp |
| vessels dice | 2 | 6 | 0 | -2.2 pp | -4.2 pp to -0.5 pp |
| HU mae_hu | 8 | 0 | 0 | +13.08 HU | +9.67 HU to +16.30 HU |

Stretch targets are 75% airway recall, 70% vessel recall and 70% precision for both structures.
The candidate fell short of the patch promotion gate. Full-volume inference and seam scoring were not triggered.
The 96-patient confirmation and new-lesion reserves are outside this run.

Automatic follow-up masks and residual registration error limit branch-level interpretation. The local cases include matched slices and illustrative examples against the fine-grid automatic references.

The next experiment should verify local registration with reviewed landmarks and train a spatially selective residual model that preserves baseline branches in confirmed stable regions. A global gradient loss did not improve recall over the boundary forecast in this run.

Run `python -m src.validate_branch_alignment alignment`, then `python -m src.validate_branch_alignment forecast`, then `python -m src.report_branch_alignment`. Keep the raw images, local protocol and checkpoints off GitHub.
