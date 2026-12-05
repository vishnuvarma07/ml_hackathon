# Annual selective branch preservation trial

Learn2Reg publishes manual NLST registration landmarks. Exact series linkage to this trial was unverified. Automatic fork proposals and matched local views are available for review. The original rigid alignment was used for every forecast comparison. The prior capped translation improved both automatic structure distances on six of seven accepted cases.

Training mask checks accepted 18 of 18 annual pairs. 6 of the six new pairs passed. 0 verified training nodule regions met the coverage and 2 mm box-span change criterion. Exact-series linked nodule annotations were available for 0 validation regions. Actual change preservation requires independently annotated validation regions.

The loss added 0.5 times baseline CT error inside automatically matched stable branch voxels to the existing boundary-weighted HU forecast loss. Forecast inference used only the earlier CT. The expanded training roster also differs from the boundary checkpoint's roster.

CUDA smoke passed. Training took 14.6 seconds over 160 steps and used 1932 MiB peak allocation. Checkpoint SHA-256 `63428b6c2a84978cbfe3367ecea893cc61796cc9ebed5415b737fdea904a8053`.

Scored 8 of 8 annual validation patients.

| Metric | N | Candidate | Boundary | Half strength | Annual | Copy-forward | Wins/losses vs copy | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| airways recall | 8 | 42.2% | 29.9% | 40.7% | 11.5% | 41.3% | 3/5 | -0.5 pp to +3.4 pp |
| airways precision | 8 | 48.2% | 49.5% | 48.4% | 43.4% | 47.2% | 5/3 | +0.1 pp to +2.2 pp |
| airways dice | 8 | 46.0% | 45.0% | 45.9% | 32.4% | 45.8% | 7/1 | -0.3 pp to +0.8 pp |
| vessels recall | 8 | 42.5% | 33.7% | 42.2% | 19.7% | 44.1% | 0/8 | -2.7 pp to -0.9 pp |
| vessels precision | 8 | 44.9% | 43.1% | 44.7% | 40.0% | 44.5% | 5/3 | -0.2 pp to +1.0 pp |
| vessels dice | 8 | 50.7% | 48.8% | 50.7% | 36.2% | 50.3% | 7/1 | +0.1 pp to +0.6 pp |
| HU mae_hu | 8 | 95.66 | 89.40 | 92.82 | 88.91 | 102.52 | 8/0 | +5.37 HU to +8.48 HU |

Stretch goals are 75% airway recall, 70% vessel recall and 70% precision for each.
Full-volume evaluation requires credible change-region evidence and consistent gains across patients. The checkpoint is experimental.

AirRC reference comparison scored 3 recorded scans.
- Airways lateral recall 87.8%, lateral precision 96.8%, Dice 89.3%.
- Vessels lateral recall 96.0%, lateral precision 96.3%, Dice 92.7%.

Run `python -m src.selective_branch_trial`, `python -m src.score_airrc_expansion`, and `python -m src.report_selective_branch` from the repository root.
