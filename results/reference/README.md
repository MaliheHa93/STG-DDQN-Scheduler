# Compact reference data

| File | Contents |
|---|---|
| `quality_seed_results.csv` |600 N24 method/condition/seed outcomes for both quality sweeps;20 matched environment seeds per point |
| `quality_figure_means.csv` |198 figure-specific means and pointwise95% Student-t intervals across12 quality plots |
| `runtime_seed_results.csv` |153 timings from the same17 complete seeds at every method/node-count point |
| `runtime_group_means.csv` |Nine runtime means and pointwise95% Student-t intervals |
| `manifest.json` |Cohort identities, frozen-model allocation, source hashes, exclusions and incomplete-study status |

Quality uses three frozen warm-start fine-tuned model replicas allocated to
7/7/6 environment seeds. These are not20 independent training runs. Seeds
recur across sweep settings; intervals are pointwise, not simultaneous.

All scalar metric values are preserved from the validated exports. Counts and
denominators are retained to verify normalization. Absolute host paths,
machine-specific execution dictionaries and embedded provenance JSON were
removed. Checkpoint, trace, protocol and raw-result hashes remain available.
`schema_version=3` denotes the data format, not a three-seed cohort.

Runtime remains a descriptive draft:177/180 canonical runs completed. The
missing cases are DLAPM/seed606, DLAPM/seed1111 and STG-DDQN/seed1919 at48
nodes. These three seeds are excluded from all runtime groups. Their route
repair hit an operational stop timer; missingness may depend on difficulty.
No completed20-seed runtime result, p-value, final endpoint-family analysis,
or full-study completion is claimed. Quality figures still use all20 seeds.

These compact tables regenerate descriptive figures and interval estimates.
They do not replace the complete simulator outputs for a new simulation audit.
