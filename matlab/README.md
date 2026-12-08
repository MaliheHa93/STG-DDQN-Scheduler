MATLAB is optional. Simulation and statistical analysis are performed in Python. These renderers require MATLAB R2020a or newer and use base MATLAB plotting functions; MATLAB and font files are not included.

For the release analysis format, use:

```matlab
addpath('matlab');
render_figure_table('figures/generated/Statistics/Recomputed_Figure_Means_and_Intervals.csv', 'generated/matlab', false);
```

`render_figure_table.m` reads the supplied `figure,mode,x,algorithm,metric,n,mean,ci95_low,ci95_high` columns and exports one square PNG and vector PDF per figure identifier. It preserves means and supplied intervals, never smooths or resamples, and does not reject legitimate flat, overlapping or zero-valued curves. The default shows mean lines without shaded bands. Set the third argument to `true` for the supplied confidence-interval error bars. Times New Roman uses an installed font; legend placement and final publication layout must be checked visually on the user's installation.

The following four files are copied unchanged from the earlier repository MATLAB helpers:

| File | Expected input | Scope |
| --- | --- | --- |
| `render_sumo_results.m` | `evaluation_raw.csv` and long `evaluation_summary.csv` inside one results directory | Earlier SUMO workflow; requires SUMO provenance columns in raw rows. |
| `plot_paper_results.m` | Long `evaluation_summary.csv` | Legacy four-panel plotting and historical validation rules. It requires at least four operating points, so it is unsuitable for the current three-point runtime sweep. |
| `plot_revision_diagnostics.m` | Long `evaluation_summary.csv` | Earlier diagnostic metrics. |
| `plot_revision_study.m` | Long study `evaluation_summary.csv` | Earlier independently trained policy-variant studies; not the fixed-three-replica environment-seed cohort. |

Their legacy long-summary schema is `experiment,x_value,algorithm,metric,n,mean,ci95_low,ci95_high`, with sweep names including `traffic`, `mobility` and `scalability`. This differs from the release figure-table schema; the files are not interchangeable. Old helper comments mentioning bundled validation results describe their original distribution. No historical results are bundled here.

The earlier SUMO helper's provenance text assumes one policy for main sweeps and independent training replicates for extension studies. Those assumptions must not be used to describe the current matched environment-seed study conditional on three frozen replicas. Prefer `render_figure_table` for its analysis table.

MATLAB execution has not been validated in this release staging environment. Source inspection/static syntax checking, when reported, is distinct from running MATLAB. The Python figure-generation path remains the authoritative source for the manuscript's exact composite layout, legends and filenames.
