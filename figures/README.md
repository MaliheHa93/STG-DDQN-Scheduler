# Reproduce reference figures

These commands analyze the supplied seed-level reference tables and redraw the
paper plots. They do not train a model, run SUMO, or complete the unfinished
runtime study. Paths are resolved relative to the scripts, so commands work
from any current directory.

```sh
python -m pip install -r figures/requirements.txt
python figures/plot_reference.py --check-only
python figures/plot_reference.py --output-dir figures/generated
```

The default rendering contains twelve quality plots with **20 environment
seeds per point**, a separate runtime plot with **17 matched complete seeds
per point**, and traffic, mobility, and runtime composites. The source
statistics and validation files keep the cohorts distinct. All plots use
unshaded means, solid lines, circle/square/triangle markers, major/minor grids,
and full algorithm names inside each panel. Composite panel letters are
centered below the x-axis labels; there are no descriptive top headings.

The four-panel mobility composite also shows completed and canceled migration
counts. Use the two-panel continuity/migration version when required by the
manuscript:

```sh
python figures/plot_reference.py --mobility-panels 2 --output-dir figures/generated_two_panel
```

Other options are `--scope quality`, `--scope runtime`, and `--results-dir PATH`.
The results directory must provide the documented reference schema and checksum
manifest. For statistics without rendering:

```sh
python figures/analyze_reference.py --output-dir figures/generated_stats
```

Times New Roman is the default paper font. It is not redistributed. Install a
licensed copy or supply `--font-file /path/to/TimesNewRoman.ttf`. If unavailable,
the plotter stops with instructions. An explicit alternative such as
`--font-family "Liberation Serif"` is supported and recorded as a style change.

The output includes `Plots/`, `Composites/`, `Statistics/`, `Validation.json`,
and `STATUS.txt`. Statistics are recomputed from all600 N24 quality-curve
outcomes and153 matched runtime outcomes, and compared with the supplied
summary tables. The quality cohort includes the shared N24/0.4req/s/30m/s
condition once. It is not600 additional simulations. Quality and runtime
tables overlap at that condition and must not be added as independent runs.

The rendering functions in `paper_style.py` come from the verified December2
paper plotter; `plot_config.json` records its source hash. Portable inputs
replace dependencies on old workspace directories.

**Runtime remains incomplete:**177 of180 runs completed. Three48-node cases
stopped during automatic route repair. The same three seeds are excluded from
every method/node group, leaving17 matched seeds and153 timings. Missingness
may depend on workload difficulty. The runtime curve is a descriptive
completed-case draft. It measures the mean of per-run P95 decision-stage
durations, excluding automatic route repair and selected-action application.
No p-values or final endpoint-family analysis are produced here.
