"""Regenerate the unshaded reference paper figures without running simulations.

Quality uses n=20 environment seeds. Runtime remains a descriptive n=17 matched
complete-case draft from the incomplete 180-run runtime study.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

from analyze_reference import DEFAULT_RESULTS, load_reference, write_analysis

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=HERE / "generated")
    parser.add_argument("--scope", choices=["all", "quality", "runtime"], default="all")
    parser.add_argument("--mobility-panels", choices=[2, 4], type=int, default=4,
                        help="Four-panel diagnostic composite, or two-panel continuity/migration manuscript version.")
    parser.add_argument("--font-file", type=Path, help="Installed/licensed TTF or OTF to register; the font is not redistributed.")
    parser.add_argument("--font-family", default="Times New Roman",
                        help="Default paper font. An explicit alternative changes the style and is recorded in validation.")
    parser.add_argument("--check-only", action="store_true", help="Verify input hashes, cohorts and descriptive statistics without rendering or writing.")
    args = parser.parse_args()
    rows, computed, analysis = load_reference(args.results_dir)
    if args.check_only:
        print(json.dumps(analysis, indent=2))
        return

    # Keep font caches out of the repository and work from any current directory.
    cache = tempfile.TemporaryDirectory(prefix="stg-ddqn-plot-cache-")
    os.environ.setdefault("MPLCONFIGDIR", cache.name)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import paper_style

    if args.font_file:
        if not args.font_file.is_file():
            parser.error(f"Font file does not exist: {args.font_file}")
        font_manager.fontManager.addfont(str(args.font_file.resolve()))
        font_family = font_manager.FontProperties(fname=str(args.font_file.resolve())).get_name()
    else:
        for path in Path("/System/Library/Fonts/Supplemental").glob("Times New Roman*.ttf"):
            font_manager.fontManager.addfont(str(path))
        font_family = args.font_family
    try:
        font_path = font_manager.findfont(font_family, fallback_to_default=False)
    except ValueError:
        parser.error("Requested font is unavailable. Install Times New Roman or pass --font-file /path/font.ttf. "
                     "An explicit --font-family alternative is also supported and recorded.")
    font_family = font_manager.FontProperties(fname=font_path).get_name()

    config = json.loads((HERE / "plot_config.json").read_text())
    definitions = {point[0]: point for point in config["plot_definitions"]}
    paper_style.configure(rows, definitions, config["reference_y_limits"], config["styles"], font_family)
    plt.rcParams.update({
        "font.family": font_family, "font.size": 12, "axes.labelsize": 14,
        "axes.titlesize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
        "axes.linewidth": 1.2, "xtick.major.size": 5, "ytick.major.size": 5,
        "xtick.minor.size": 2.8, "ytick.minor.size": 2.8,
        "legend.fontsize": 9.5, "legend.frameon": True,
        "legend.edgecolor": "0.78", "legend.facecolor": "white",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": True, "axes.spines.right": True,
    })
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for folder in ["Plots", "Composites", "Statistics"]:
        (output / folder).mkdir(exist_ok=True)
    write_analysis(output / "Statistics", computed, analysis)
    quality_names = {point["figure"] for point in rows if point["mode"] != "runtime"}
    selected = [point[0] for point in config["plot_definitions"]
                if (args.scope in {"all", "quality"} and point[0] in quality_names)
                or (args.scope in {"all", "runtime"} and point[1] == "runtime")]
    validation = {"reference_analysis": analysis, "font_family": font_family,
                  "paper_font_preserved": font_family == "Times New Roman",
                  "scope": args.scope, "full_study_complete": False,
                  "runtime_status": "descriptive_draft_17_matched_complete_seeds",
                  "uncertainty": "Pointwise intervals retained in CSV; no shaded bands or p-values",
                  "individual_plots": {}, "composites": {}}
    for name in selected:
        fig = plt.figure(figsize=(10, 6.27), dpi=300)
        ax = fig.add_axes([.12, .15, .85, .815])
        check = paper_style.draw_panel(ax, name)
        check.update(paper_style.validate_save(fig, [ax], output / "Plots" / f"{name}.png"))
        validation["individual_plots"][name] = check
        plt.close(fig)

    specs = []
    if args.scope in {"all", "quality"}:
        specs.append(("Traffic_Composite.png", (7.16, 2.8),
            [[.09, .21, .38, .68], [.59, .21, .38, .68]],
            [("Fig12_continuity_traffic_revised", "(a)"), ("Fig13_migration_traffic_revised", "(b)")]))
        if args.mobility_panels == 4:
            specs.append(("Mobility_Composite.png", (7.16, 5),
                [[.104, .59, .366, .34], [.604, .59, .366, .34],
                 [.104, .105, .366, .34], [.604, .105, .366, .34]],
                [("Fig16_continuity_mobility_revised", "(a)"),
                 ("Fig17_migration_mobility_revised", "(b)"),
                 ("AMRC_component_completed_revised", "(c)"),
                 ("AMRC_component_canceled_revised", "(d)")]))
        else:
            specs.append(("Mobility_Composite.png", (7.16, 2.8),
                [[.09, .25, .38, .69], [.59, .25, .38, .69]],
                [("Fig16_continuity_mobility_revised", "(a)"),
                 ("Fig17_migration_mobility_revised", "(b)")]))
    if args.scope in {"all", "runtime"}:
        specs.append(("Runtime.png", (3.5, 2.8), [[.18, .19, .79, .70]],
                      [("Fig22_runtime_revised", None)]))
    for filename, size, positions, panel_specs in specs:
        with plt.rc_context({"font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
                             "xtick.labelsize": 8, "ytick.labelsize": 8,
                             "axes.linewidth": .8, "xtick.major.size": 3, "ytick.major.size": 3,
                             "xtick.minor.size": 1.8, "ytick.minor.size": 1.8}):
            fig = plt.figure(figsize=size, dpi=300)
            axes, panels = [], {}
            for position, (name, label) in zip(positions, panel_specs):
                ax = fig.add_axes(position)
                axes.append(ax)
                # The inherited argument name controls compact metric labels;
                # every final legend is placed separately inside its panel.
                panels[name] = paper_style.draw_panel(ax, name, label, shared_legend=True)
                for line in ax.lines:
                    line.set_linewidth(1.25)
                    line.set_markersize(3.5)
                    line.set_markeredgewidth(.5)
                panels[name].update(paper_style.place_legend(ax, name, compact=True))
            dimensions = paper_style.validate_save(fig, axes, output / "Composites" / filename)
            (output / "Plots" / filename).write_bytes((output / "Composites" / filename).read_bytes())
            validation["composites"][filename] = {**dimensions, "figure_inches": list(size),
                "axis_label_points": 8.5, "tick_points": 8, "legend_points": 8,
                "legend_position": "inside each panel", "panels": panels}
            plt.close(fig)
    (output / "Validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    (output / "STATUS.txt").write_text(
        "REFERENCE FIGURES: quality n=20; runtime descriptive draft n=17 matched complete seeds.\n"
        "Runtime has177/180 completed runs; no full-study completion or final endpoint-family claim.\n"
        "The same three missing-case seeds are excluded from every runtime group.\n"
        "No simulations, model training, shaded intervals, or p-values are produced by this command.\n")
    print(json.dumps({"output_dir": str(output), "standalone_figures": len(selected),
                      "composites": len(specs), "full_study_complete": False,
                      "runtime_n": 17, "quality_n": 20}, indent=2))
    cache.cleanup()


if __name__ == "__main__":
    main()
