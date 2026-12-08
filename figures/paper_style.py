"""Portable paper-style functions extracted from the verified unshaded plotter.

The plot_config.json records the original source hash. The only portability
changes replace fixed Times New Roman assertions with the explicitly selected
font family and supply inputs through configure(), rather than old workspace
paths. No simulator or evaluation worker is imported.
"""
from types import SimpleNamespace
import re
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.path import Path as MplPath
from matplotlib.ticker import AutoMinorLocator
from PIL import Image


def configure(rows, definitions, limits, styles, font_family):
    global ROWS, DEFINITIONS, PRIOR, STYLES, FONT_FAMILY, args, IS_CURRENT_EXPORT
    ROWS = rows
    DEFINITIONS = definitions
    PRIOR = {"plots": {name: {"y_limits": values} for name, values in limits.items()}}
    STYLES = styles
    FONT_FAMILY = font_family
    args = SimpleNamespace(expected_n=None)
    IS_CURRENT_EXPORT = False

def legend_collision_count(ax, legend):
    """Check every line segment and marker against a padded legend box."""
    box = legend.get_window_extent().expanded(1.025, 1.06)
    axes_box = ax.get_window_extent()
    if not axes_box.contains(box.x0, box.y0) or not axes_box.contains(box.x1, box.y1):
        return 100000
    count = 0
    for line in ax.lines:
        vertices = ax.transData.transform(np.column_stack([line.get_xdata(), line.get_ydata()]))
        margin = max(line.get_markersize() * ax.figure.dpi / 144, line.get_linewidth() * ax.figure.dpi / 72) + 2
        expanded = box.padded(margin)
        if MplPath(vertices).intersects_bbox(expanded, filled=False):
            count += 1
        count += sum((expanded.contains(*point) for point in vertices))
    return count

def place_legend(ax, name, compact=False):
    legend_handles, legend_labels = ax.get_legend_handles_labels()
    if compact:
        legend_labels = [label.replace('Dynamic Latency-Aware Partial Migration', 'Dynamic Latency-Aware\nPartial Migration') for label in legend_labels]
    if compact and name == 'Fig13_migration_traffic_revised':
        legend_labels = [label.replace('Spatio-Temporal Graph DDQN', 'Spatio-Temporal\nGraph DDQN') for label in legend_labels]
    central = name in {'Fig17_migration_mobility_revised', 'AMRC_component_canceled_revised', 'AMRC_component_completed_revised'}
    centers = [('center', (x, y)) for x in [0.5, 0.58, 0.42, 0.65, 0.35] for y in [0.5, 0.6, 0.4, 0.7, 0.3, 0.8, 0.2]]
    corners = [('upper right', (0.98, 0.98)), ('upper left', (0.02, 0.98)), ('lower right', (0.98, 0.02)), ('lower left', (0.02, 0.02))]
    middle_right = [('center right', (0.98, y)) for y in [0.51, 0.5, 0.52, 0.49, 0.53]] if compact else []
    compact_corners = [('upper left', (0.005, 0.995)), ('upper right', (0.995, 0.995)), ('lower left', (0.005, 0.005)), ('lower right', (0.995, 0.005))] if compact else []
    positions = middle_right + compact_corners + (centers + corners if central else corners + centers)
    if compact:
        positions += [('center right', (0.98, y)) for y in [0.48, 0.46, 0.44, 0.42, 0.38, 0.36, 0.55, 0.57, 0.59, 0.63, 0.67]]
    best = None
    for loc, anchor in positions:
        legend = ax.legend(legend_handles, legend_labels, loc=loc, bbox_to_anchor=anchor, framealpha=1.0, fontsize=8 if compact else 9.5, borderpad=0.2 if compact else 0.6, handlelength=1.2 if compact else 2.8, borderaxespad=0.2 if compact else 0.5, handletextpad=0.4 if compact else 0.8, labelspacing=0.1 if compact else 0.5)
        ax.figure.canvas.draw()
        count = legend_collision_count(ax, legend)
        legend.remove()
        if best is None or count < best[0]:
            best = (count, loc, anchor)
        if count == 0:
            break
    count, loc, anchor = best
    assert count == 0, (name, 'No collision-free internal legend', best)
    legend = ax.legend(legend_handles, legend_labels, loc=loc, bbox_to_anchor=anchor, framealpha=1.0, fontsize=8 if compact else 9.5, borderpad=0.2 if compact else 0.6, handlelength=1.2 if compact else 2.8, borderaxespad=0.2 if compact else 0.5, handletextpad=0.4 if compact else 0.8, labelspacing=0.1 if compact else 0.5)
    return {'placement': 'inside', 'curve_or_marker_collisions': int(count), 'legend_loc': loc, 'legend_anchor': list(anchor)}

def draw_panel(ax, name, title=None, shared_legend=False):
    _, mode, metric, ylabel, _ = DEFINITIONS[name]
    if name == 'Fig22_runtime_revised':
        ylabel = 'P95 timed decision-stage runtime (ms)'
    point_counts = {}
    seed_counts = set()
    for algorithm, label, color, marker in STYLES:
        records = sorted((r for r in ROWS if r['figure'] == name and r['algorithm'] == algorithm), key=lambda r: float(r['x']))
        assert records
        x = np.array([float(r['x']) for r in records])
        means = np.array([float(r['mean']) for r in records])
        assert len(np.unique(x)) == len(x)
        seed_counts.update((int(r['n']) for r in records))
        line, = ax.plot(x, means, label=label, color=color, marker=marker, lw=2.3, ms=6.5, mew=0.8, zorder=3)
        assert np.array_equal(line.get_xdata(), x)
        assert np.array_equal(line.get_ydata(), means)
        point_counts[algorithm] = len(x)
    assert seed_counts
    if args.expected_n is not None:
        assert seed_counts == {args.expected_n}, (name, seed_counts)
    ticks = {'traffic': [0.1, 0.2, 0.4, 0.6, 0.8, 1.0], 'mobility': [10, 20, 30, 40, 50], 'runtime': [12, 24, 48]}[mode]
    xlabel = {'traffic': 'Poisson SFC arrival rate (requests/s)', 'mobility': 'Maximum vehicle speed cap (m/s)', 'runtime': 'Number of fog nodes'}[mode]
    ax.set_xticks(ticks)
    if shared_legend:
        ylabel = ylabel.replace('Migration volume per admitted SFC (MB)', 'Migration volume per\nadmitted SFC (MB)')
        ylabel = ylabel.replace('Completed migrations per admitted SFC', 'Completed migrations\nper admitted SFC')
        ylabel = ylabel.replace('Canceled migrations per admitted SFC', 'Canceled migrations\nper admitted SFC')
        ylabel = ylabel.replace('P95 timed decision-stage runtime (ms)', 'P95 timed decision-stage\nruntime (ms)')
    ax.set_xlabel(xlabel, labelpad=4 if shared_legend else 9)
    ax.set_ylabel(ylabel, labelpad=5 if shared_legend else 10)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(which='major', color='#b8b8b8', lw=0.8, alpha=0.35)
    ax.grid(which='minor', color='#c8c8c8', lw=0.5, alpha=0.22)
    ax.set_axisbelow(True)
    ax.margins(x=0.025)
    old_limits = PRIOR['plots'][name]['y_limits']
    means = [float(value) for line in ax.lines for value in line.get_ydata()]
    limits = list(old_limits)
    if not IS_CURRENT_EXPORT:
        padding = 0.03 * max(old_limits[1] - old_limits[0], max(means) - min(means), 0.001)
        if min(means) < old_limits[0]:
            limits[0] = max(0, min(means) - padding) if min(means) >= 0 else min(means) - padding
        if max(means) > old_limits[1]:
            limits[1] = max(means) + padding
    ax.set_ylim(*limits)
    if name == 'Fig12_continuity_traffic_revised':
        ax.set_yticks(np.arange(90, 99, 2))
    panel_label = None
    if title:
        match = re.match('\\([a-z]\\)', title)
        panel_label = match.group(0) if match else None
    if panel_label:
        label = ax.annotate(panel_label, xy=(0.5, 0), xycoords='axes fraction', xytext=(0, -2), textcoords='offset points', ha='center', va='top', annotation_clip=False, fontsize=9 if shared_legend else 12)
        label.set_gid('panel_label')
    check = {'placement': 'shared above panels', 'curve_or_marker_collisions': 0} if shared_legend else place_legend(ax, name)
    assert len(ax.collections) == 0, (name, 'Unexpected filled collection')
    if not IS_CURRENT_EXPORT:
        assert min(means) >= limits[0] and max(means) <= limits[1], (name, means, limits)
    return {**check, 'x_limits': list(ax.get_xlim()), 'y_limits': list(ax.get_ylim()), 'previous_y_limits': old_limits, 'point_counts': point_counts, 'n_per_point': sorted(seed_counts), 'means_exactly_preserved': True, 'axis_limits_adjusted_for_new_means': limits != old_limits, 'all_mean_points_within_y_limits': bool(min(means) >= limits[0] and max(means) <= limits[1]), 'shaded_collections': len(ax.collections), 'font': FONT_FAMILY, 'rectangular_axes': True, 'descriptive_top_title': None, 'panel_label': panel_label, 'panel_label_position': 'centered below x-axis label, 2 pt gap' if panel_label else None}

def validate_save(fig, axes, path, shared_legend=None):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in axes:
        frame = ax.get_window_extent()
        xlabel = ax.xaxis.label.get_window_extent(renderer)
        for label in ax.texts:
            if label.get_gid() == 'panel_label':
                label.set_position((0, (xlabel.y0 - frame.y0) * 72 / fig.dpi - 2))
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_visible() and text.get_text():
            actual_font = font_manager.FontProperties(fname=font_manager.findfont(text.get_fontproperties(), fallback_to_default=False)).get_name()
            assert actual_font == FONT_FAMILY, actual_font
    for ax in axes:
        assert ax.get_window_extent().width > ax.get_window_extent().height
        if ax.get_legend() is not None:
            assert legend_collision_count(ax, ax.get_legend()) == 0
        assert not ax.get_title() and (not ax.get_title(loc='left')) and (not ax.get_title(loc='right'))
        artists = [ax.xaxis.label, ax.yaxis.label, ax.title, ax._left_title, ax.get_legend()]
        artists += list(ax.texts)
        artists += [tick.label1 for tick in ax.xaxis.get_major_ticks() if ax.get_xlim()[0] <= tick.get_loc() <= ax.get_xlim()[1]]
        artists += [tick.label1 for tick in ax.yaxis.get_major_ticks() if ax.get_ylim()[0] <= tick.get_loc() <= ax.get_ylim()[1]]
        for artist in artists:
            if artist is None:
                continue
            if not artist.get_visible():
                continue
            if isinstance(artist, matplotlib.text.Text) and (not artist.get_text()):
                continue
            box = artist.get_window_extent(renderer)
            assert box.x0 >= 0 and box.y0 >= 0 and (box.x1 <= width) and (box.y1 <= height), (path.name, artist, box.bounds, (width, height))
            if artist.get_gid() == 'panel_label':
                frame = ax.get_window_extent()
                xlabel = ax.xaxis.label.get_window_extent(renderer)
                assert abs((box.x0 + box.x1) / 2 - (frame.x0 + frame.x1) / 2) < 0.1, (path.name, 'panel label centre alignment')
                assert abs(xlabel.y0 - box.y1 - 2 * fig.dpi / 72) < 0.1, (path.name, 'panel label x-axis gap')
    if shared_legend is not None:
        box = shared_legend.get_window_extent(renderer)
        assert box.x0 >= 0 and box.y0 >= 0 and (box.x1 <= width) and (box.y1 <= height), (path.name, 'shared legend', box.bounds)
        for ax in axes:
            assert not box.overlaps(ax.get_window_extent()), (path.name, 'shared legend overlaps panel')
    fig.savefig(path, dpi=300)
    with Image.open(path) as im:
        assert im.size == (width, height)
        im.verify()
    return {'canvas_pixels': [width, height], 'dpi': 300, 'labels_within_canvas': True}
