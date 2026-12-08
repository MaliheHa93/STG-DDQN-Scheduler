"""Recompute descriptive reference means and pointwise intervals; no simulation.

Quality curves use twenty matched environment seeds conditional on three
frozen replicas. Runtime is an incomplete-study draft using seventeen matched
complete seeds. This module does not run the gated final-study analysis.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE.parent / "results" / "reference"
ALGORITHMS = {"stg_ddqn", "im", "dlapm"}
FIELDS = ["figure", "mode", "x", "algorithm", "metric", "n", "mean", "ci95_low", "ci95_high"]


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def mean_ci(values):
    """Same seed-level Student-t estimator as the original paper analyzer."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Every point needs at least two finite observations")
    mean = float(values.mean())
    half = float(stats.t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, mean - half, mean + half


def assert_close(actual, expected, description, atol=1e-10):
    if not np.isclose(float(actual), float(expected), rtol=1e-12, atol=atol):
        raise ValueError(f"Reference mismatch: {description}: {actual} vs {expected}")


def validate_quality_rows(rows, manifest):
    if len(rows) != manifest["quality_seed_rows"]:
        raise ValueError("Quality row count differs from the reference manifest")
    expected_seeds = set(manifest["quality_environment_seeds"])
    groups = defaultdict(list)
    replica_by_seed = {}
    cases = set()
    for row in rows:
        if row["case_name"] in cases:
            raise ValueError("Duplicate quality case")
        cases.add(row["case_name"])
        seed = int(row["seed"])
        key = (int(row["network_nodes"]), float(row["arrival_rate_req_s"]),
               float(row["maximum_speed_m_s"]), row["algorithm"])
        groups[key].append(seed)
        if key[0] != 24 or row["algorithm"] not in ALGORITHMS:
            raise ValueError("Unexpected quality topology or algorithm")
        admitted, generated = float(row["admitted_requests"]), float(row["generated_requests"])
        resolved = float(row["continuity_resolved_requests"])
        if min(admitted, generated, resolved) <= 0:
            raise ValueError("Undefined per-request or continuity denominator")
        derived = {
            "acceptance_ratio_pct": 100 * admitted / generated,
            "continuity_satisfaction_ratio_pct": 100 * float(row["continuity_satisfied_requests"]) / resolved,
            "route_updates_per_admitted": float(row["route_update_count"]) / admitted,
            "completed_per_admitted": float(row["migration_count"]) / admitted,
            "canceled_per_admitted": float(row["canceled_migration_count"]) / admitted,
            "canceled_MB_per_admitted": float(row["canceled_transfer_total_mb"]) / admitted,
            "resolved_satisfied_generated_pct": 100 * float(row["continuity_satisfied_requests"]) / generated,
            "CRU_pct": .5 * (float(row["mean_cpu_utilization_pct"]) + float(row["mean_bandwidth_utilization_pct"])),
        }
        for metric, value in derived.items():
            assert_close(row[metric], value, f"{row['case_name']}/{metric}")
        if row["algorithm"] == "stg_ddqn":
            replica = int(float(row["replica"]))
            if seed in replica_by_seed and replica_by_seed[seed] != replica:
                raise ValueError("Model replica changes across reference conditions")
            replica_by_seed[seed] = replica
    if len(groups) != 30 or any(len(seeds) != 20 or set(seeds) != expected_seeds for seeds in groups.values()):
        raise ValueError("Expected thirty complete twenty-seed method/condition groups")
    counts = {str(key): value for key, value in Counter(replica_by_seed.values()).items()}
    if counts != manifest["replica_seed_counts"]:
        raise ValueError("Frozen replica allocation differs from 7/7/6")


def quality_means(rows, expected):
    result = []
    for point in expected:
        x = float(point["x"])
        if point["mode"] == "traffic":
            selected = [r for r in rows if float(r["maximum_speed_m_s"]) == 30
                        and float(r["arrival_rate_req_s"]) == x and r["algorithm"] == point["algorithm"]]
        elif point["mode"] == "mobility":
            selected = [r for r in rows if float(r["arrival_rate_req_s"]) == .4
                        and float(r["maximum_speed_m_s"]) == x and r["algorithm"] == point["algorithm"]]
        else:
            raise ValueError("Runtime must use the separate matched-runtime table")
        if len(selected) != 20 or len({r["seed"] for r in selected}) != 20 or int(point["n"]) != 20:
            raise ValueError("A quality point does not contain twenty distinct seeds")
        mean, low, high = mean_ci([float(r[point["metric"]]) for r in selected])
        for field, value in [("mean", mean), ("ci95_low", low), ("ci95_high", high)]:
            assert_close(point[field], value, f"{point['figure']}/{x}/{point['algorithm']}/{field}")
        result.append(dict(point, n=20, mean=mean, ci95_low=low, ci95_high=high))
    return result


def runtime_means(rows, expected, manifest):
    if len(rows) != 153 or len(expected) != 9:
        raise ValueError("Expected153 matched runtime runs and9 summary points")
    expected_seeds = set(manifest["runtime_matched_seeds"])
    groups = defaultdict(list)
    for row in rows:
        groups[(int(row["nodes"]), row["algorithm"])].append(row)
    if set(groups) != {(n, algorithm) for n in [12, 24, 48] for algorithm in ALGORITHMS}:
        raise ValueError("Unexpected runtime group coordinates")
    result = []
    for point in expected:
        selected = groups[(int(point["nodes"]), point["algorithm"])]
        if len(selected) != 17 or {int(r["seed"]) for r in selected} != expected_seeds or int(point["n"]) != 17:
            raise ValueError("Runtime groups do not use the same seventeen complete seeds")
        mean, low, high = mean_ci([float(r["p95_decision_runtime_ms"]) for r in selected])
        for field, value in [("mean_case_p95_ms", mean), ("ci95_low_ms", low), ("ci95_high_ms", high)]:
            assert_close(point[field], value, f"runtime/{point['nodes']}/{point['algorithm']}/{field}")
        result.append(dict(figure="Fig22_runtime_revised", mode="runtime", x=point["nodes"],
                           algorithm=point["algorithm"], metric="p95_decision_runtime_ms", n=17,
                           mean=mean, ci95_low=low, ci95_high=high))
    return result


def load_reference(results_dir=DEFAULT_RESULTS):
    results_dir = Path(results_dir).resolve()
    manifest = json.loads((results_dir / "manifest.json").read_text())
    for name, expected_hash in manifest["reference_file_sha256"].items():
        actual = hashlib.sha256((results_dir / name).read_bytes()).hexdigest()
        if actual != expected_hash:
            raise ValueError(f"Reference file checksum mismatch: {name}")
    quality_rows = read_csv(results_dir / "quality_seed_results.csv")
    quality_points = read_csv(results_dir / "quality_figure_means.csv")
    if len(quality_points) != 198 or len({r["figure"] for r in quality_points}) != 12:
        raise ValueError("Expected198 quality points across12 figures")
    validate_quality_rows(quality_rows, manifest)
    recomputed = quality_means(quality_rows, quality_points)
    runtime_points = runtime_means(read_csv(results_dir / "runtime_seed_results.csv"),
                                   read_csv(results_dir / "runtime_group_means.csv"), manifest)
    # Plot stored quality numbers exactly after independently verifying the
    # estimator. Runtime uses the same verified means/intervals from its table.
    runtime_stored = []
    for point in read_csv(results_dir / "runtime_group_means.csv"):
        runtime_stored.append(dict(figure="Fig22_runtime_revised", mode="runtime", x=point["nodes"],
            algorithm=point["algorithm"], metric="p95_decision_runtime_ms", n=point["n"],
            mean=point["mean_case_p95_ms"], ci95_low=point["ci95_low_ms"], ci95_high=point["ci95_high_ms"]))
    validation = dict(reference_checksums_verified=True, seed_level_statistics_recomputed=True,
        source_mean_and_interval_values_verified=True, quality_seed_rows=600, quality_points=198,
        quality_n_per_point=20, runtime_seed_rows=153, runtime_points=9, runtime_n_per_point=17,
        frozen_replica_seed_counts=manifest["replica_seed_counts"],
        runtime_status=manifest["runtime_status"], full_study_complete=False,
        p_values_produced=False, final_endpoint_family_analyzed=False)
    return quality_points + runtime_stored, recomputed + runtime_points, validation


def write_analysis(output_dir, computed, validation):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "Recomputed_Figure_Means_and_Intervals.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(computed)
    (output_dir / "Reference_Analysis_Validation.json").write_text(json.dumps(validation, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=HERE / "generated_stats")
    args = parser.parse_args()
    _, computed, validation = load_reference(args.results_dir)
    write_analysis(args.output_dir.resolve(), computed, validation)
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
