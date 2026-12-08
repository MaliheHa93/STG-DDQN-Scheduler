"""Matched study definitions and portable provenance checks."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parent
SIMULATOR = ROOT / "simulator"
OUT = Path(os.environ.get("STG_RUN_DIR", STUDY / "runs")).resolve()
TRACE_DIR = Path(os.environ.get("STG_TRACE_DIR", STUDY / "traces")).resolve()
PYTHON = Path(sys.executable)
SEEDS = [101 * index for index in range(1, 21)]
TRAINING_SEEDS = [10001, 20001, 30001]
ALGORITHMS = ["stg_ddqn", "im", "dlapm"]
REPLICA_MAPPING = {seed: 731 + index % 3 for index, seed in enumerate(SEEDS)}
TRAFFIC_CONDITIONS = [(24, rate, 30) for rate in [.1, .2, .4, .6, .8, 1.]]
MOBILITY_CONDITIONS = [(24, .4, speed) for speed in [10, 20, 30, 40, 50]]
RUNTIME_CONDITIONS = [(nodes, .4, 30) for nodes in [12, 24, 48]]
ALL_CONDITIONS = list(dict.fromkeys(TRAFFIC_CONDITIONS + MOBILITY_CONDITIONS + RUNTIME_CONDITIONS))
QUALITY_CONDITIONS = [condition for condition in ALL_CONDITIONS if condition not in RUNTIME_CONDITIONS]


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value):
    # Disabled optional audit diagnostics use NaN in the frozen simulator.
    # Required outcome metrics are checked for finiteness before result writes.
    def json_value(item):
        if isinstance(item, float) and not math.isfinite(item):
            return None
        if isinstance(item, dict):
            return {key: json_value(entry) for key, entry in item.items()}
        if isinstance(item, (list, tuple)):
            return [json_value(entry) for entry in item]
        return item

    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        json.dump(json_value(value), stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def case_name(case):
    nodes, rate, speed, seed, algorithm = case
    return f"n{nodes}_r{rate:g}_v{speed:g}_s{seed}_{algorithm}"


def phase_cases(phase):
    if phase == "quality":
        return [(n, r, v, seed, algorithm) for n, r, v in QUALITY_CONDITIONS
                for seed in SEEDS for algorithm in ALGORITHMS]
    if phase == "runtime":
        # Rotate method order within each matched group to reduce a fixed-order effect.
        cases = []
        for seed_index, seed in enumerate(SEEDS):
            for node_index, (n, r, v) in enumerate(RUNTIME_CONDITIONS):
                offset = (seed_index + node_index) % len(ALGORITHMS)
                methods = ALGORITHMS[offset:] + ALGORITHMS[:offset]
                cases.extend((n, r, v, seed, algorithm) for algorithm in methods)
        return cases
    raise ValueError(f"Unknown phase: {phase}")


def load_protocol():
    return json.loads((STUDY / "protocol.json").read_text())


def trace_key(speed, seed):
    return f"speed_{speed:g}/seed_{seed}"


def trace_path(speed, seed):
    return TRACE_DIR / trace_key(speed, seed) / "trace.csv"


def case_config(case):
    nodes, rate, speed, seed, _ = case
    cfg = json.loads((STUDY / "base_config.json").read_text())
    # CLI parsing and canonical protocol tuples must hash identically.
    cfg["traffic"]["arrival_rate_req_s"] = float(rate)
    cfg["mobility"]["maximum_speed_m_s"] = float(speed)
    cfg["network"]["nodes"] = nodes
    if nodes != 24:
        cfg["network"]["physical_links"] = max(nodes - 1, 2 * nodes - 5)
    mobility = cfg["mobility"]
    mobility["sumo_trace_pattern"] = str(TRACE_DIR / "speed_{speed}/seed_{seed}/trace.csv")
    mobility["trace_seed"] = seed
    mobility["sumo_csv"] = mobility["sumo_trace_pattern"].format(speed=f"{speed:g}", seed=seed)
    # Match the frozen resolver's numeric representation before hashing.
    mobility["required_duration_s"] = (float(cfg["simulation"]["warmup_s"])
                                      + float(cfg["simulation"]["measurement_s"]))
    return cfg


def config_digest(cfg):
    clean = deepcopy(cfg)
    mobility = clean["mobility"]
    for key in ("sumo_trace_pattern", "sumo_csv"):
        mobility.pop(key, None)
    return hashlib.sha256(json.dumps(clean, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()[:16]


def runtime_identity():
    return dict(runtime_platform=platform.platform(), python_version=platform.python_version(),
                processor=platform.processor(), cpu_count=os.cpu_count())


def verify_inputs(cases=()):
    protocol = load_protocol()
    for relative, expected in protocol["frozen_files_sha256"].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"Frozen file changed: {relative}")
    for checkpoint in protocol["checkpoints"].values():
        if sha256(ROOT / checkpoint["path"]) != checkpoint["sha256"]:
            raise ValueError(f"Checkpoint changed: {checkpoint['path']}")
    for speed, seed in sorted({(case[2], case[3]) for case in cases}):
        verify_trace(speed, seed, protocol)
    return protocol


def verify_trace(speed, seed, protocol):
    key = trace_key(speed, seed)
    reference = protocol["traces"].get(key) or protocol["training_traces"][key]
    path = trace_path(speed, seed)
    if not path.is_file():
        raise FileNotFoundError(f"Missing trace {path}. Run study/generate_traces.py --seeds {seed} --speeds {speed:g}.")
    if sha256(path) != reference["csv_sha256"]:
        raise ValueError(f"Trace CSV differs from the paper input: {key}")
    return reference


def validate_row(row, case, protocol=None):
    protocol = protocol or load_protocol()
    nodes, rate, speed, seed, algorithm = case
    expected = dict(network_nodes=nodes, arrival_rate_req_s=rate, maximum_speed_m_s=speed,
                    seed=seed, algorithm=algorithm, sumo_trace_seed=seed,
                    config_digest=config_digest(case_config(case)),
                    study_protocol_sha256=sha256(STUDY / "protocol.json"),
                    evaluation_phase="runtime" if (nodes, rate, speed) in RUNTIME_CONDITIONS else "quality",
                    data_origin="portable_replication")
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"{case_name(case)}: {key}={row.get(key)!r}, expected {value!r}")
    trace = protocol["traces"][trace_key(speed, seed)]
    if row["sumo_trace_sha256"] != trace["csv_sha256"]:
        raise ValueError(f"Trace hash mismatch: {case_name(case)}")
    if algorithm == "stg_ddqn":
        replica = REPLICA_MAPPING[seed]
        if row.get("replica") != replica or row.get("checkpoint_sha256") != protocol["checkpoints"][str(replica)]["sha256"]:
            raise ValueError(f"Frozen replica mismatch: {case_name(case)}")
    elif row.get("replica") is not None or row.get("checkpoint_sha256") is not None:
        raise ValueError(f"Baseline has an unexpected checkpoint: {case_name(case)}")
    for key in ["generated_requests", "admitted_requests", "blocked_requests",
                "continuity_resolved_requests", "continuity_satisfied_requests", "continuity_failed_requests",
                "active_excluded_requests", "acceptance_ratio_pct", "continuity_satisfaction_ratio_pct",
                "migration_mb_per_admitted_sfc", "p95_e2e_delay_ms", "p95_decision_runtime_ms", "wall_s"]:
        value = row.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {key}: {case_name(case)}")
    if row["generated_requests"] != row["admitted_requests"] + row["blocked_requests"]:
        raise ValueError(f"Request accounting mismatch: {case_name(case)}")
    if row["admitted_requests"] != row["continuity_resolved_requests"] + row["active_excluded_requests"]:
        raise ValueError(f"Resolution accounting mismatch: {case_name(case)}")
    if row["continuity_resolved_requests"] != row["continuity_satisfied_requests"] + row["continuity_failed_requests"]:
        raise ValueError(f"Continuity accounting mismatch: {case_name(case)}")


def completed_rows(protocol=None):
    protocol = protocol or load_protocol()
    rows = {}
    cases = phase_cases("quality") + phase_cases("runtime")
    expected = {case_name(case): case for case in cases}
    for path in (OUT / "final_runs").glob("*.json"):
        if path.stem not in expected:
            raise ValueError(f"Unexpected raw result: {path.name}")
        row = json.loads(path.read_text())
        validate_row(row, expected[path.stem], protocol)
        rows[path.stem] = row
    return rows


def validate_matched(rows, require_complete=False):
    groups = {}
    for row in rows.values():
        key = (row["network_nodes"], row["arrival_rate_req_s"], row["maximum_speed_m_s"], row["seed"])
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        # Individual row validation proves configuration equivalence through the
        # explicit scientific projection; raw digests retain cohort differences.
        for field in ["generated_requests", "sumo_trace_sha256"]:
            if len({row[field] for row in group}) != 1:
                raise ValueError(f"Matched-method disagreement in {field}: {key}")
        if len({row["algorithm"] for row in group}) != len(group):
            raise ValueError(f"Duplicate method in matched group: {key}")
        if require_complete and len(group) != 3:
            raise ValueError(f"Incomplete matched group: {key}")
    if require_complete and (len(rows) != 720 or len(groups) != 240):
        raise ValueError(f"Expected720 runs/240 matched groups, got {len(rows)}/{len(groups)}")
    return len(groups)
