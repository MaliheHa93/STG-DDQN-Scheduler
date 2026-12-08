"""One fresh evaluation, launched only by this study's orchestrator."""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
import sys
import time

from study_common import (OUT, ROOT, SIMULATOR, STUDY, REPLICA_MAPPING, RUNTIME_CONDITIONS,
                          atomic_json, case_config, case_name, config_digest, load_protocol,
                          phase_cases, runtime_identity, sha256, validate_row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", required=True, choices=["stg_ddqn", "im", "dlapm"])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--nodes", required=True, type=int)
    parser.add_argument("--rate", required=True, type=float)
    parser.add_argument("--speed", required=True, type=float)
    args = parser.parse_args()
    if os.environ.get("STG_STUDY_WORKER") != "reviewer_20_seed_frozen_v1":
        parser.error("Launch with run_study.py so runtime jobs cannot overlap quality workers")
    case = (args.nodes, args.rate, args.speed, args.seed, args.algorithm)
    if case not in phase_cases("quality") + phase_cases("runtime"):
        parser.error("Case is outside the frozen study protocol")
    sys.path.insert(0, str(SIMULATOR))
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from stg_ddqn.environment import STGEnvironment
    from stg_ddqn.runner import run_single
    from stg_ddqn.policies import make_policy
    from stg_ddqn.enhancement_controls import install_hybrid
    from stg_ddqn.experimental_fast_tier import FastTierCandidateGenerator

    protocol = load_protocol()
    # Operational diagnostics only: reveal a long Python interval without
    # changing any candidate budget, event ordering, action or reward.
    faulthandler.dump_traceback_later(600, repeat=True)
    cfg = case_config(case)
    replica = REPLICA_MAPPING[args.seed]
    checkpoint = protocol["checkpoints"][str(replica)]
    checkpoint_path = ROOT / checkpoint["path"]
    if args.algorithm == "stg_ddqn" and sha256(checkpoint_path) != checkpoint["sha256"]:
        raise ValueError("Frozen checkpoint hash mismatch")
    started = time.monotonic()
    cpu_started = time.process_time()
    policy = make_policy(args.algorithm, cfg, seed=args.seed + 10000,
                         checkpoint=checkpoint_path if args.algorithm == "stg_ddqn" else None,
                         training=False)
    environment = STGEnvironment(cfg, args.seed)
    if args.algorithm == "stg_ddqn":
        policy = install_hybrid(environment, policy)
    else:
        environment.candidate_generator = FastTierCandidateGenerator(cfg, environment.topology, environment,
                                                                       args.algorithm, None)
    name = case_name(case)

    def progress(env, frame, total):
        if frame % 600 == 0 or frame == total:
            print(json.dumps(dict(case=name, frame=frame, total=total,
                                  wall_s=round(time.monotonic() - started, 2),
                                  process_cpu_s=round(time.process_time() - cpu_started, 2))), flush=True)

    row, _, _ = run_single(cfg, args.algorithm, args.seed, policy=policy, environment=environment,
                          epoch_callback=progress)
    phase = "runtime" if case[:3] in RUNTIME_CONDITIONS else "quality"
    row.update(variant="fine_tuned_adaptive" if args.algorithm == "stg_ddqn" else args.algorithm,
               replica=replica if args.algorithm == "stg_ddqn" else None,
               checkpoint_path=checkpoint["path"] if args.algorithm == "stg_ddqn" else None,
               checkpoint_sha256=checkpoint["sha256"] if args.algorithm == "stg_ddqn" else None,
               wall_s=time.monotonic() - started, evaluation_phase=phase,
               runtime_chart_eligible=phase == "runtime", case_name=name,
               data_origin="portable_replication", config_digest=config_digest(cfg),
               study_protocol_sha256=sha256(STUDY / "protocol.json"),
               torch_version=torch.__version__, torch_num_threads=torch.get_num_threads(),
               torch_num_interop_threads=torch.get_num_interop_threads(),
               runtime_worker_limit=1 if phase == "runtime" else int(os.environ["STG_QUALITY_WORKERS"]),
               warmup_s=cfg["simulation"]["warmup_s"], measurement_s=cfg["simulation"]["measurement_s"],
               execution_identity=runtime_identity(), process_cpu_s=time.process_time() - cpu_started)
    for field in ["forecast_budget_exhaustions", "forecast_unknown_results", "maximum_forecast_expansions",
                  "risk_allowed", "skipped_inference"]:
        row[field] = getattr(policy, field, 0)
    validate_row(row, case, protocol)
    atomic_json(OUT / "final_runs" / f"{name}.json", row)
    faulthandler.cancel_dump_traceback_later()
    print(json.dumps(dict(complete=name, wall_s=row["wall_s"], phase=phase)), flush=True)


if __name__ == "__main__":
    main()
