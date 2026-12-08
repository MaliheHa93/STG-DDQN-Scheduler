"""Reproduce the three CPU warm-start adaptations used by the frozen study."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    def clean(item):
        if isinstance(item, float) and not math.isfinite(item):
            return None
        if isinstance(item, dict):
            return {key: clean(entry) for key, entry in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(entry) for entry in item]
        return item
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(value), indent=2) + "\n")
    temporary.replace(path)


def episode_config(base, trace_root, rate):
    cfg = deepcopy(base)
    cfg.pop("_config_path", None)
    cfg.pop("_config_dir", None)
    cfg["learning"].update(device="cpu", batch_size=16, replay_capacity=4096,
                           replay_warmup=64, epsilon_start=.1, epsilon_minimum=.05)
    cfg["traffic"]["arrival_rate_req_s"] = rate
    cfg["mobility"].update(maximum_speed_m_s=30, sumo_csv=None,
        sumo_trace_pattern=str(trace_root / "speed_{speed}/seed_{seed}/trace.csv"),
        training_trace_seeds=[10001, 20001, 30001], sumo_csv_by_speed={})
    cfg["simulation"].update(warmup_s=0, measurement_s=600, audit_temporary_blocking=False)
    cfg["enhancement"] = dict(adaptive_retention=True, reward_shaping=True)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica", type=int, choices=[731, 732, 733], default=731)
    parser.add_argument("--config", type=Path, default=ROOT / "study/base_config.json")
    parser.add_argument("--trace-root", type=Path, default=ROOT / "study/traces")
    parser.add_argument("--warm-start", type=Path,
                        default=HERE / "checkpoints/colab_continuation_stg_ddqn.pt")
    parser.add_argument("--output", type=Path, help="New directory; defaults to training/runs/replica_ID")
    parser.add_argument("--check-only", action="store_true",
                        help="Verify source/config/weights and load the model; do not simulate or write results")
    args = parser.parse_args()
    # Match the original process settings before importing numerical libraries.
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[key] = "1"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "simulator"))
    import torch
    from stg_ddqn.config import validate_config
    from stg_ddqn.enhancement_controls import install_hybrid
    from stg_ddqn.environment import STGEnvironment
    from stg_ddqn.mobility import resolve_sumo_run
    from stg_ddqn.neural import STGDDQNPolicy
    from stg_ddqn.runner import run_single
    from stg_ddqn.types import Transition

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    provenance = json.loads((HERE / "provenance.json").read_text())
    for filename, expected in provenance["simulator_source_sha256"].items():
        if sha256(ROOT / "simulator/stg_ddqn" / filename) != expected:
            raise ValueError(f"Simulator source differs from the fine-tuning snapshot: {filename}")
    if sha256(args.warm_start) != provenance["warm_start"]["sha256"]:
        raise ValueError("Warm-start checksum does not match the historical training input")
    base = json.loads(args.config.read_text())
    if (base["network"]["nodes"], base["network"]["physical_links"]) != (24, 43):
        raise ValueError("Historical fine-tuning requires the frozen 24-node/43-link configuration")
    cfg = episode_config(base, args.trace_root.resolve(), .4)
    validate_config(cfg)

    class ScheduledPolicy(STGDDQNPolicy):
        def observe(self, transition):
            if not self.training_enabled:
                return {}
            assert transition.observation.candidate_mask[transition.action_index]
            assert transition.next_observation is None or transition.next_observation.candidate_mask.any()
            self.replay.append(Transition(transition.observation.compact_copy(),
                int(transition.action_index), float(transition.reward),
                transition.next_observation.compact_copy() if transition.next_observation is not None else None,
                bool(transition.terminal)))
            self.arriving_transitions = getattr(self, "arriving_transitions", 0) + 1
            if len(self.replay) < int(self.cfg["learning"]["replay_warmup"]) or self.arriving_transitions % 8:
                return {}
            return {"loss": self._update()}

    model = ScheduledPolicy(cfg, seed=args.replica)
    model.load(args.warm_start)
    model.optimizer = torch.optim.Adam(model.online.parameters(), lr=float(cfg["learning"]["learning_rate"]))
    model.epsilon = .1
    model.update_count = 0

    def parameter_hash():
        return hashlib.sha256(b"".join(value.detach().cpu().numpy().tobytes()
                                      for value in model.online.parameters())).hexdigest()

    initial_hash = parameter_hash()
    if initial_hash != provenance["fine_tuning"]["initial_parameter_sha256"]:
        raise ValueError("Loaded online parameters differ from the historical warm start")
    trace_paths = {seed: args.trace_root / f"speed_30/seed_{seed}/trace.csv"
                   for seed in [10001, 20001, 30001]}
    if args.check_only:
        print(json.dumps(dict(status="source_config_and_model_load_passed", simulations_launched=False,
            replica=args.replica, warm_start_sha256=sha256(args.warm_start), initial_parameter_sha256=initial_hash,
            training_trace_files_present={str(seed): path.is_file() for seed, path in trace_paths.items()})))
        return
    for seed, path in trace_paths.items():
        if not path.is_file() or sha256(path) != provenance["training_trace_csv_sha256"][str(seed)]:
            raise ValueError(f"Missing or different historical training trace for seed {seed}; see training/README.md")
    output = args.output or HERE / "runs" / f"replica_{args.replica}"
    # The published evaluated checkpoints must remain separate from new training outputs.
    study = (ROOT / "study").resolve()
    if output.resolve().is_relative_to(study):
        raise ValueError("Choose a training output outside study/; published checkpoints remain frozen")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    group_initial = {name: {key: value.detach().cpu().clone()
        for key, value in model.online.state_dict().items() if name in key}
        for name in ["graph", "temporal", "q_network"]}
    write_json(output / "run_protocol.json", dict(replica=args.replica, episodes=3, seconds_per_episode=600,
        warm_start_sha256=sha256(args.warm_start), initial_parameter_sha256=initial_hash,
        simulator_source_sha256=provenance["simulator_source_sha256"], runner_sha256=sha256(__file__),
        base_config_sha256=sha256(args.config), training_trace_csv_sha256=provenance["training_trace_csv_sha256"],
        runtime_platform=platform.platform(), python_version=platform.python_version(),
        packages={name: importlib.metadata.version(name) for name in ["torch", "numpy", "PyYAML"]},
        purpose="Separate reproduction of warm-start fine-tuning; not a new canonical evaluation result"))
    for episode, (seed, rate) in enumerate([(10001, .4), (20001, .8), (30001, 1.)], 1):
        cfg = resolve_sumo_run(episode_config(base, args.trace_root.resolve(), rate), seed, True)
        model.cfg = cfg
        environment = STGEnvironment(cfg, seed + args.replica * 1_000_000)
        guard = install_hybrid(environment, model)

        def progress(env, frame, total):
            if frame % 60 == 0:
                print(json.dumps(dict(replica=args.replica, episode=episode, frame=frame,
                    updates=model.update_count, replay=len(model.replay),
                    wall_s=round(time.monotonic() - started, 2))), flush=True)

        row, _, _ = run_single(cfg, "stg_ddqn", seed, training=True, policy=guard,
                               environment=environment, epoch_callback=progress)
        model.save(output / f"adaptive_replica_{args.replica}_episode_{episode}.pt")
        write_json(output / f"train_episode_{episode}.json", row)
    final_hash = parameter_hash()
    if initial_hash == final_hash or model.update_count <= 0:
        raise RuntimeError("Fine-tuning did not update the online parameters")
    changed = {name: sum(not torch.equal(value, model.online.state_dict()[key].detach().cpu())
                        for key, value in values.items()) for name, values in group_initial.items()}
    checkpoint = output / f"adaptive_replica_{args.replica}.pt"
    model.save(checkpoint)
    write_json(output / "completion.json", dict(status="complete", replica=args.replica, episodes=3,
        seconds_per_episode=600, gradient_updates=model.update_count, changed_parameter_tensors=changed,
        initial_parameter_sha256=initial_hash, final_parameter_sha256=final_hash,
        checkpoint_sha256=sha256(checkpoint), training_only_trace_seeds=[10001, 20001, 30001],
        matches_historical_online_parameters=(final_hash == provenance["fine_tuning"]
            ["replicas"][str(args.replica)]["final_parameter_sha256"]),
        wall_s=time.monotonic() - started))
    print(json.dumps(dict(status="complete", replica=args.replica, output=str(output))), flush=True)


if __name__ == "__main__":
    main()
