"""Generate and verify the paper's SUMO trace CSVs with the frozen recipe."""

import argparse
import fcntl
import importlib.metadata
import json
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from study_common import (PYTHON, SEEDS, SIMULATOR, STUDY, TRACE_DIR, TRAINING_SEEDS,
                          trace_path, verify_inputs, verify_trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS + TRAINING_SEEDS, default=SEEDS)
    parser.add_argument("--speeds", type=int, nargs="+", choices=[10, 20, 30, 40, 50])
    parser.add_argument("--validate-only", action="store_true", help="Check the requested CSVs without generating traces")
    args = parser.parse_args()
    requested = sorted({(speed, seed) for seed in args.seeds for speed in
                        (args.speeds or ([30] if seed in TRAINING_SEEDS else [10, 20, 30, 40, 50]))})
    if any(seed in TRAINING_SEEDS and speed != 30 for speed, seed in requested):
        parser.error("Training traces use the 30 m/s speed cap")
    protocol = verify_inputs()
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    with (TRACE_DIR / ".generation.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = defaultdict(list)
        for speed, seed in requested:
            if trace_path(speed, seed).exists() or args.validate_only:
                verify_trace(speed, seed, protocol)
            else:
                pending[speed].append(seed)
        if pending:
            if importlib.metadata.version("eclipse-sumo") != "1.28.0":
                raise ValueError("The paper's trace generator requires Eclipse SUMO 1.28.0")
            config = json.loads((STUDY / "base_config.json").read_text())
            config["mobility"]["sumo_trace_pattern"] = str(TRACE_DIR / "speed_{speed}/seed_{seed}/trace.csv")
            environment = dict(os.environ, PYTHONPATH=str(SIMULATOR), OMP_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            with tempfile.TemporaryDirectory(prefix="stg-sumo-") as temp_dir:
                config_path = Path(temp_dir) / "trace_generation.json"
                config_path.write_text(json.dumps(config))
                for speed, seeds in pending.items():
                    subprocess.run([str(PYTHON), "-m", "stg_ddqn.sumo_scenario", "--config", str(config_path),
                                    "--speeds", str(speed), "--seeds", ",".join(map(str, seeds))],
                                   env=environment, check=True)
                    for seed in seeds:
                        verify_trace(speed, seed, protocol)
        print(f"Verified {len(requested)} trace CSVs against the paper's SHA-256 manifest.")


if __name__ == "__main__":
    main()
