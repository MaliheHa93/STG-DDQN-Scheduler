"""Run matched quality cases and serial runtime cases, with atomic results."""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import importlib.metadata
import json
import os
import signal
import subprocess
import threading
import time

from study_common import (OUT, PYTHON, STUDY, TRACE_DIR, atomic_json, case_name, completed_rows, phase_cases,
                          runtime_identity, sha256, validate_matched, validate_row, verify_inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["all", "quality", "runtime"], default="all")
    parser.add_argument("--quality-workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--validate-only", action="store_true", help="Verify all inputs and saved rows without simulations")
    parser.add_argument("--case-timeout-s", type=int, default=10800)
    parser.add_argument("--case", action="append", metavar="CASE_NAME", help="Run or validate only the named cases")
    parser.add_argument("--list-cases", action="store_true", help="Print all case names for the requested phase")
    args = parser.parse_args()
    phases = ["quality", "runtime"] if args.phase == "all" else [args.phase]
    catalog = {case_name(case): case for phase in phases for case in phase_cases(phase)}
    selected_names = set(args.case) if args.case else set(catalog)
    if selected_names - catalog.keys():
        parser.error("Unknown case for this phase: " + ", ".join(sorted(selected_names - catalog.keys())))
    if args.list_cases:
        print("\n".join(name for name in catalog if name in selected_names))
        return
    if args.case_timeout_s <= 0:
        parser.error("--case-timeout-s must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    (OUT / "final_runs").mkdir(exist_ok=True)
    with (OUT / ".study.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another orchestrator holds this study's lock; quality and runtime jobs cannot overlap")
        selected_cases = [case for name, case in catalog.items() if name in selected_names]
        protocol = verify_inputs(selected_cases)
        identity = runtime_identity()
        versions = {name: importlib.metadata.version(name) for name in protocol["package_versions"]}
        identity["package_versions"] = versions
        identity_path = OUT / "execution_environment.json"
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            raise ValueError("Runtime environment changed. Choose a new STG_RUN_DIR for this environment.")
        rows = completed_rows(protocol)
        validate_matched(rows, require_complete=len(rows) == 720)
        if args.validate_only:
            print(json.dumps(dict(validation="passed", saved_cases=len(rows), total_cases=720,
                                  simulations_launched=False)), flush=True)
            return
        atomic_json(identity_path, identity)
        started = time.monotonic()
        failed = None
        children = {}
        children_lock = threading.Lock()
        stopping = threading.Event()

        def interrupted(signum, frame):
            raise KeyboardInterrupt(f"Received signal{signum}")

        signal.signal(signal.SIGTERM, interrupted)

        def stop_children():
            stopping.set()
            with children_lock:
                for process in children.values():
                    if process.poll() is None:
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass

        def status(stage, phase=None, running=None):
            counts = {p: sum(row["evaluation_phase"] == p for row in rows.values()) for p in ["quality", "runtime"]}
            atomic_json(OUT / "progress.json", dict(stage=stage, active_phase=phase,
                final_cases=len(rows), total_cases=720, quality_completed=counts["quality"], quality_total=540,
                runtime_completed=counts["runtime"], runtime_total=180, quality_workers=args.quality_workers,
                runtime_workers=1, running_cases=running or [], wall_s_this_invocation=time.monotonic() - started,
                error=failed, invocation_pid=os.getpid(), runtime_identity=identity))

        def run(case, phase):
            if stopping.is_set():
                raise RuntimeError("Study is stopping")
            name = case_name(case)
            n, rate, speed, seed, algorithm = case
            command = [str(PYTHON), str(STUDY / "run_case.py"), "--algorithm", algorithm,
                       "--seed", str(seed), "--nodes", str(n), "--rate", str(rate), "--speed", str(speed)]
            environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONHASHSEED="0",
                MPLCONFIGDIR=str(OUT / "runtime_cache"), STG_STUDY_WORKER="reviewer_20_seed_frozen_v1",
                STG_RUN_DIR=str(OUT), STG_TRACE_DIR=str(TRACE_DIR),
                STG_QUALITY_WORKERS=str(args.quality_workers),
                STG_RUNTIME_CONTEXT=f"reviewer_20_seed_2026_12_01_{phase}")
            with (OUT / "logs" / f"{name}.log").open("a") as log:
                log.write(json.dumps(dict(command=command, phase=phase, started_unix_s=time.time())) + "\n")
                log.flush()
                process = subprocess.Popen(command, cwd=OUT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                with children_lock:
                    children[process.pid] = process
                    if stopping.is_set():
                        os.killpg(process.pid, signal.SIGTERM)
                try:
                    returncode = process.wait(timeout=args.case_timeout_s)
                except BaseException:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    raise
                finally:
                    with children_lock:
                        children.pop(process.pid, None)
            if returncode:
                raise RuntimeError(f"{name} exited{returncode}; inspect logs/{name}.log")
            path = OUT / "final_runs" / f"{name}.json"
            row = json.loads(path.read_text())
            validate_row(row, case, protocol)
            return name, row

        try:
            for phase in phases:
                remaining = [case for case in phase_cases(phase)
                             if case_name(case) in selected_names and case_name(case) not in rows]
                workers = args.quality_workers if phase == "quality" else 1
                status("running", phase)
                print(json.dumps(dict(phase=phase, remaining=len(remaining), workers=workers)), flush=True)
                # The pool fully joins before the serial runtime pool is created.
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                    pending = {executor.submit(run, case, phase): case for case in remaining}
                    try:
                        while pending:
                            done, _ = concurrent.futures.wait(pending, timeout=20,
                                                              return_when=concurrent.futures.FIRST_COMPLETED)
                            for future in done:
                                case = pending.pop(future)
                                name, row = future.result()
                                rows[name] = row
                                validate_matched(rows)
                                print(json.dumps(dict(completed=name, final_cases=len(rows), total_cases=720,
                                                      case_wall_s=row["wall_s"], phase=phase)), flush=True)
                            status("running", phase, [case_name(case) for future, case in pending.items() if future.running()])
                    except BaseException:
                        for future in pending:
                            future.cancel()
                        stop_children()
                        raise
            verify_inputs(selected_cases)
            rows = completed_rows(protocol)
            group_count = validate_matched(rows, require_complete=len(rows) == 720)
            sources = {name: dict(path=str(OUT / "final_runs" / f"{name}.json"),
                                  sha256=sha256(OUT / "final_runs" / f"{name}.json"),
                                  kind="portable_replication",
                                  raw_protocol_sha256=row["study_protocol_sha256"], phase=row["evaluation_phase"])
                       for name, row in rows.items()}
            atomic_json(OUT / "case_sources.json", sources)
            atomic_json(OUT / "Validation.json", dict(distinct_final_runs=len(rows), expected_final_runs=720,
                complete=len(rows) == 720, matched_groups=group_count, trace_and_generated_request_pairing=True,
                request_accounting=True, frozen_source_and_checkpoint_hashes=True,
                fresh_results_only=True, runtime_rows=sum(row["evaluation_phase"] == "runtime" for row in rows.values()),
                environment_seeds=protocol["seeds"], frozen_model_replicas=[731, 732, 733],
                replication_scope=protocol["replication_scope"]))
            status("complete" if len(rows) == 720 else "phase_complete")
            print(json.dumps(dict(stage="complete" if len(rows) == 720 else "phase_complete",
                                  final_cases=len(rows), total_cases=720)), flush=True)
        except BaseException as exc:
            failed = f"{type(exc).__name__}: {exc}"
            # Include any workers that finished successfully while the pool joined.
            rows = completed_rows(protocol)
            status("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
            raise


if __name__ == "__main__":
    main()
