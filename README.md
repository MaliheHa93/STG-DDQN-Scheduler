# Spatio-Temporal Graph DDQN for Vehicular Service Function Chains

This repository contains the Python simulator, STG-DDQN, Iterative VNF Migration (IM), and Dynamic Latency-Aware Partial Migration (DLAPM). It also includes the 20-seed study configuration, the three evaluated model checkpoints, the SUMO scenario generator, training code, and figure scripts.

## Installation

Use Python 3.12 on Linux or macOS. The study drivers use POSIX file locks and process groups.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e './simulator[sumo,test]'
python -m pytest simulator/tests
```

The original study used Eclipse SUMO 1.28.0. The Python package versions from the benchmark machine are recorded in `study/protocol.json`. To install the benchmark dependency versions, use `python -m pip install -r simulator/requirements-sumo-lock.txt` in the same environment.

## Evaluate a matched group

Generate the trace for seed 1111 at a maximum speed of 30 m/s and run all three methods on it.

```bash
python study/generate_traces.py --seeds 1111 --speeds 30
python study/run_study.py --phase quality --quality-workers 1 \
  --case n24_r0.1_v30_s1111_im \
  --case n24_r0.1_v30_s1111_dlapm \
  --case n24_r0.1_v30_s1111_stg_ddqn
```

The trace generator checks each CSV against its original SHA-256. To use existing CSVs, place them in `study/traces/speed_<m/s>/seed_<seed>/trace.csv` with their `trace.json` sidecar, or set `STG_TRACE_DIR` to the directory containing the speed folders. `study/protocol.json` lists the expected trace and checkpoint hashes.

## Reproduce the study

```bash
python study/generate_traces.py
python study/run_study.py --list-cases
python study/run_study.py --phase all --quality-workers 1
python study/run_study.py --validate-only
```

The full design contains 720 runs across 20 environment seeds, three algorithms, and 12 distinct physical conditions. Each run uses 600 seconds of warm-up and 3,600 seconds of measurement. The three trained STG-DDQN replicas are assigned to evaluation seeds in round-robin order. The 100 generated evaluation CSVs occupy about 7.24 GB combined, plus SUMO scenario and log files. The archive supplies the generator and checksums for those inputs.

Results are committed atomically in `study/runs/final_runs/` by default. Launching the same command again skips verified completed cases. An interrupted case starts again from its beginning. Set `STG_RUN_DIR` to select a separate run directory. The runtime phase executes one worker at a time and records the local execution environment. Timing measured on another machine is a separate set of measurements from the paper's Mac benchmark.

## Recreate the saved figures

```bash
python figures/plot_reference.py
```

`results/reference/` contains the reference results used for plotting. The traffic and mobility figures use 20 matched seeds. The saved runtime figure is a draft based on 17 complete matched seeds. Three of the 180 runtime cases were still pending in the reference snapshot.

## Train the model

The three released checkpoints allow evaluation without training. The [training instructions](training/README.md) cover the included warm-start weights and the three fine-tuning runs. Training uses a separate seed pool. The base trainer is in `simulator/stg_ddqn/train.py`.

`simulator/stg_ddqn/candidates.py` applies the paper's 32-action budget to the screened action set. It checks migration feasibility while filling that set for active requests.

## Release checks

The Python package builds as a wheel. The 106 simulator unit tests and eight reviewer-control tests passed. Two regenerated SUMO CSVs matched the original hashes. The three methods in the example above reproduced their saved non-timing metrics. The reference plotter regenerated 13 standalone plots and three composites. The training check verified the warm-start weights and loaded model parameters.
