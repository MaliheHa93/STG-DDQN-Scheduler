# Reproduce the warm-start fine-tuning

The published evaluation uses three fixed adapted models, not twenty independently trained models. Each adaptation starts from the same supplied `checkpoints/colab_continuation_stg_ddqn.pt`. The original three final adapted checkpoints are distributed under `../study/checkpoints/`; this script writes separate reproduction outputs.

From the repository root, install the repository dependencies, then generate the three training-only SUMO inputs:

```bash
python study/generate_traces.py --seeds 10001 20001 30001 --speeds 30
python training/fine_tune.py --check-only
python training/fine_tune.py --replica 731
python training/fine_tune.py --replica 732
python training/fine_tune.py --replica 733
```

The default layout is `study/base_config.json`, `simulator/stg_ddqn/`, and `study/traces/speed_30/seed_SEED/trace.csv`. Use `--config`, `--trace-root`, or `--warm-start` to relocate these inputs. Run `python training/fine_tune.py --help` for the interface. `--check-only` loads the model and checks configuration/source/weight identity without launching simulation or writing results; it reports trace-file presence but does not validate missing traces. Actual training requires all three historical CSV checksums in `provenance.json`.

The recipe follows the original `STG_Enhancement_Study_2026_11_23/run_case.py`:

- CPU execution with one numerical-library thread; replica RNG seeds 731, 732, and 733.
- Three consecutive 600-second episodes, with no warm-up: training trace seeds 10001, 20001, 30001 at arrival rates 0.4, 0.8, 1.0 requests/s, respectively; 24 fog nodes, 43 physical links and a 30 m/s speed cap.
- A fresh Adam optimizer after loading the original weights; learning rate from the frozen base configuration. Replay capacity 4096, replay warm-up 64, minibatch size 16, and one update per eight delivered transitions after warm-up. Replay, optimizer and exploration continue across episodes. Initial epsilon 0.1 and minimum epsilon 0.05; the original decay remains in the simulator.
- Adaptive retention and reward shaping enabled during fine-tuning; the same hybrid feasibility/behavior masks used in observation and replay construction. Environment RNG seed is the training trace seed plus the replica ID multiplied by one million.
- The final episode is retained without selection on evaluation results. The historical update counts were 1756, 1793 and 1759; all three runs changed graph, temporal and Q-network parameters. Expected online-parameter hashes and final published checkpoint hashes are recorded in `provenance.json`.

Each new output directory `training/runs/replica_ID/` contains its run protocol, episode aggregates, episode checkpoints, final checkpoint and completion record. Existing output directories are refused. This script does not resume a partially trained replica: use a new directory to repeat a full adaptation. It does not replace the published study checkpoints or produce canonical runtime rows. Completion reports whether the final online parameters match the historical parameter hash; different numerical environments may produce different training trajectories and file hashes.

## Historical warm-start provenance

The supplied warm-start file is the original completed 15-episode model, SHA-256 `5fa412ed265b1440fd993a1af5d904f8bf689ff8ba6efe92bbfc3fa114867a7b`. Its completion marker records 277130 gradient updates. Initial training began on Colab CUDA and continued from episode five on Apple MPS. The original transfer record explicitly states that this was not bitwise CUDA continuation. The small records and 15-episode aggregate training log under `historical/` preserve this provenance without personal filesystem paths.

The portable entry point reproduces the later CPU fine-tuning from those supplied weights. It does not claim to reconstruct the original mixed CUDA/MPS training from scratch or guarantee bitwise retraining on every host. The frozen simulator source and original adaptation artifacts are recorded by checksum. Training trace CSVs are not bundled here; their SUMO recipe is the same grid/random-trip recipe as evaluation, using the separate training seeds. SUMO version differences can change generated CSV bytes; actual fine-tuning deliberately rejects a differing historical trace rather than silently using it.

The supplied `.pt` file contains model/optimizer state and no local trace paths. Historical numeric timings describe their original execution and must not be mixed with new evaluation timings.
