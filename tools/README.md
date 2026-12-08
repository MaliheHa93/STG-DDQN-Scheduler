These portable helpers resolve imports relative to the extracted repository and use the packaged simulator. They contain no machine-specific workspace paths.

Generate the reproducible SUMO scenario inputs:

```bash
python tools/generate_sumo_inputs.py --config simulator/configs/sumo_paper_corrected.yaml --resume
```

This is a thin entry point for the unchanged `stg_ddqn.sumo_scenario` module. Its `--config`, `--seeds`, `--speeds` and `--resume` flags are passed through to that module. Install the package's SUMO extra/dependencies first. The generator uses the pinned SUMO scenario recipe and writes CSVs plus duration/checksum sidecars. Generating new mobility inputs can take time and disk space; the command is not executed during release staging.

The validated source workflow uses `python -m stg_ddqn.sumo_scenario` to generate inputs and `python -m stg_ddqn.selftest` for core checks. Exact main-study evaluation and warm-start fine-tuning must follow the release's dedicated reproduction instructions and frozen protocol. The general `stg_ddqn.train` CLI is not a substitute for the study's separate three-replica warm-start fine-tuning driver.

Export a topology realization without loading mobility or running a policy:

```bash
python tools/export_topology.py --config simulator/configs/sumo_paper_corrected.yaml --seed 101 --output generated/topology_seed101
```

This helper derives the resource RNG from `SeedSequence(environment_seed).spawn(4)[0]`, matching `STGEnvironment`. It exports every directed arc with `bidirectional=false` to preserve asymmetric custom networks. The example command in `examples/README.md` uses a tiny hand-authored input instead.

The historical raw TraCI exporter is intentionally not staged: its CSV-only output does not provide the frozen loader's required duration/checksum sidecar or the production generator's full epoch coverage guarantee. The production SUMO generator is the supported path.

Mac-only power monitors, launchctl plists, old 415/450 resume/handoff builders, private operational logs, old result packaging scripts, and plotting scripts tied to historical local result folders are not included. They are operational or archival material rather than portable reproduction entry points.
