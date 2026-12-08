These are hand-authored input-format examples, not measured network data or simulation results.

`topology_nodes.csv` defines three fog nodes and their CPU, processing rate and coverage. `topology_links.csv` defines two bidirectional physical links. Units match the simulator: meters, CPU model units, MI/ms, MB/s and milliseconds. Node IDs are contiguous from zero. The `bidirectional` flag instructs the loader to add the reverse arc.

`custom_topology.yaml` extends the small synthetic smoke configuration and points to these CSVs. It is an installation/custom-input example only; it is not a paper configuration and is not SUMO evidence. The filename paths are relative to the YAML file, as resolved by the packaged config loader.

After installing the package dependencies, export the loaded example topology without running a simulation:

```bash
python tools/export_topology.py --config examples/custom_topology.yaml --seed 101 --output generated/example_topology
```

For a generated paper topology, select the appropriate paper config instead. The helper uses `SeedSequence(environment_seed).spawn(4)[0]`, matching the environment's resource RNG stream. A raw `default_rng(seed)` resource generator would not reproduce that environment realization.

No mobility CSV is fabricated here. Production SUMO inputs require epoch-aligned CSV data plus checksum/duration sidecars; use the packaged scenario generator described in `tools/README.md`.
