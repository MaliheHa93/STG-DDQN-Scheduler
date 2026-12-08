"""Export the same topology realization constructed for an environment seed.

No mobility trace is loaded and no policy or simulation is run.
All directed arcs are retained, including asymmetric custom inputs.
"""
from pathlib import Path
import argparse
import csv
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'simulator'))
from stg_ddqn.config import load_config
from stg_ddqn.topology import Topology


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int, default=101, help='Environment seed, not a raw resource RNG seed')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    resource_seed = np.random.SeedSequence(args.seed).spawn(4)[0]
    topology = Topology(cfg['network'],
        np.random.default_rng(int(cfg['simulation']['topology_structure_seed'])),
        np.random.default_rng(resource_seed))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'nodes.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['node_id', 'x_m', 'y_m', 'cpu_capacity', 'processing_rate_mi_ms', 'coverage_radius_m'])
        for node in topology.nodes.values():
            writer.writerow([node.node_id, node.x_m, node.y_m, node.cpu_capacity,
                             node.processing_rate_mi_ms, node.coverage_radius_m])
    with (args.output / 'links.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['source', 'destination', 'capacity_mb_s', 'delay_ms', 'bidirectional'])
        for (u, v), link in topology.links.items():
            writer.writerow([u, v, link.capacity_mb_s, link.delay_ms, 'false'])
    print(args.output.resolve())


if __name__ == '__main__':
    main()
