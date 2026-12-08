"""Portable entry point for the packaged, unchanged SUMO scenario generator."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'simulator'))
from stg_ddqn.sumo_scenario import main

if __name__ == '__main__':
    main()
