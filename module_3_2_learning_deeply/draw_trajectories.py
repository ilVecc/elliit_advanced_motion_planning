import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from expert_mpc import plot_episode

CONTROLLERS = ["expert", "policy", "short_value"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_folder", nargs="?", type=Path, default=Path("comparison_results/trajectories"))
    args = parser.parse_args()
    
    
    fig, ax = plt.subplots(3,3, sharex=True, sharey=True, figsize=(15,12))
    for i, scenario in enumerate(sorted(args.data_folder.glob("*"))):
        if not scenario.is_dir():
            continue
        for j, name in enumerate(CONTROLLERS):
            for filepath in sorted(scenario.glob(f"demo_*_{name}.npz")):
                with np.load(filepath) as demo:
                    plot_episode(demo, ax[i][j])
            ax[i][j].set_xticks([], [])
            ax[i][j].set_yticks([], [])
            ax[i][j].set_xlabel(f"{name}")
            ax[i][j].set_ylabel(f"{scenario.stem}")
    fig.supxlabel("Controller")
    fig.supylabel("Scenario")
    fig.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
