import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from expert_mpc import plot_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_folder", nargs="?", type=Path, default=Path("demos_dataset"))
    args = parser.parse_args()
    
    filepaths_demos = sorted(args.data_folder.glob("demo_*.npz"))
    
    ax = None
    for filepath in filepaths_demos:
        with np.load(filepath) as demo:
            ax = plot_episode(demo, ax)
    plt.show()

if __name__ == "__main__":
    main()
