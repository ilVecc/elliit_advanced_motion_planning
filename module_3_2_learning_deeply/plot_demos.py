"""Plot a run_episode() result or a saved expert_demo.npz from expert_mpc.py."""

import matplotlib.pyplot as plt
import numpy as np
from glob import glob

from expert_mpc import plot_episode

filepaths_demos = sorted(glob("training_examples/demo_*.npz"))

ax = None
for filepath in filepaths_demos:
    with np.load(filepath) as demo:
        ax = plot_episode(demo, ax)
plt.show()
