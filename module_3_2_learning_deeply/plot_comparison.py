import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import pandas as pd

from expert_mpc import HORIZON
from learned_controllers import SHORT_HORIZON


CONTROLLERS = {
    "expert": f"Expert MPC (H={HORIZON})",
    "policy": "Neural policy (H=0)",
    "short_value": f"MPC (H={SHORT_HORIZON}), learned terminal cost",
}
SCENARIOS = {
    "nominal": "Nominal", 
    "lateral_impulse": "Lateral shift",
    "wheelbase_mismatch": "Longer wheelbase"
}


def plot_comparison(directory):
    """ Compare drives that all four controllers successfully finished in each condition.
    """
    
    comparison_data = pd.read_csv(directory / "episodes.csv")
    summary = json.loads((directory / "summary.json").read_text())
    dt = summary["settings"]["dt_s"]
    
    # print(comparison_data.head())
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    cost_ax, recovery_ax, time_ax = axes.flatten()
    
    # costs plot
    sns.violinplot(comparison_data, x="scenario", y="realized_cost", hue="controller", ax=cost_ax)
    cost_ax.set(
        # xlabel="Scenarios",
        # ylabel="Costs", 
        title="Cost comparison")

    # computation time plot
    sns.violinplot(comparison_data, x="scenario", y="mean_action_ms", hue="controller", ax=time_ax)
    time_ax.set(
        # xlabel="Scenarios",
        # ylabel="Computation time [ms]", 
        title="Computation time comparison")
    
    # recovery time plot
    recovery_times = defaultdict(list)
    episodes = summary["scenarios"]["lateral_impulse"]["paired_success_episodes"]
    for key in CONTROLLERS:
        for episode in episodes:
            path = directory / "trajectories" / "lateral_impulse" / f"{Path(episode).stem}_{key}.npz"
            with np.load(path, allow_pickle=False) as run:
                start = int(run["impulse_index"])
                recovery_times[key].append(np.abs(run["states"][start:, 1]))
    
    n = min(len(series) for group in recovery_times.values() for series in group)
    n = min(n, 1 + round(2.0 / dt))
    times = np.arange(n) * dt
    offsets = [
        (controller, times[i], series[i]) 
        for controller, groups in recovery_times.items()
        for series in groups
        for i in range(n)
    ]
    offsets_df = pd.DataFrame(offsets, columns=["controller", "time", "offset"])
    sns.lineplot(offsets_df, x="time", y="offset", hue="controller", ax=recovery_ax)
    recovery_ax.set(
        xlabel="Time after lateral shift [s]", 
        ylabel="abs(lateral offset) [m]",
        title="Recovery after lateral impulse")
    
    
    
    # for ax in (cost_ax, recovery_ax):
    #     ax.set_axisbelow(True)
    #     ax.grid(axis="y", alpha=0.25)
    #     ax.spines[["top", "right"]].set_visible(False)
    # handles = [
    #     plt.Line2D([0], [0], color=c, ls=ls, lw=2.5, label=lbl)
    #     for lbl, c, ls in CONTROLLERS.values()]
    # fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 1.0), w_pad=3)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("comparison_results"))
    parser.add_argument("--output", type=Path, default=Path("imgs/controllers_comparison.png"))
    args = parser.parse_args()
    
    plot_comparison(args.results).savefig(args.output, dpi=170, bbox_inches="tight")
