import argparse
from pathlib import Path
import numpy as np

from expert_mpc import ExpertMPC, rollout_mpc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--output_folder", type=Path, default=Path("demos_dataset"))
    parser.add_argument("--seed", type=int, default=11122026)
    args = parser.parse_args()
    
    # create output folder
    args.output_folder.mkdir(parents=True, exist_ok=True)
    
    # prepare initial states
    rng = np.random.default_rng(seed=args.seed)
    x0s = rng.normal([0, 0, 0, 0], [0.75, 0.45, np.pi/12, 0.75], (args.n, 4))
    x0s[:,0] = np.abs(x0s[:,0])  # only positive s
    x0s[:,3] = np.abs(x0s[:,3])  # only positive v
    v_tgts = rng.normal(6.0, 1.0, (args.n,))
    mpc = ExpertMPC()

    # generate and save episodes
    for i, (x0, v_tgt) in enumerate(zip(x0s, v_tgts)):
        print(f"Running {i+1:03n} : {x0} {v_tgt}")
        demo = rollout_mpc(mpc, x0, v_tgt)
        np.savez(args.output_folder / f"demo_{i+1:03n}.npz", **demo)


if __name__ == "__main__":
    main()
