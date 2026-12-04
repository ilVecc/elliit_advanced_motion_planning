import numpy as np

from expert_mpc import run_episode


SEED = 11122026
N = 100

rng = np.random.default_rng(seed=SEED)
x0s = rng.normal([0, 0, 0, 0], [0.75, 0.45, np.pi/12, 0.75], (N, 4))
x0s[:,0] = np.abs(x0s[:,0])  # only positive s
x0s[:,3] = np.abs(x0s[:,3])  # only positive v
v_tgts = rng.normal(6.0, 1.0, (N,))

for i, (x0, v_tgt) in enumerate(zip(x0s, v_tgts)):
    print(f"Running {i+1:03n} : {x0} {v_tgt}")
    demo = run_episode(x0, v_tgt)
    np.savez(f"training_examples/demo_{i+1:03n}.npz", **demo)
