# Module 3.2 : Deep-Learning-based Control

# Demo generation

To generate expert demonstrations run
```bash
python3 generate_demos.py
```

This will create a folder `demos_dataset` with `.npz` files containing 100 episodes of MPC trajectories produced by `expert_mpc.py`. To visualize these trajectories simply run
```bash
python3 plot_demos.py
```

It will display something like this:
![snapshot of the result](expert_demos.png)


# Network training




## AI usage disclaimer
_Half-Vibed._

Most visualization functions have been AI-generated, but heavily modified from initial proposed code.
