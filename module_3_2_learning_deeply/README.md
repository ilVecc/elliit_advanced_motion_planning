# Module 3.2 : Deep-Learning-based Control

# Demo generation

To generate expert demonstrations run
```bash
python3 generate_demos.py
```

This will create a folder `demos_dataset` with `.npz` files containing 100 episodes of MPC trajectories produced by `expert_mpc.py`. To visualize these trajectories simply run
```bash
python3 draw_demos.py
```

It will display something like this:
![snapshot of the result](expert_demos.png)


# Network training

To train the policy and value networks simply run
```bash
python3 model_training.py
```

This will output `model_policy.pkl` and `model_value.pkl` in a new `training_results` folder, alongside `dataset_split.npz`. The first two files are `scikit-learn`'s `Pipeline` pickled objects, while the last file is a `dict` object compressed using `numpy`.

To compare the trained networks against the expert MPC run
```bash
python3 model_evaluation.py
```


# Compare controllers

After the training and the evaluation of the models, we test how they improve performance over the expert MPC.
First, run 
```bash
python3 compare_controllers.py
```
to generate a report containing metrics and info of the performance. In the file, all the test demos from the expert MPC are compared against a neural-network policy (`"policy"`) and a short-horizon MPC (`"short_value"`). The short-horizon MPC simulates less compared to the expert MPC (only 20% of the expert's horizon), but uses a neural-network value-function to predict the future cost.

The final results can be visualized using 
```bash
python3 draw_trajectories.py
```
and compared using
```bash
python3 plot_comparison.py
```




## AI usage disclaimer
_Counter-Vibed._

Most files have been AI-generated, but heavily modified from initial proposed code.
