import argparse
from pathlib import Path

import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error
from threadpoolctl import threadpool_limits

from learned_models import features


def split_episodes(directory : Path, split : tuple[float, float] = (0.8, 0.1), seed : int = None):
    """ Split items in `directory` in `split[0]`% "rest"/testing, and then 
        split again "rest" in `split[1]`% validation/training.
    """
    paths = sorted(directory.glob("demo_*.npz"))  # remove randomness
    if len(paths) < 6:
        raise ValueError(f"Found {len(paths)} episodes in {directory}. Generate at least six.")
    
    count_train_total = max(1, round(split[0] * len(paths)))
    count_valid = max(1, round(split[1] * count_train_total))
    train_paths, test_paths = train_test_split(paths, train_size=count_train_total, random_state=seed, shuffle=True)
    train_paths, valid_paths = train_test_split(train_paths, test_size=count_valid, random_state=seed, shuffle=True)
    
    return {"train": train_paths, "valid": valid_paths, "test": test_paths}

def load_episodes(paths : list[str]):
    episodes = []
    for path in paths:
        with np.load(path, allow_pickle=False) as demo:
            episodes.append(dict(demo))
    return episodes

def select_features(episodes : list[dict], kind : str):
    inputs, targets = [], []
    for demo in episodes:
        states = demo["states"]
        if kind == "policy":
            # (x, u)
            # x[t] with t = 0..T   so ignore last state
            # u[t] with t = 0..T-1
            states = states[:-1]
            target = demo["controls"]
        elif kind == "value":
            # (x, G)
            # G[k] = stage_cost[k] + G[k+1]
            # G[T] = 0
            # use log1p to avoid very imbalanced magnitudes
            target = np.log1p(demo["cost_to_go"])[:, None]
        else:
            raise ValueError()
        
        inputs.append(features(states, float(demo["target_speed"])))
        targets.append(target)
    return np.vstack(inputs), np.vstack(targets)


def fit_network(kind : str, data_train : list[dict], data_valid : list[dict], seed : int = None):
    
    EPOCHS_PLATEAU = 65
    
    # select the relevant features depenting on the network kind
    x_train, y_train = select_features(data_train, kind)
    x_valid, y_valid = select_features(data_valid, kind)
    # scale the values to gaussian N(0,1)
    x_scaler, y_scaler = StandardScaler(), StandardScaler()
    x_train, y_train = x_scaler.fit_transform(x_train), y_scaler.fit_transform(y_train)
    x_valid, y_valid = x_scaler.transform(x_valid), y_scaler.transform(y_valid)
    
    # scikit-learn wants 1-D targets for a single output
    y_train = y_train.ravel() if kind == "value" else y_train
        
    # prepare a simple MLP network
    network = MLPRegressor(
        hidden_layer_sizes=(48, 32), 
        activation="tanh", 
        solver="adam", 
        learning_rate_init=0.002, 
        batch_size=min(128, len(x_train)), 
        random_state=np.random.RandomState(seed))
    
    training_results = {}
    
    # store dataset scaling info
    training_results.update({
        f"{kind}_input_mean": x_scaler.mean_, 
        f"{kind}_input_scale": x_scaler.scale_,
        f"{kind}_output_mean": y_scaler.mean_, 
        f"{kind}_output_scale": y_scaler.scale_,
    })
    
    # train network until convergence
    best_loss, best_epoch = np.inf, 0
    for epoch in range(1, 501):
        
        # train over entire dataset and predict validation data
        network.partial_fit(x_train, y_train)
        y_pred = network.predict(x_valid).reshape(y_valid.shape)
        loss = mean_squared_error(y_valid, y_pred)
        
        # store weights when validation improves
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            for i, (w, b) in enumerate(zip(network.coefs_, network.intercepts_)):
                training_results[f"{kind}_W{i}"] = w.copy()
                training_results[f"{kind}_b{i}"] = b.copy()
        
        # stop learning if in plateau
        if epoch - best_epoch >= EPOCHS_PLATEAU:
            break
    
    # from pickle import dump
    # with open("filename.pkl", "wb") as f:
    #     dump(clf, f, protocol=5)
        
    print(f"{kind.upper()} : best epoch {best_epoch}, validation MSE = {best_loss:.4g} (in scaled units)")
    
    return training_results



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("demos_dataset"))
    parser.add_argument("--output", type=Path, default=Path("training_results"))
    parser.add_argument("--seed", type=int, default=11122026)
    args = parser.parse_args()
    
    args.output.mkdir(parents=True, exist_ok=True)
    
    # split and load demos
    split = split_episodes(args.data, seed=args.seed)
    print(", ".join(f"{name}: {len(paths)} episodes" for name, paths in split.items()))
    np.savez_compressed(args.output/"dataset_split.npz", **split)
    
    train, valid = load_episodes(split["train"]), load_episodes(split["valid"])
    
    training_results = dict()
    # AI-suggestion: these small matrix multiplications are generally faster on one BLAS threat
    with threadpool_limits(limits=1, user_api="blas"):
        results_policy = fit_network("policy", train, valid, args.seed)
        results_value = fit_network("value", train, valid, args.seed+1)
        training_results.update(results_policy)
        training_results.update(results_value)

    # save training results
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output/"models.npz", **training_results)
    

if __name__ == "__main__":
    main()
