import argparse
from pathlib import Path

import numpy as np

from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from learned_models import LearnedModels, load_episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("demos_dataset"))
    parser.add_argument("--output", type=Path, default=Path("training_results"))
    parser.add_argument("--seed", type=int, default=11122026)
    args = parser.parse_args()
    
    # ensure output folder exist
    args.output.mkdir(parents=True, exist_ok=True)
    
    # split and load demos
    paths = sorted(args.data.glob("demo_*.npz"))  # remove randomness
    train_paths, test_paths = train_test_split(paths, train_size=0.8, random_state=args.seed, shuffle=True)
    split = {"train": train_paths, "test": test_paths}
    # save dataset split and print it
    np.savez_compressed(args.output/"dataset_split.npz", **split)
    print(", ".join(f"{name}: {len(paths)} episodes" for name, paths in split.items()))
    
    # load training dataset
    data_train = load_episodes(split["train"])
    
    for i, kind in enumerate(["policy", "value"]):
        
        # select the relevant features and prepare a simple MLP network
        x_train, y_train = LearnedModels.select_features(kind, data_train)
        network = LearnedModels.get_model(kind, args.seed + i)
        
        # AI-suggestion: these small matrix multiplications are generally faster on one BLAS threat
        with threadpool_limits(limits=1, user_api="blas"):
            network.fit(x_train, y_train)
        print(f"{kind.upper()} : best epoch {network[-1].n_iter_-LearnedModels.EPOCHS_PLATEAU}, validation R^2 = {network[-1].best_validation_score_:.4g}")
        
        # save training results
        LearnedModels.save(network, args.output/f"model_{kind}.pkl")
    

if __name__ == "__main__":
    main()
