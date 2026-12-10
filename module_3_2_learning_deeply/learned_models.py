import numpy as np
import pickle
from pathlib import Path

from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.neural_network import MLPRegressor

from environment import S_GOAL, INPUT_BOUNDS, _road_curvature


def load_episodes(paths : list[str]):
    episodes = []
    for path in paths:
        with np.load(path, allow_pickle=False) as demo:
            episodes.append(dict(demo))
    return episodes


def features(xs, v_tgt):
    """ Features for one batch (N, 4), augmented with . """
    s, e_lat, e_psi, v = np.moveaxis(np.atleast_2d(xs), -1, 0)
    v_tgt = np.broadcast_to(v_tgt, s.shape)
    kappa = np.array([_road_curvature(si) for si in s.flat]).reshape(s.shape)
    return np.stack((S_GOAL - s, e_lat, e_psi, v - v_tgt, v_tgt, kappa), axis=-1)



class LearnedModels:
    """ A steering/acceleration policy and an expert cost-to-go estimate.
    """

    EPOCHS_PLATEAU = 100

    @classmethod
    def get_model(cls, kind : str, seed : int = None) -> Pipeline:
        if kind == "policy":
            ss = StandardScaler()
            return make_pipeline(
                ss,
                MLPRegressor(
                    hidden_layer_sizes=(64, 64, 48, 48), 
                    activation="tanh", 
                    loss="squared_error",
                    solver="adam", 
                    learning_rate_init=0.002, 
                    # batch_size=min(128, len(x_train)), 
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=cls.EPOCHS_PLATEAU,
                    random_state=seed),
                # FunctionTransformer(ss.inverse_transform, ss.transform)
                )

        elif kind == "value":
            ss = StandardScaler()
            return make_pipeline(
                ss,
                MLPRegressor(
                    hidden_layer_sizes=(64, 64, 48, 48), 
                    activation="tanh", 
                    loss="squared_error",
                    solver="adam", 
                    learning_rate_init=0.002, 
                    # batch_size=min(128, len(x_train)), 
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=cls.EPOCHS_PLATEAU,
                    random_state=seed),
                # FunctionTransformer(ss.inverse_transform, ss.transform)
                )
        else:
            raise ValueError(f"Kind {kind} not defined")
    

    @staticmethod
    def save(model, path : Path = "model.pkl"):
        path = path.with_suffix(".pkl")
        with open(path, "wb") as f:
            pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    @staticmethod
    def load(path : Path = "model.pkl") -> Pipeline:
        path = path.with_suffix(".pkl")
        with open(path, "rb") as f:
            return pickle.load(f)
    
    
    @staticmethod
    def select_features(kind : str, episodes : list[dict]):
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
        
        inputs = np.vstack(inputs)
        targets = np.vstack(targets)
        if kind == "value":
            # scikit-learn wants 1-D targets for a single output
            targets = targets.reshape(-1)
            
        return inputs, targets


    @staticmethod
    def predict_actions(model_policy : Pipeline, x, v_tgt):
        """ Return [steering (rad), acceleration (m/s²)] within actuator limits.
        """
        command = model_policy.predict(features(x, v_tgt)).squeeze()  # removes first axis when batch_size=1
        # command = model_policy[0].inverse_transform(command)
        low, high = np.asarray(INPUT_BOUNDS).T
        command = np.clip(command, low, high)
        return command

    @staticmethod
    def predict_values(model_value : Pipeline, x, v_tgt):
        """ Estimated remaining cost when following the expert from this state.
        """
        log_cost = model_value.predict(features(x, v_tgt))
        # log_cost = model_value[0].inverse_transform(log_cost)
        log_cost = log_cost[..., 0]
        return np.maximum(np.expm1(log_cost), 0.0).reshape(-1)
