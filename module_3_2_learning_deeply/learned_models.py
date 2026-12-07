import numpy as np

from expert_mpc import S_GOAL, INPUT_BOUNDS, _road_curvature


def features(xs, v_tgt):
    """ Features for one state (4,) or a batch (N, 4), on the expert's road. """
    s, e_lat, e_psi, v = np.moveaxis(np.asarray(xs), -1, 0)
    v_tgt = np.broadcast_to(v_tgt, s.shape)
    kappa = np.array([_road_curvature(si) for si in s.flat]).reshape(s.shape)
    return np.stack((S_GOAL - s, e_lat, e_psi, v - v_tgt, v_tgt, kappa), axis=-1)


class LearnedModels:
    """A steering/acceleration policy and an expert cost-to-go estimate."""

    def __init__(self, parameters):
        self.parameters = parameters

    @classmethod
    def load(cls, path="models.npz"):
        with np.load(path, allow_pickle=False) as archive:
            return cls(dict(archive))

    def _predict(self, kind, inputs):
        p = self.parameters
        x = (inputs - p[kind + "_input_mean"]) / p[kind + "_input_scale"]
        # Two tanh hidden layers followed by a linear output layer.
        for layer in (0, 1):
            x = np.tanh(x @ p[f"{kind}_W{layer}"] + p[f"{kind}_b{layer}"])
        output = x @ p[kind + "_W2"] + p[kind + "_b2"]
        return output * p[kind + "_output_scale"] + p[kind + "_output_mean"]

    def action(self, state, target_speed):
        """Return [steering (rad), acceleration (m/s²)] within actuator limits."""
        command = self._predict("policy", features(state, target_speed))
        low, high = np.asarray(INPUT_BOUNDS).T
        return np.clip(command, low, high)

    def value(self, state, target_speed):
        """Estimated remaining cost when following the expert from this state."""
        log_cost = self._predict("value", features(state, target_speed))[..., 0]
        return np.maximum(np.expm1(log_cost), 0.0)
