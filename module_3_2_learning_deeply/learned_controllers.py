import numpy as np
from numpy.typing import NDArray

import scipy.optimize as spy_opt

from environment import INPUT_BOUNDS, MAX_SPEED, ROAD_HALF_WIDTH, system_simulate

from expert_mpc import HORIZON, stage_cost
from learned_models import LearnedModels

Array = NDArray[np.float64]


SHORT_HORIZON = int(0.2*HORIZON)

class ShortHorizonMPC:

    def __init__(self, model_value, horizon : int = SHORT_HORIZON):
        if horizon < 1:
            raise ValueError("horizon must be a positive number of control steps")
        self.model_value = model_value
        self.horizon = horizon
        self._last_plan : Array
        self.reset()

    def reset(self):
        self._last_plan = np.zeros((self.horizon, 2))

    def solve(self, x : Array, v_tgt : float, plan_init : Array):
        """ Solve for a fixed number of steps with or without a finish on the last one.
        """
        steps = self.horizon
        
        def objective(flat_plan : Array):
            plan = flat_plan.reshape(steps, 2)
            states = system_simulate(x, plan)
            costs = stage_cost(states[:-1], plan, v_tgt)
            future_costs = float(LearnedModels.predict_values(self.model_value, states[-1], v_tgt)[0])
            return costs.sum() + future_costs

        def state_margins(flat_plan : Array):
            future = system_simulate(x, flat_plan.reshape(steps, 2))[1:]
            e_lat, v = future[:, 1], future[:, 3]
            # SLSQP interprets each entry as a quantity that must be >= 0.
            return np.concatenate([ROAD_HALF_WIDTH - e_lat, ROAD_HALF_WIDTH + e_lat, v, MAX_SPEED - v])

        result = spy_opt.minimize(
            objective, 
            x0=plan_init[:steps].ravel(), 
            method="SLSQP",
            bounds=INPUT_BOUNDS * steps,
            constraints=[{"type": "ineq", "fun": state_margins}],
            options={"ftol": 1e-7, "maxiter": 100})
        
        if not result.success or state_margins(result.x).min() < -1e-5:
            raise RuntimeError(f"MPC solve failed at s={x[0]:.2f}: {result.message}")
        
        return result.x.reshape(steps, 2)
        
    def action(self, x : Array, v_tgt : float):
        plan = self.solve(x, v_tgt, self._last_plan)
        self._last_plan[:-1] = plan[1:]
        self._last_plan[-1] = plan[-1]
        return plan[0].copy()


class PolicyController():

    def __init__(self, model_policy):
        self.model_policy = model_policy
        self.reset()

    def reset(self):
        pass

    def action(self, x : Array, v_tgt : float):
        return LearnedModels.predict_actions(self.model_policy, x, v_tgt)
        