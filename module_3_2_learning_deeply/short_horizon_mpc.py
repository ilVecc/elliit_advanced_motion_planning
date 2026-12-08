import numpy as np
from numpy.typing import NDArray

import scipy.optimize as spy_opt

from environment import INPUT_BOUNDS, MAX_SPEED, ROAD_HALF_WIDTH, system_simulate

from expert_mpc import stage_cost
from learned_models import LearnedModels

Array = NDArray[np.float64]


class ShortHorizonMPC:

    def __init__(self, model_value, horizon : int):
        if horizon < 1:
            raise ValueError("horizon must be a positive number of control steps")
        self.model_value = model_value
        self.horizon = horizon
        self.plan_init : Array
        self.reset()
        self._last_plan = self.plan_init.copy()

    def reset(self):
        self.plan_init = np.zeros((self.horizon, 2))

    def _solve(self, x : Array, v_tgt : float):
        """ Solve for a fixed number of steps with or without a finish on the last one.
        """
        steps = self.horizon
        
        def objective(flat_plan : Array):
            plan = flat_plan.reshape(steps, 2)
            states = system_simulate(x, plan)
            costs = stage_cost(states[:-1], plan, v_tgt)
            future_costs = float(LearnedModels.predict_values(self.model_value, states[-1], v_tgt))
            return costs.sum() + future_costs

        def state_margins(flat_plan : Array):
            future = system_simulate(x, flat_plan.reshape(steps, 2))[1:]
            e_lat, v = future[:, 1], future[:, 3]
            # SLSQP interprets each entry as a quantity that must be >= 0.
            return np.concatenate([ROAD_HALF_WIDTH - e_lat, ROAD_HALF_WIDTH + e_lat, v, MAX_SPEED - v])

        result = spy_opt.minimize(
            objective, 
            x0=self.plan_init[:steps].ravel(), 
            method="SLSQP",
            bounds=INPUT_BOUNDS * steps,
            constraints=[{"type": "ineq", "fun": state_margins}],
            options={"ftol": 1e-7, "maxiter": 100})
        
        if not result.success or state_margins(result.x).min() < -1e-5:
            raise RuntimeError(f"MPC solve failed at s={x[0]:.2f}: {result.message}")
        
        self._last_plan = result.x.reshape(steps, 2)
        return self._last_plan
