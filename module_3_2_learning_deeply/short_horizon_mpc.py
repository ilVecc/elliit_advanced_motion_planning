import numpy as np
from numpy.typing import NDArray

import scipy.optimize as spy_opt

from expert_mpc import DT, S_GOAL, INPUT_BOUNDS, MAX_SPEED, ROAD_HALF_WIDTH
from expert_mpc import _road_curvature, stage_cost, system_step, system_simulate
from learned_models import LearnedModels

Array = NDArray[np.float64]


class ShortHorizonMPC:
    """ Pass a LearnedModels instance for the value MPC, or None for zero terminal cost.
    """

    def __init__(self, model_value = None, horizon : int = 3):
        if horizon < 1:
            raise ValueError("horizon must be a positive number of control steps")
        self.model_value = model_value
        self.horizon = horizon
        self.reset()

    def reset(self):
        """ Start an independent drive with a fresh zero input guess.
        """
        self.initial_plan = np.zeros((self.horizon, 2))

    def _solve(self, x : Array, v_tgt : float, steps : int, finish : bool):
        """ Solve for a fixed number of steps with or without a finish on the last one.
        """
        
        def objective(flat_plan : Array):
            plan = flat_plan.reshape(steps, 2)
            states = system_simulate(x, plan)
            costs = stage_cost(states[:-1], plan, v_tgt).sum()
            if not finish:
                costs += float(LearnedModels.predict_values(self.model_value, states[-1], v_tgt))
            return costs

        def state_margins(flat_plan : Array):
            xs = system_simulate(x, flat_plan.reshape(steps, 2))
            future = xs[1:]
            s, e_lat, v = future[:, 0], future[:, 1], future[:, 3]
            limits = [ROAD_HALF_WIDTH - e_lat, ROAD_HALF_WIDTH + e_lat, v, MAX_SPEED - v]
            
            # Put all samples before the crossing strictly on the approach side.
            approach = s[:-1] if finish else s
            limits.append(S_GOAL - 1e-6 - approach)
            if finish:
                before, after = xs[-2:]
                ds = after[0] - before[0]
                # The lateral offset at the line is numerator/ds. Multiplying
                # the ±0.2 m constraint by ds avoids division in trial plans.
                numerator = (after[0] - S_GOAL) * before[1] + (S_GOAL - before[0]) * after[1]
                limits.append([after[0] - S_GOAL, 0.2 * ds - numerator, 0.2 * ds + numerator])
            return np.concatenate(limits)

        result = spy_opt.minimize(
            objective, 
            x0=self.initial_plan[:steps].ravel(), 
            method="SLSQP",
            bounds=INPUT_BOUNDS * steps,
            constraints=[{"type": "ineq", "fun": state_margins}],
            options={"ftol": 1e-7, "maxiter": 100})
        
        if result.success and np.isfinite(result.fun) and np.min(state_margins(result.x)) >= -1e-7:
            return result.fun, result.x.reshape(steps, 2)
        
        return None

    def action(self, x : Array, v_tgt):
        """ Solve, retain a shifted warm start, and return the first steering/acceleration.
        """
        if x[0] >= S_GOAL:
            raise ValueError("The controller expects a state before the finish.")
        # With forward Euler the first position is independent of the current
        # control. If crossing now, only the cost for this last step is incurred.
        x_new = system_step(x, (0.0, 0.0))
        if x_new[0] >= S_GOAL:
            fraction = (S_GOAL - x[0]) / (x_new[0] - x[0])
            e_lat_final = x[1] + fraction * (x_new[1] - x[1])
            if abs(e_lat_final) > 0.2:
                raise RuntimeError(f"Unavoidable crossing outside the goal at offset {e_lat_final:.3f} m.")
            cases = [(1, True)]
            
        else:
            cases = [(self.horizon, False)]
            # On this road curvature peaks at its midpoint. This upper bound
            # on progress excludes finish times a feasible plan cannot reach.
            min_denominator = 1.0 - _road_curvature(S_GOAL / 2) * ROAD_HALF_WIDTH
            max_advance = DT * MAX_SPEED / min_denominator
            for steps in range(2, self.horizon + 1):
                if x_new[0] + (steps - 1) * max_advance >= S_GOAL:
                    cases.append((steps, True))

        # Solve the possible finish steps separately. Each SLSQP objective has
        # a fixed number of stage costs and a well-defined terminal cost.
        best = None
        for steps, finish in cases:
            candidate = self._solve(x, v_tgt, steps, finish)
            if candidate is not None and (best is None or candidate[0] < best[0]):
                best = candidate
        if best is None:
            raise RuntimeError(f"No feasible short-horizon MPC solution at s={x[0]:.3f} m.")
        _, plan = best
        # A predicted finish may yield fewer than horizon inputs. Repeat the
        # final input to fill the unused entries of the next initial guess.
        self.initial_plan[:] = plan[-1]
        self.initial_plan[:len(plan) - 1] = plan[1:]
        
        return plan[0].copy()
