""" Path-tracking MPC for a kinematic bicycle.

The rear axle follows a 60 m road section. Road curvature varies with progress
and goes smoothly to zero at both ends. Crossing the finish near the centerline
completes the drive. The car keeps its target speed through the finish.
"""

import numpy as np
from numpy.typing import NDArray

import scipy.optimize as spy_opt
import scipy.integrate as spy_int

Array = NDArray[np.float64]


WHEELBASE = 2.7     # [m]
MAX_SPEED = 10.0    # [m/s]
INPUT_BOUNDS = [
    (-0.45, 0.45),  # steering angle [rad]
    (-3.0, 2.0),    # acceleration [m/s²])
]

ROAD_HALF_WIDTH = 1.75    # m, constraint on the rear-axle reference point

DT = 0.2                  # seconds per control update
HORIZON = 12              # number of future inputs optimized at each update
S_GOAL = 60.0             # m along the centerline

MAX_STEPS = 500


#
# ROAD BICYCLE MODEL
#

def _road_curvature(s : float) -> float:
    """ Signed centerline curvature [1/m], positive is a left turn.
        This road formula is just an example, to see the road trajectory, 
        recall that curvature in a plane is simply the second derivative 
        of the path, so take two integrals (see `plot_episode`).
    """
    if 0.0 < s < S_GOAL:
        return np.sin(np.pi * s / S_GOAL) ** 2 / 35.0
    return 0.0

def system_step(x : Array, u : Array) -> Array:
    """ One forward-Euler step of the rear-axle bicycle in road coordinates.
    """
    s, e_lat, e_psi, v = x
    d, a = u
    kappa = _road_curvature(s)
    ds = v * np.cos(e_psi) / (1.0 - kappa * e_lat)
    de_psi = v * np.tan(d) / WHEELBASE
    return x + DT * np.array([ds, v * np.sin(e_psi), (de_psi - kappa * ds), a])

def system_simulate(x : Array, plan : Array) -> Array:
    xs = np.empty((1+len(plan), 4))
    xs[0] = x
    for i, u in enumerate(plan):
        xs[i+1] = system_step(xs[i], u)
    return xs

#
# MPC AND COSTS
#

def tracking_penalty(x : Array, v_tgt : float) -> Array:
    cost_e_lat = 8.0
    cost_e_psi = 3.0
    cost_v = 1.0
    return cost_e_lat * x[..., 1] ** 2  +  cost_e_psi * x[..., 2] ** 2  +  cost_v * (x[..., 3] - v_tgt) ** 2

def control_effort(u : Array) -> Array:
    cost_d = 0.8
    cost_a = 0.18
    return cost_d * u[..., 0] ** 2 + cost_a * u[..., 1] ** 2

def stage_cost(x : Array, u : Array, v_tgt : float) -> Array:
    return DT * (tracking_penalty(x, v_tgt) + control_effort(u))


class ExpertMPC:
    
    def __init__(self, horizon : int = HORIZON):
        self.horizon = horizon
        self.plan_init : Array
        self.reset()
        self._last_plan = self.plan_init.copy()
    
    def reset(self):
        self.plan_init = np.zeros((self.horizon, 2))
    
    def solve(self, x : Array, v_tgt : float, plan_init : Array) -> Array:
        """ Optimize all steering and acceleration inputs over the horizon
        """
        steps = self.horizon
        
        def objective(flat_plan : Array):
            plan = flat_plan.reshape(steps, 2)
            states = system_simulate(x, plan)
            costs = stage_cost(states[:-1], plan, v_tgt)
            last_cost = tracking_penalty(states[-1], v_tgt)
            return costs.sum() + last_cost

        def state_margins(flat_plan : Array):
            future = system_simulate(x, flat_plan.reshape(steps, 2))[1:]
            e_lat, v = future[:, 1], future[:, 3]
            # SLSQP interprets each entry as a quantity that must be >= 0.
            return np.concatenate((ROAD_HALF_WIDTH - e_lat, ROAD_HALF_WIDTH + e_lat, v, MAX_SPEED - v))

        result = spy_opt.minimize(
            objective, 
            x0=plan_init.ravel(), 
            method="SLSQP",
            bounds=INPUT_BOUNDS * steps,
            constraints=[{"type": "ineq", "fun": state_margins}],
            options={"ftol": 1e-6, "maxiter": 100},
        )
        
        if not result.success or state_margins(result.x).min() < -1e-5:
            raise RuntimeError(f"MPC solve failed at s={x[0]:.2f}: {result.message}")
        
        self._last_plan = result.x.reshape(steps, 2)
        return self._last_plan


def rollout_mpc(mpc : ExpertMPC, x0=(0.0, 0.0, 0.0, 0.0), v_tgt=6.0):
    
    x = np.array(x0, dtype=float)
    if not (0 <= x[0] < S_GOAL and abs(x[1]) <= ROAD_HALF_WIDTH and 0 <= x[3] <= MAX_SPEED and 0 < v_tgt <= MAX_SPEED):
        raise ValueError("Check the initial road position, lane offset, and speeds.")

    hist_x, hist_u, hist_c = [x], [], []
    plan_prev = np.zeros((HORIZON, 2))
    for i in range(MAX_STEPS):
        # compute input using MPC
        plan = mpc.solve(x, v_tgt, plan_prev)
        u = plan[0].copy()
        
        # advance system
        x_new = system_step(x, u)
        c = stage_cost(x, u, v_tgt)
        # save history
        hist_x.append(x_new)
        hist_u.append(u)
        hist_c.append(c)

        # check goal reached
        if x_new[0] >= S_GOAL:
            # interpolate within last time step to check lateral error when crossing finish-line
            fraction = (S_GOAL - x[0]) / (x_new[0] - x[0])
            e_lat_final = x[1] + fraction * (x_new[1] - x[1])
            if abs(e_lat_final) > 0.2:
                raise RuntimeError(f"Too far from goal: final e_lat={e_lat_final:.2f} m")
            break
        
        # prepare next iteration
        x = x_new
        plan_prev[:-1] = plan[1:]  # warm-start the MPC with the previously computed controls
        plan_prev[-1] = plan[-1]
    else:
        raise RuntimeError("Simulation timed out before reaching goal")

    # cumsum all costs in reverse order (so from last to first, thus double [::-1]),
    # then concatenate 0 as final state cost
    cost_to_go = np.r_[np.cumsum(hist_c[::-1])[::-1], 0.0]
    return dict(
        states=np.asarray(hist_x), 
        controls=np.asarray(hist_u),
        stage_costs=hist_c, 
        cost_to_go=cost_to_go,
        target_speed=v_tgt, 
        dt=DT, 
        s_goal=S_GOAL)


def plot_episode(demo : dict, ax=None):
    s, e_lat, e_psi, v = demo["states"].T
    road_s = np.linspace(0.0, float(demo["s_goal"]), 1501)
    kappa = [_road_curvature(station) for station in road_s]

    # Anchor the centerline at (0, 0), initially pointing along the x-axis.
    heading = spy_int.cumulative_trapezoid(kappa, road_s, initial=0.0)
    road_x = spy_int.cumulative_trapezoid(np.cos(heading), road_s, initial=0.0)
    road_y = spy_int.cumulative_trapezoid(np.sin(heading), road_s, initial=0.0)
    left_x = -np.sin(heading)
    left_y = np.cos(heading)

    # Beyond either end, the example road continues along its endpoint tangent.
    # This preserves the final sample when the car has crossed the finish.
    tangent = np.interp(s, road_s, heading)
    extension = s - np.clip(s, road_s[0], road_s[-1])
    center_x = np.interp(s, road_s, road_x) + extension * np.cos(tangent)
    center_y = np.interp(s, road_s, road_y) + extension * np.sin(tangent)
    car_x = center_x - e_lat * np.sin(tangent)
    car_y = center_y + e_lat * np.cos(tangent)

    dx, dy = ROAD_HALF_WIDTH * left_x, ROAD_HALF_WIDTH * left_y
    
    # lazy import
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        # plot road
        ax.fill(np.r_[road_x + dx, (road_x - dx)[::-1]],
                np.r_[road_y + dy, (road_y - dy)[::-1]], color="whitesmoke")
        for side in (-1, 1):
            ax.plot(road_x + side * dx, road_y + side * dy, color="darkgray", lw=1)
    
    # plot actual trajectory
    # ax.plot(car_x, car_y, color="#bf521d", lw=3, label="Driven trajectory")
    cmap = plt.get_cmap("coolwarm")
    car = np.stack([car_x, car_y]).T
    segments = np.stack((car[:-1], car[1:]), axis=1)
    path = LineCollection(segments, array=v/MAX_SPEED, cmap=cmap, linewidths=1.6, zorder=3, antialiased=True)
    ax.add_collection(path)
    # plot desired trajectory
    ax.plot(road_x, road_y, "--", color="gray", lw=1.2, label="Centerline")
    # plot initial state and finish line
    ax.plot(car_x[0], car_y[0], "o", color=cmap(v[0]/MAX_SPEED), label="Car start")
    ax.plot([road_x[-1] - dx[-1], road_x[-1] + dx[-1]],
            [road_y[-1] - dy[-1], road_y[-1] + dy[-1]],
            color="green", lw=2, label="Finish line")
    ax.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")
    # ax.legend()
    return ax


if __name__ == "__main__":
    x0 = (0.0, 0.8, 0.0, 4.0)
    v_tgt = 6.0
    mpc = ExpertMPC()
    
    demo = rollout_mpc(mpc, x0, v_tgt)
    
    np.savez("expert_demo.npz", **demo)
    
    s, e_lat, e_psi, v = demo["states"][-1]
    print(f"Finished after {len(demo['controls'])} steps. "
            f"s={s:.2f} m, lateral offset={e_lat:.3f} m, speed={v:.2f} m/s.")
    print("Saved the demonstration to expert_demo.npz")
