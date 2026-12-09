import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

# environment parameters
DT = 0.2                  # seconds per control update
S_GOAL = 60.0             # m along the centerline
ROAD_HALF_WIDTH = 1.75    # m from the centerline

# bike parameters
WHEELBASE = 2.7     # [m]
MAX_SPEED = 10.0    # [m/s]
INPUT_BOUNDS = [
    (-0.45, 0.45),  # steering angle [rad]
    (-3.0, 2.0),    # acceleration [m/s²])
]


#
# ROAD MODEL
#
# Road curvature varies with progress and goes smoothly to zero at both ends. 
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

#
# BICYCLE MODEL
#
# The rear axle follows a 60 m road section. 
#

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


def system_step_scenario_nominal(x : Array, u : Array):
    pass

def system_step_scenario_lateral_impulse(x : Array, u : Array):
    pass

def system_step_scenario_wheelbase_mismatch(x : Array, u : Array):
    pass

