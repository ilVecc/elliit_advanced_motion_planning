import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

# environment parameters
DT = 0.05                 # seconds per control update
S_GOAL = 65.0             # m along the centerline
ROAD_HALF_WIDTH = 1.55    # m from the centerline

# bike parameters
WHEELBASE = 1.3     # [m]
MAX_SPEED = 15.0    # [m/s]
INPUT_BOUNDS = [
    (-np.deg2rad(35), np.deg2rad(35)),  # steering angle [rad]
    (-3.0, 2.0),                        # acceleration [m/s²])
]


#
# ROAD MODEL
#
# Road curvature varies with progress and goes smoothly to zero at both ends. 
#

def _road_curvature_simple(s : float) -> float:
    """ Signed centerline curvature [1/m], positive is a left turn.
        This road formula is just an example, to see the road trajectory, 
        recall that curvature in a plane is simply the second derivative 
        of the path, so take two integrals (see `plot_episode`).
    """
    if 0.0 < s < S_GOAL:
        return np.sin(np.pi * s / S_GOAL) ** 2 / 35.0
    return 0.0

def _road_curvature_large(s : float) -> float:
    """ Signed centerline curvature [1/m], positive is a left turn.
        This road formula is just an example, to see the road trajectory, 
        recall that curvature in a plane is simply the second derivative 
        of the path, so take two integrals (see `plot_episode`).
    """
    if 0.0 < s < S_GOAL:
        return np.sin(4*np.pi * s / S_GOAL) ** 2 / 6.0
    return 0.0

def _road_curvature_complex(s : float) -> float:
    """ Signed centerline curvature [1/m], positive is a left turn.
        This road formula is just an example, to see the road trajectory, 
        recall that curvature in a plane is simply the second derivative 
        of the path, so take two integrals (see `plot_episode`).
    """
    if 0.0 < s < S_GOAL:
        return np.cos(4.9*np.pi*s/S_GOAL) * np.sin(3.32*np.pi * s / S_GOAL) ** 2 / 1.7
    return 0.0


# _road_curvature = _road_curvature_simple  # __OLD__
# _road_curvature = _road_curvature_large
_road_curvature = _road_curvature_complex  # __OKISH__  __BROKEN__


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

