import argparse
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

from cautious_mpc import CautiousMPC
from track_env import Track, TrackEnvironment


Array = NDArray[np.float64]

class RomanCircusTrack(Track):
    """ A counterclockwise oval track made of two horizontal straights joined by semicircles.
    """

    def __init__(self):
        super().__init__(half_width=0.6)
        self.straight_length: float = 6.0
        self.radius: float = 2.0
        

    def __post_init__(self):
        dimensions = (self.straight_length, self.radius, self.half_width)
        if not all(np.isfinite(size) and size > 0 for size in dimensions):
            raise ValueError("Track dimensions must be finite and positive")
        if self.half_width >= self.radius:
            raise ValueError("half_width must be smaller than the bend radius")

    @property
    def length(self) -> float:
        """Centerline length in metres."""
        return 2 * self.straight_length + 2 * np.pi * self.radius

    def pose_at(self, s : float) -> Array:
        """Centerline [x, y, tan(heading)] at distance s, wrapped each lap."""
        s = s % self.length
        straight_length = self.straight_length
        end_x = straight_length / 2
        r = self.radius
        bend_length = np.pi * r

        # 1) Lower straight, heading east.
        if s < straight_length:
            return np.array([-end_x + s, -r, 0.0])
        # 2) Right semicircle, turning from east to west.
        s -= straight_length
        if s < bend_length:  
            heading = s / r
            return np.array([end_x + r * np.sin(heading), -r * np.cos(heading), heading])
        # 3) Upper straight, heading west.
        s -= bend_length
        if s < straight_length:  
            return np.array([end_x - s, r, np.pi])
        # 4) Left semicircle, turning back to the start.
        s -= straight_length
        heading = np.pi + s / r
        return np.array([-end_x + r * np.sin(heading), -r * np.cos(heading), heading])

    def project(self, p : Array) -> tuple[float, float]:
        """Closest centerline distance s and signed lateral error (left positive).

        The first two coordinates of point are x and y. On the line equidistant
        from both straights the lower straight is chosen.
        """
        x, y = p[:2]
        straight_length = self.straight_length
        end_x = straight_length / 2
        r = self.radius
        
        
        if x > end_x:
            dx = x - end_x
            heading = np.arctan2(y, dx) + np.pi / 2
            return straight_length + r * heading, r - np.hypot(dx, y)
        
        if x < -end_x:
            dx = x + end_x
            # Angle swept on the left bend, measured from its top.
            swept = np.arctan2(-dx, y)
            return (2 * straight_length + np.pi * r + r * swept) % self.length, r - np.hypot(dx, y)
        
        if y <= 0:
            return x + end_x, r + y
        
        return straight_length + np.pi * r + end_x - x, r - y

    def contains(self, p : Array) -> bool:
        """Whether the point lies between the two track edges, including them."""
        _, lateral_error = self.project(p)
        return abs(lateral_error) <= self.half_width + 1e-12


def make_controller(env : TrackEnvironment, target_speed=1.8, horizon=5):
    """Track the centerline and penalize departures from the requested speed."""
    track = env.track
    # Split the 5% violation allowance evenly between the two track edges.
    quantile = NormalDist().inv_cdf(0.975)

    def track_errors(state):
        progress, lateral = track.project(state[:2])
        heading = track.pose_at(progress)[2]
        normal = np.array([-np.sin(heading), np.cos(heading)])
        return lateral, state[2] - heading, normal

    def tracking_cost(state, covariance):
        lateral, heading_error, normal = track_errors(state)
        lateral_variance = normal @ covariance[:2, :2] @ normal
        # E[e^2] = mean(e)^2 + var(e) for the locally linear lateral error.
        # The periodic heading penalty works across a full lap.
        return 6.0 * (lateral**2 + lateral_variance) + 2.0 * (1.0 - np.cos(heading_error))

    def stage_cost(state, control, covariance):
        speed, steering = control
        return tracking_cost(state, covariance) + (speed - target_speed)**2 + 0.04 * steering**2

    def track_margins(state, covariance):
        lateral, _, normal = track_errors(state)
        variance = normal @ covariance[:2, :2] @ normal
        tightened_width = track.half_width - quantile * np.sqrt(max(0.0, variance))
        return np.array([tightened_width - lateral, tightened_width + lateral])

    # No training data are needed for this demo. Uncertainty here comes from
    # the same additive process noise used in env.step().
    return CautiousMPC(
        horizon=horizon,
        nominal_dynamics=env.nominal_dynamics,
        gp_mean=lambda x, u: np.zeros(3),
        gp_covariance=lambda x, u: np.zeros((3, 3)),
        disturbance_matrix=np.eye(3),
        process_noise_covariance=np.diag(env.process_noise_std**2),
        feedback_gains=np.zeros((2, 3)),
        stage_cost=stage_cost,
        terminal_cost=lambda x, cov: 3.0 * tracking_cost(x, cov),
        state_margin=track_margins,
        input_lower=np.array([0.0, -0.55]),
        input_upper=np.array([2.5, 0.55]),
        initial_guess=np.tile([target_speed, 0.0], (horizon, 1)),
        tol=1e-5,
    )


def run_demo(save_path=None, steps=None):
    """Animate one lap, or run for a fixed number of applied control steps."""
    if steps is not None and steps < 0:
        raise ValueError("steps must be nonnegative")

    # Select the backend before importing pyplot when running without a display.
    import matplotlib
    if save_path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from track_env import TrackVisualizer

    track = RomanCircusTrack()
    env = TrackEnvironment(track, dt=0.25, process_noise_std=(0.025, 0.025, 0.012), seed=7)
    
    state = env.reset(s=track.length*0.05, lateral_offset=0.12)
    controller = make_controller(env)
    
    visualizer = TrackVisualizer(track)
    
    history = [state.copy()]
    progress, _ = track.project(state[:2])
    distance_driven = 0.0
    if not save_path:
        plt.show(block=False)

    step = 0
    while True:
        if not save_path and not plt.fignum_exists(visualizer.fig.number):
            return
        prediction = controller.solve(state)
        if not prediction.success:
            raise RuntimeError(f"MPC failed at step {step}: {prediction.message}")

        done = distance_driven >= track.length if steps is None else step >= steps
        if not save_path or done:
            visualizer.update(np.asarray(history), prediction)
        if done:
            break
        if not save_path:
            plt.pause(0.015)

        state = env.step(prediction.inputs[0])
        history.append(state.copy())
        controller.shift_warm_start(prediction)
        new_progress, _ = track.project(state[:2])
        # Unwrap the arc length when the vehicle crosses the start line.
        advance = (new_progress - progress + track.length / 2) % track.length - track.length / 2
        distance_driven += advance
        progress = new_progress
        step += 1

    print(f"{step} controls applied, {distance_driven:.2f} m of centerline covered.")
    if save_path:
        visualizer.fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(visualizer.fig)
    else:
        plt.show(block=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", metavar="IMAGE", help="save the last frame without opening a window")
    parser.add_argument("--steps", type=int, help="simulate this many steps (default: one lap)")
    args = parser.parse_args()
    run_demo(args.save, args.steps)
