from abc import ABCMeta, abstractmethod

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon

from module_3_1_learning_mpc.cautious_mpc import MPCResult


Array = NDArray[np.float64]


class Track(metaclass=ABCMeta):

    def __init__(self, half_width):
        super().__init__()
        self.half_width = half_width
        
    @property
    @abstractmethod
    def length(self) -> float:
        """ Centerline length in metres."""
        raise NotImplementedError()

    @abstractmethod
    def pose_at(self, s : float) -> Array:
        """Centerline [x, y, tan(heading)] at distance s, wrapped each lap."""
        raise NotImplementedError()
    
    @abstractmethod
    def project(self, p : Array) -> tuple[float, float]:
        """ Closest centerline distance s and signed lateral error (left positive).
            The first two coordinates of point are x and y.
        """
        raise NotImplementedError()
    
    @abstractmethod
    def contains(self, p : Array) -> bool:
        raise NotImplementedError()


class TrackEnvironment:
    """ Rear-axle bicycle state [x, y, heading], control [speed, steering].

        Position and wheelbase are in metres, speed in m/s, angles in radians.
        Steering is positive to the left. Optional independent Gaussian noise is
        added once per simulation step. The three standard deviations are in
        metres, metres and radians per step. Their defaults give a deterministic run.
    """

    def __init__(self, track : Track, dt=0.2, wheelbase=0.45, process_noise_std=(0.0, 0.0, 0.0), seed=None):
        if not ((np.isfinite(dt) and dt > 0) and (np.isfinite(wheelbase) and wheelbase > 0)):
            raise ValueError("dt and wheelbase must be finite and positive")
        self.track = track
        self.dt = dt
        self.wheelbase = wheelbase
        std = np.array(process_noise_std, dtype=float)
        if std.shape != (3,) or not np.isfinite(std).all() or np.any(std < 0):
            raise ValueError("process_noise_std must contain three finite nonnegative values")
        self.process_noise_std = std.copy()
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, s=0.0, lateral_offset=0.0, heading_error=0.0) -> Array:
        """Place the rear axle at a chosen distance along and across the track."""
        init_pose = self.track.pose_at(s)
        c, s = np.cos(init_pose[2]), np.sin(init_pose[2])
        self.state = init_pose + np.array([-lateral_offset * s, lateral_offset * c, heading_error])
        return self.state.copy()

    def nominal_dynamics(self, state : Array, control : Array):
        """Predict one time step with constant speed and steering."""
        x, y, th = state
        speed, steering = control
        if not -np.pi / 2 < steering < np.pi / 2:
            raise ValueError("Steering must lie strictly between -pi/2 and pi/2")
        distance = speed * self.dt
        turn = distance * np.tan(steering) / self.wheelbase

        # The bike follows a circular arc. Its chord points in the midpoint
        # heading; np.sin(a)/a tends to one for straight motion.
        half_turn = turn / 2
        chord = distance if half_turn == 0 else distance * np.sin(half_turn) / half_turn
        mid_heading = th + half_turn
        return np.array([x + chord * np.cos(mid_heading),
                         y + chord * np.sin(mid_heading),
                         th + turn])

    def step(self, control : Array):
        """Advance the simulated vehicle and return a copy of the new state."""
        predicted = self.nominal_dynamics(self.state, control)
        self.state = predicted + self.rng.normal(scale=self.process_noise_std)
        return self.state.copy()


class TrackVisualizer:
    """Draw vehicle states [x, y, th] in metres and radians.

    Call update() after a solve. Use fig.savefig(...) for a static image or
    plt.pause(...) in a simulation loop to process interactive window events.
    """

    def __init__(self, track : Track):
        self.fig, self.ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
        ax = self.ax
        ax.set_aspect("equal")
        ax.set_facecolor("#fafaf8")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title("Cautious MPC on a closed track", loc="left", weight="bold")
        ax.spines[["right", "top"]].set_visible(False)

        distances = np.linspace(0, track.length, 481)
        poses = np.array([track.pose_at(s) for s in distances])
        centers = poses[:, :2]
        normals = np.column_stack((-np.sin(poses[:, 2]), np.cos(poses[:, 2])))
        left = centers + track.half_width * normals
        right = centers - track.half_width * normals
        road = np.vstack((left, right[::-1]))
        ax.fill(road[:, 0], road[:, 1], color="#e0e6e7", linewidth=0, zorder=0)
        for edge in (left, right):
            ax.plot(*edge.T, color="#71818a", linewidth=1, zorder=1)
        centerline, = ax.plot(*centers.T, color="#89969b", linestyle="--", linewidth=0.9, label="Track centerline")
        # Keep the camera fixed as the car moves.
        ax.margins(0.08)
        ax.autoscale_view()
        ax.set_autoscale_on(False)

        self.history_line, = ax.plot([], [], color="#105979", linewidth=2, label="Driven path", zorder=3)
        
        self.prediction_line, = ax.plot([], [], ".-", color="#b94a14", linewidth=1.6, label="MPC prediction", zorder=4)
        
        self.vehicle = Polygon(np.zeros((3, 2)), color="#133645", zorder=5)
        self.vehicle.set_visible(False)
        ax.add_patch(self.vehicle)
        
        self.marker_length = 0.8 * track.half_width

        # For Gaussian (x,y), the 95% contour uses a chi-square quantile with
        # two degrees of freedom. Its semiaxes are sqrt(quantile * eigenvalue).
        self.position_quantile = chi2.ppf(0.95, df=2)
        self.ellipses = [
            ax.add_patch(
                Ellipse((0, 0), 0, 0, facecolor="#ffc38e", edgecolor="#ac582a", alpha=0.5, visible=False))
            for _ in range(5)]
        
        handles = [
            self.history_line, self.prediction_line, centerline,
            Ellipse((0, 0), 1, 1, facecolor="#ffc38e", edgecolor="#ac582a", label="95% position ellipse")]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)

    def update(self, history, prediction : MPCResult = None):
        """Show measured poses and an optional MPCResult.

        history is a nonempty sequence of [x, y, heading] rows.
        The ellipses show marginal position uncertainty at selected future steps.
        """
        history = np.atleast_2d(history)
        if history.shape[0] < 1 or history.shape[1] != 3:
            raise ValueError("history must contain one or more [x, y, heading] rows")
        self.history_line.set_data(history[:, 0], history[:, 1])

        x, y, th = history[-1]
        forward = np.array([np.cos(th), np.sin(th)])
        left = np.array([-forward[1], forward[0]])
        # A directional marker centered on the rear-axle state.
        local_triangle = [0.7 * forward, -0.3 * forward + 0.3 * left, -0.3 * forward - 0.3 * left]
        self.vehicle.set_xy([x, y] + self.marker_length * np.array(local_triangle))
        self.vehicle.set_visible(True)

        for ellipse in self.ellipses:
            ellipse.set_visible(False)
        
        if prediction is None:
            self.prediction_line.set_data([], [])
        else:
            states = prediction.states
            self.prediction_line.set_data(states[:, 0], states[:, 1])
            horizon = len(states) - 1
            count = min(horizon, len(self.ellipses))
            steps = np.linspace(1, horizon, count, dtype=int)
            for ellipse, i in zip(self.ellipses, steps):
                ellipse : Ellipse
                covariance = prediction.covariances[i, :2, :2]
                variances, axes = np.linalg.eigh(covariance)
                if variances[-1] <= 0:
                    continue
                diameters = 2 * np.sqrt(self.position_quantile * np.maximum(variances, 0))
                major_axis = axes[:, -1]
                ellipse.center = states[i, :2]
                ellipse.width, ellipse.height = diameters[::-1]
                ellipse.angle = np.degrees(np.arctan2(major_axis[1], major_axis[0]))
                ellipse.set_visible(True)

        self.fig.canvas.draw_idle()
