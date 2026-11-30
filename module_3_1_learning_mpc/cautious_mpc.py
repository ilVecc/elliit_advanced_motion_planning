from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from numpy.typing import NDArray
import scipy.optimize as sci_opt

Array = NDArray[np.float64]


@dataclass
class MPCResult:
    """ Result of one MPC solve. 
        Use only `inputs[0]` on the system.
    """
    inputs: Array       # (horizon, input_dim), optimized mean inputs
    states: Array       # (horizon + 1, state_dim), predicted means
    covariances: Array  # (horizon + 1, state_dim, state_dim)
    objective: float
    success: bool
    message: str


class CautiousMPC:
    """ MPC using nominal dynamics plus an additive GP disturbance model:
        
        `x_next = nominal_dynamics(x, u) + disturbance_matrix @ (GP(x,u) + w)`

        Constraint callbacks must return margins that are >= 0 when feasible.
        E.g., `g(x) <= b` is done as `lambda mean, cov: np.array([b - g(mean, cov)])`.

        Decision variables are the horizon's mean inputs. State means and covariances
        are rolled out with the paper's first-order Gaussian approximation (Eq. 8), and
        the constraints are user-supplied deterministic tightenings (Eq. 11d-e).
    """

    def __init__(
        self,
        horizon: int,
        nominal_dynamics: Callable[[Array, Array], Array],
        gp_mean: Callable[[Array, Array], Array],
        gp_covariance: Callable[[Array, Array], Array],
        disturbance_matrix: Array,
        process_noise_covariance: Array,
        stage_cost: Callable[[Array, Array, Array], float],
        terminal_cost: Callable[[Array, Array], float],
        feedback_gains: Array,
        input_lower: Array,
        input_upper: Array,
        state_margin: Optional[Callable[[Array, Array], Array]] = None,
        input_margin: Optional[Callable[[Array, Array], Array]] = None,
        initial_guess: Optional[Array] = None,
        max_iter: int = 200,
        tol: float = 1e-6,
    ) -> None:
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        self.horizon = int(horizon)
        self.f = nominal_dynamics
        self.gp_mean = gp_mean
        self.gp_cov = gp_covariance
        self.Bd = disturbance_matrix
        self.Qw = process_noise_covariance
        self.stage_cost = stage_cost
        self.terminal_cost = terminal_cost
        self.K = feedback_gains
        self.u_lb = input_lower
        self.u_ub = input_upper
        self.state_margin = state_margin
        self.input_margin = input_margin
        self.max_iter = max_iter
        self.tol = tol

        if self.u_lb.shape != self.u_ub.shape:
            raise ValueError("input_lower and input_upper must have equal shape")
        if np.any(self.u_lb > self.u_ub):
            raise ValueError("each input lower bound must be <= its upper bound")
        if self.Bd.ndim != 2 or self.Qw.shape != (self.Bd.shape[1],) * 2:
            raise ValueError("process noise covariance must match disturbance dimension")
        if self.K.ndim == 2:
            self.K = np.broadcast_to(self.K, (self.horizon,) + self.K.shape).copy()
        if self.K.shape != (self.horizon, self.u_lb.size, self.Bd.shape[0]):
            raise ValueError("feedback_gains must have shape (horizon, input_dim, state_dim)")

        if initial_guess is None:
            initial_guess = np.zeros((self.horizon, self.u_lb.size))
        self.initial_guess = initial_guess.reshape(self.horizon, self.u_lb.size)

    @staticmethod
    def _jacobian(f: Callable[[Array], Array], x: Array) -> Array:
        """Central finite-difference Jacobian (no hand-derived derivatives)."""
        y = f(x)
        jac = np.empty((y.size, x.size), dtype=float)
        dirs = np.eye(x.size, dtype=float)
        for j in range(x.size):
            h = 1e-6 * max(1.0, abs(x[j]))
            offset = dirs[j,:] * h
            jac[:, j] = (f(x + offset) - f(x - offset)) / (2.0 * h)
        return jac

    def _rollout(self, x0: Array, P0: Array, inputs: Array) -> tuple[Array, Array]:
        n, N = x0.size, self.horizon
        means = np.empty((N + 1, n))
        covs = np.empty((N + 1, n, n))
        means[0], covs[0] = x0, P0

        for i in range(N):
            mean, covariance, u = means[i], covs[i], inputs[i]
            gp_mu = self.gp_mean(mean, u)
            gp_cov = self.gp_cov(mean, u)
            next_mean = self.f(mean, u) + self.Bd @ gp_mu

            # Eq. 8b: linearize the closed-loop dynamics around the predicted mean.
            gain = self.K[i]

            def closed_loop_dynamics(x: Array) -> Array:
                applied_u = u + gain @ (x - mean)
                return self.f(x, applied_u) + self.Bd @ self.gp_mean(x, applied_u)

            A_tilde = self._jacobian(closed_loop_dynamics, mean)
            disturbance_cov = gp_cov + self.Qw
            next_cov = A_tilde @ covariance @ A_tilde.T + self.Bd @ disturbance_cov @ self.Bd.T
            # Remove tiny numerical asymmetry from matrix products.
            next_cov = 0.5 * (next_cov + next_cov.T)
            means[i+1], covs[i+1] = next_mean, next_cov

        return means, covs

    def solve(self, state: Array, state_cov: Optional[Array] = None) -> MPCResult:
        """ Solve one MPC problem at the current state estimate.
        """
        x0 = state
        P0 = np.zeros((x0.size, x0.size)) if state_cov is None else state_cov
        if P0.shape != (x0.size, x0.size):
            raise ValueError("state_covariance must have shape (state_dim, state_dim)")
        if self.Bd.shape[0] != x0.size:
            raise ValueError("disturbance_matrix row count must match state dimension")

        def unpack(z: Array) -> Array:
            return z.reshape(self.horizon, self.u_lb.size)

        def objective(z: Array) -> float:
            inputs = unpack(z)
            state_means, state_covs = self._rollout(x0, P0, inputs)
            cost_to_go = sum([self.stage_cost(state_means[i], inputs[i], state_covs[i]) for i in range(self.horizon)])
            return cost_to_go + self.terminal_cost(state_means[-1], state_covs[-1])

        def margins(z: Array) -> Array:
            inputs = unpack(z)
            state_means, state_covs = self._rollout(x0, P0, inputs)
            all_margins = []
            if self.state_margin is not None:
                all_margins.extend([self.state_margin(state_means[i+1], state_covs[i+1]) for i in range(self.horizon)])
            if self.input_margin is not None:
                for i in range(self.horizon):
                    input_cov = self.K[i] @ state_covs[i] @ self.K[i].T
                    all_margins.append(self.input_margin(inputs[i], input_cov))
            return np.concatenate(all_margins) if all_margins else np.ones(1)

        lb = np.tile(self.u_lb, self.horizon)
        ub = np.tile(self.u_ub, self.horizon)
        result = sci_opt.minimize(
            objective,
            self.initial_guess.reshape(-1),
            method="SLSQP",
            bounds=sci_opt.Bounds(lb, ub),
            constraints=[{"type": "ineq", "fun": margins}],
            options={"maxiter": self.max_iter, "ftol": self.tol, "disp": False},
        )

        opt_inputs = unpack(result.x)
        state_means, state_covs = self._rollout(x0, P0, opt_inputs)
        return MPCResult(
            inputs=opt_inputs,
            states=state_means,
            covariances=state_covs,
            objective=float(result.fun),
            success=bool(result.success),
            message=str(result.message),
        )

    def shift_warm_start(self, result: MPCResult) -> None:
        """Use the previous solution shifted by one step as the next initial guess."""
        self.initial_guess[:-1] = result.inputs[1:]
        self.initial_guess[-1] = result.inputs[-1]


if __name__ == "__main__":
    
    # Minimal runnable smoke example: 1-dof linear system with zero mean/variance GP.
    
    def nominal(x: Array, u: Array) -> Array:
        return np.array([x[0] + u[0]])

    def zero_gp_mean(x: Array, u: Array) -> Array:
        return np.zeros(1)

    def zero_gp_covariance(x: Array, u: Array) -> Array:
        return np.zeros((1, 1))

    def stage_cost(x: Array, u: Array, covariance: Array) -> float:
        return float((x[0] - 1.0) ** 2 + 0.1 * u[0] ** 2)

    def terminal_cost(x: Array, covariance: Array) -> float:
        return float(5.0 * (x[0] - 1.0) ** 2)

    controller = CautiousMPC(
        horizon=10,
        nominal_dynamics=nominal,
        gp_mean=zero_gp_mean,
        gp_covariance=zero_gp_covariance,
        disturbance_matrix=np.array([[1.0]]),
        process_noise_covariance=np.zeros((1, 1)),
        stage_cost=stage_cost,
        terminal_cost=terminal_cost,
        feedback_gains=np.array([[0.0]]),
        input_lower=np.array([-0.5]),
        input_upper=np.array([0.5]),
    )
    
    solution = controller.solve(np.array([0.0]))
    print("success:", solution.success, solution.message)
    print("first input:", solution.inputs[0])
