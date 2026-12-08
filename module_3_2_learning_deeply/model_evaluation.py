import argparse
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
import json

from enum import StrEnum

import numpy as np

from expert_mpc import DT, S_GOAL, INPUT_BOUNDS, MAX_SPEED, ROAD_HALF_WIDTH, MAX_STEPS
from expert_mpc import stage_cost, system_step

from learned_models import LearnedModels, load_episodes


class Outcomes(StrEnum):
    TIMEOUT = "timeout",
    INVALID = "invalid control",
    VIOLATION = "state constraint violation",
    SUCCESS = "success",
    MISSED = "missed goal",
    
    


def rollout_policy(model, x0=(0.0, 0.0, 0.0, 0.0), v_tgt=6.0):

    x = np.array(x0, dtype=float)
    if not (0 <= x[0] < S_GOAL and abs(x[1]) <= ROAD_HALF_WIDTH and 0 <= x[3] <= MAX_SPEED and 0 < v_tgt <= MAX_SPEED):
        raise ValueError("Check the initial road position, lane offset, and speeds.")

    hist_x, hist_u, hist_c = [x], [], []
    lb, ub = np.asarray(INPUT_BOUNDS).T
    tol = 1e-5  # Matches the expert solver's feasibility tolerance.
    outcome = Outcomes.TIMEOUT

    for _ in range(MAX_STEPS):
        # compute input using policy
        u = LearnedModels.predict_actions(model, x, v_tgt)
        
        # check input violation
        if not (np.isfinite(u).all() and (lb - tol <= u).all() and (u <= ub + tol).all()):
            # we will never enter here since `.predict_actions` clips the command
            outcome = Outcomes.INVALID
            break
        
        # advance system
        x_new = system_step(x, u)
        c = stage_cost(x, u, v_tgt)
        # store history
        hist_x.append(x_new)
        hist_u.append(u)
        hist_c.append(c)

        # check state violation
        if not (np.isfinite(x_new).all() and abs(x_new[1]) <= ROAD_HALF_WIDTH + tol and -tol <= x_new[3] <= MAX_SPEED + tol):
            outcome = Outcomes.VIOLATION
            break
        
        # check goal reached
        if x_new[0] >= S_GOAL:
            # interpolate within last time step to check lateral error when crossing finish-line
            fraction = (S_GOAL - x[0]) / (x_new[0] - x[0])
            e_lat_final = x[1] + fraction * (x_new[1] - x[1])
            outcome = Outcomes.SUCCESS if abs(e_lat_final) <= 0.2 else Outcomes.MISSED
            break
        
        # prepare next iteration
        x = x_new

    return dict(
        states=np.asarray(hist_x), 
        controls=np.asarray(hist_u).reshape(-1, 2),
        stage_costs=np.asarray(hist_c), 
        target_speed=v_tgt, 
        dt=DT,
        s_goal=S_GOAL,
        outcome=outcome)


def evaluate_models(model_policy, model_value, test_episodes):
    
    u_errs, V_errs, V0_errs, V0 = [], [], [], []
    expert_costs, policy_costs = [], []
    outcomes = defaultdict(int)

    for demo in tqdm(test_episodes, desc="Evaluating demos"):
        # A terminal sample has a zero return and no action. Score both networks
        # on the preceding states where a control decision is actually needed.
        xs = demo["states"][:-1]
        v_tgt = demo["target_speed"]
        expert_u = demo["controls"]
        expert_V = demo["cost_to_go"]
        policy_u = LearnedModels.predict_actions(model_policy, xs, v_tgt)
        policy_V = LearnedModels.predict_values(model_value, xs, v_tgt)
        
        u_err = np.abs(policy_u - expert_u)
        V_err = np.abs(policy_V - expert_V[:-1])
        u_errs.append(u_err)
        V_errs.append(V_err)
        V0.append(expert_V[0])
        V0_errs.append(V_err[0])

        drive = rollout_policy(model_policy, xs[0], v_tgt)
        
        outcome = drive["outcome"]
        outcomes[outcome] += 1
        
        # compare costs only on policy successes
        if outcome == Outcomes.SUCCESS:
            expert_costs.append(demo["stage_costs"].sum())
            policy_costs.append(drive["stage_costs"].sum())

    steering_mae, acceleration_mae = np.concatenate(u_errs).mean(axis=0)
    return {
        "test_episodes": len(test_episodes),
        "expert_successes": len(test_episodes),  # run_episode only returns on success
        "policy_successes": len(policy_costs),
        "policy_outcomes": dict(outcomes),
        "u_d_mae": float(np.rad2deg(steering_mae)),  # steering in [deg]
        "u_a_mae": float(acceleration_mae),  # acceleration in [m/s^2]
        "V_mae": float(np.concatenate(V_errs).mean()),  # value-function MAE
        "V0_mae": float(np.mean(V0_errs)),  # initial value-function MAE
        # "mean_true_V0": float(np.mean(V0)),  # mean true initial value-function
        "expert_mean_cost_on_successes": float(np.mean(expert_costs)) if expert_costs else None,
        "policy_mean_cost_on_successes": float(np.mean(policy_costs)) if policy_costs else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("training_results"))
    parser.add_argument("--seed", type=int, default=11122026)
    args = parser.parse_args()
    
    if not args.results.exists():
        raise ValueError("--results must be an existing folder")
    
    split = np.load(args.results/"dataset_split.npz", allow_pickle=True)
    data_test = load_episodes(split["test"])
    
    model_policy = LearnedModels.load(args.results/"model_policy.pkl")
    model_value = LearnedModels.load(args.results/"model_value.pkl")
    
    results = evaluate_models(model_policy, model_value, data_test)
    print(json.dumps(results, indent=2))
    
    # record held-out drive identities so results and plots can be reproduced.
    report = {
        "episodes": {
            name: [p.name for p in paths] 
            for name, paths in split.items()}, 
        "metrics": results}
    with open(args.results/"evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)



if __name__ == "__main__":
    main()
