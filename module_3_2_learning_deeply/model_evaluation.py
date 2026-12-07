import argparse
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

from enum import StrEnum

import numpy as np

from expert_mpc import DT, S_GOAL, INPUT_BOUNDS, MAX_SPEED, ROAD_HALF_WIDTH
from expert_mpc import stage_cost, system_step

import json
from learned_models import LearnedModels
from model_training import load_episodes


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

    for _ in range(500):
        # compute input using policy
        u = model.action(x, v_tgt)
        
        # check input violation
        if not (np.isfinite(u).all() and (lb - tol <= u).all() and (u <= ub + tol).all()):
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


def evaluate(model, test_episodes):
    
    if not len(test_episodes):
        raise ValueError("Provide at least one held-out demonstration.")
    
    action_errors, value_errors, start_value_errors, start_values = [], [], [], []
    expert_costs, policy_costs = [], []
    outcomes = defaultdict(int)

    for demo in tqdm(test_episodes, desc="Evaluating demos"):
        # A terminal sample has a zero return and no action. Score both networks
        # on the preceding states where a control decision is actually needed.
        states = demo["states"][:-1]
        v_tgt = demo["target_speed"]
        actions = model.action(states, v_tgt)
        values = model.value(states, v_tgt).reshape(-1)
        
        act_err = np.abs(actions - demo["controls"])
        val_err = np.abs(values - demo["cost_to_go"][:-1])
        action_errors.append(act_err)
        value_errors.append(val_err)
        start_value_errors.append(val_err[0])
        start_values.append(demo["cost_to_go"][0])

        drive = rollout_policy(model, states[0], v_tgt)
        
        outcome = drive["outcome"]
        outcomes[outcome] += 1
        
        if outcome == Outcomes.SUCCESS:
            # Compare costs only for matching starts where both runs finished.
            expert_costs.append(demo["stage_costs"].sum())
            policy_costs.append(drive["stage_costs"].sum())

    steering_mae, acceleration_mae = np.concatenate(action_errors).mean(axis=0)
    return {
        "test_episodes": len(test_episodes),
        "expert_successes": len(test_episodes),  # run_episode only returns on success
        "policy_successes": len(policy_costs),
        "policy_outcomes": dict(outcomes),
        "steering_mae_deg": float(np.rad2deg(steering_mae)),
        "acceleration_mae_m_s2": float(acceleration_mae),
        "value_mae": float(np.concatenate(value_errors).mean()),
        "initial_value_mae": float(np.mean(start_value_errors)),
        "mean_true_initial_value": float(np.mean(start_values)),
        "expert_mean_cost_on_matched_successes": float(np.mean(expert_costs)) if expert_costs else None,
        "policy_mean_cost_on_matched_successes": float(np.mean(policy_costs)) if policy_costs else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("training_results"))
    parser.add_argument("--seed", type=int, default=11122026)
    args = parser.parse_args()
    
    if not args.results.exists():
        raise ValueError("--results must be an existing folder")
    
    split = np.load(args.results/"dataset_split.npz", allow_pickle=True)
    models = LearnedModels.load(args.results/"models.npz")
    
    results = evaluate(models, load_episodes(split["test"]))
    print(json.dumps(results, indent=2))
    
    # record held-out drive identities so results and plots can be reproduced.
    report = {
        "episodes": {name: [p.name for p in paths] for name, paths in split.items()}, 
        "metrics": results}
    (args.results/"evaluation_report.json").write_text(json.dumps(report, indent=2) + "\n")



if __name__ == "__main__":
    main()
