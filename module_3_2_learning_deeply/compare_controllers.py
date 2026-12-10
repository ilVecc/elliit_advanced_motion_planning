import argparse
import csv
import json
from tqdm import tqdm
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from environment import DT, INPUT_BOUNDS, MAX_SPEED, ROAD_HALF_WIDTH, S_GOAL, WHEELBASE, system_step

from expert_mpc import ExpertMPC, HORIZON, MAX_STEPS, stage_cost
from learned_controllers import ShortHorizonMPC, SHORT_HORIZON, PolicyController
from learned_models import LearnedModels
from model_evaluation import Outcomes

import warnings
warnings.filterwarnings("ignore")
    

SCENARIOS = ("nominal", "lateral_impulse", "wheelbase_mismatch")
IMPULSE_MAGNITUDE = 0.45
WHEELBASE_MISMATCH_RATIO = 1.15



def rollout_controller(controller, x0, v_tgt, scenario="nominal", impulse_sign=1):
    """ Drive one controller; return trajectories and the real stage costs incurred.
    """
    x = np.array(x0, dtype=float)
    if not (0 <= x[0] < S_GOAL and abs(x[1]) <= ROAD_HALF_WIDTH and 0 <= x[3] <= MAX_SPEED and 0 < v_tgt <= MAX_SPEED):
            raise ValueError("Check the initial road position, lane offset, and speeds.")
    
    if scenario not in SCENARIOS or impulse_sign not in (-1, 1):
        raise ValueError("Check scenario and supply an impulse_sign of +1 or -1.")
    impulse_station = (x[0] + S_GOAL) / 2
    impulse_when = -1
    
    
    hist_x, hist_u, hist_c, u_timing = [x], [], [], []
    lb, ub = np.asarray(INPUT_BOUNDS).T
    tol = 1e-5  # Expert solver's constraint tolerance.
    outcome, detail = Outcomes.TIMEOUT, ""
    controller.reset()
    e_lat_final = np.inf
    
    for _ in range(MAX_STEPS):
        time_init = perf_counter_ns()
        try:
            u = controller.action(x, v_tgt)
        except RuntimeError as error:
            outcome, detail = Outcomes.FAILURE, str(error)
            break
        finally:
            u_timing.append((perf_counter_ns() - time_init) / 1e6)
        
        if not (np.isfinite(u).all() and (lb - tol < u).all() and (u < ub + tol).all()):
            outcome = Outcomes.INVALID
            break

        x_new = system_step(x, u)
        
        if scenario == "wheelbase_mismatch":
            # Only the plant yaw rate changes; every controller predicts nominally.
            nominal_yaw_rate = x[3] * np.tan(u[0]) / WHEELBASE
            x_new[2] += DT * nominal_yaw_rate * (1.0 / WHEELBASE_MISMATCH_RATIO - 1.0)
        
        if scenario == "lateral_impulse" and impulse_when < 0 and x_new[0] >= impulse_station:
            impulse_when = len(hist_x) - 1
            x_new[1] += impulse_sign * IMPULSE_MAGNITUDE
        
        hist_x.append(x_new)
        hist_u.append(u)
        hist_c.append(stage_cost(x, u, v_tgt))

        # check state violation
        if not (np.isfinite(x_new).all() and abs(x_new[1]) <= ROAD_HALF_WIDTH + tol and -tol <= x_new[3] <= MAX_SPEED + tol):
            outcome = Outcomes.VIOLATION
            break
        
        if x_new[0] >= S_GOAL:
            fraction = (S_GOAL - x[0]) / (x_new[0] - x[0])
            e_lat_final = x[1] + fraction * (x_new[1] - x[1])
            outcome = Outcomes.SUCCESS if abs(e_lat_final) <= 0.2 else Outcomes.MISSED
            break
        
        # move state forward (MPCs must handle the old plan autonomously)
        x = x_new

    return dict(
        states=np.asarray(hist_x), 
        controls=np.asarray(hist_u).reshape(-1, 2),
        stage_costs=np.asarray(hist_c), 
        action_ms=np.asarray(u_timing),
        impulse_index=impulse_when, 
        finish_offset_m=float(e_lat_final),
        dt=DT, 
        s_goal=S_GOAL, 
        target_speed=float(v_tgt),
        outcome=outcome, 
        detail=detail)


def recovery_time(e_lat, impulse_index):
    """ Time to the first of three consecutive samples within 0.10 m of center.
    """
    if impulse_index >= 0:
        for i in range(impulse_index, len(e_lat) - 2):
            if np.all(np.abs(e_lat[i:i + 3]) <= 0.10):
                return (i - impulse_index) * DT
    return None


def episode_metrics(drive):
    offsets = drive["states"][:, 1]
    return {
        "success": drive["outcome"] == "success", 
        "outcome": drive["outcome"],
        "detail": drive["detail"], 
        "target_speed": drive["target_speed"],
        "steps": len(drive["controls"]), 
        "action_calls": len(drive["action_ms"]),
        "realized_cost": float(drive["stage_costs"].sum()),
        "lateral_rms_m": float(np.sqrt(np.mean(offsets ** 2))),
        "max_abs_offset_m": float(np.max(np.abs(offsets))),
        "mean_action_ms": float(drive["action_ms"].mean()),
        "finish_offset_m": drive["finish_offset_m"] if np.isfinite(drive["finish_offset_m"]) else None,
        "impulse_index": drive["impulse_index"],
        "recovery_s": recovery_time(offsets, drive["impulse_index"]),
    }


def summarize(rows, names):
    """ All must finish a start for its cost/tracking to enter the paired means.
    """
    summary = {}
    for scenario in SCENARIOS:
        selected = [r for r in rows if r["scenario"] == scenario]
        if not selected:
            continue
        by_controller = {n: [r for r in selected if r["controller"] == n] for n in names}
        successes = [{r["episode"] for r in runs if r["success"]} for runs in by_controller.values()]
        paired = set.intersection(*successes)
        results = {}
        for name, runs in by_controller.items():
            matched = [r for r in runs if r["episode"] in paired]
            failures = {}
            for r in runs:
                if not r["success"]:
                    failures[r["outcome"]] = failures.get(r["outcome"], 0) + 1
            calls = sum(r["action_calls"] for r in runs)
            result = dict(
                successes=sum(r["success"] for r in runs), 
                attempts=len(runs),
                failures=failures, 
                action_calls=calls,
                mean_action_ms=sum(r["mean_action_ms"] * r["action_calls"] for r in runs) / calls)
            for field in ("realized_cost", "lateral_rms_m", "max_abs_offset_m", "steps"):
                result["paired_mean_" + field] = float(np.mean([r[field] for r in matched])) if matched else None
            if scenario == "lateral_impulse":
                recovered = [r["recovery_s"] for r in matched if r["recovery_s"] is not None]
                result["paired_recovered"] = len(recovered)
                result["paired_mean_recovery_s"] = float(np.mean(recovered)) if recovered else None
            results[name] = result
        summary[scenario] = dict(
            paired_success_episodes=sorted(paired), 
            controllers=results)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("training_results/dataset_split.npz"))
    parser.add_argument("--models", type=Path, default=Path("training_results"))
    
    parser.add_argument("--demos", type=Path, default=Path("demos_dataset"))
    parser.add_argument("--output", type=Path, default=Path("comparison_results"))
    parser.add_argument("--limit", type=int, help="Use the first N held-out episodes for a quick check.")
    args = parser.parse_args()
    
    if args.split.suffix != ".npz":
        raise ValueError("--split must be a compressed numpy array")
    split_test = np.load(args.split, allow_pickle=True)["test"]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        split_test = split_test[:args.limit]
    
    
    CONTROLLERS = {
        "expert": ExpertMPC(),
        "policy": PolicyController(model_policy=LearnedModels.load(args.models/"model_policy.pkl")),
        "short_value": ShortHorizonMPC(model_value=LearnedModels.load(args.models/"model_value.pkl"), horizon=SHORT_HORIZON),
    }
    
    args.output.mkdir(parents=True, exist_ok=True)
    
    csv_rows = []
    for index, path in enumerate(tqdm(split_test, desc="Episodes")):
        
        # load demo
        with np.load(path, allow_pickle=False) as demo:
            x0, v_tgt = demo["states"][0], float(demo["target_speed"])
            
        sign = 1 if index % 2 == 0 else -1
        for scenario in tqdm(SCENARIOS, leave=False, desc="Scenarios"):
            # create output folder
            subdir = args.output / "trajectories" / scenario
            subdir.mkdir(parents=True, exist_ok=True)
            # run each controller on the demo/scenario pair
            for ctrl_name in tqdm(CONTROLLERS.keys(), leave=False, desc="Controllers"):
                drive = rollout_controller(CONTROLLERS[ctrl_name], x0, v_tgt, scenario, sign)
                # save the drive
                trajectory = subdir / f"{path.stem}_{ctrl_name}.npz"
                np.savez_compressed(trajectory, **drive)
                
                csv_rows.append(dict(
                    episode=str(path), 
                    scenario=scenario, 
                    controller=ctrl_name,
                    requested_shift_m=sign * IMPULSE_MAGNITUDE if scenario == "lateral_impulse" else 0.0,
                    trajectory=str(trajectory.relative_to(args.output)), 
                    **episode_metrics(drive)))
        
    with (args.output / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
        writer.writeheader()
        writer.writerows(csv_rows)
    
    report = {
        "test_episodes_in_order": [str(path) for path in split_test],
        "settings": dict(
            dt_s=DT, 
            expert_horizon=HORIZON, 
            short_horizon=3,
            impulse_m=IMPULSE_MAGNITUDE, 
            plant_wheelbase_ratio=WHEELBASE_MISMATCH_RATIO,
            nominal_wheelbase_m=WHEELBASE, 
            lane_half_width_m=ROAD_HALF_WIDTH,
            finish_tolerance_m=0.2, 
            max_steps=MAX_STEPS),
        "scoring": "Cost sums the original full-step stage costs. RMS uses all sampled lateral offsets, "
                   "including the initial, shifted and final states. Cost and tracking means use only "
                   "the starts completed by all four controllers in each scenario.",
        "recovery": "Time from the shifted sample to the first of three consecutive states within 0.10 m. "
                    "The mean uses recovered drives among paired successes. Counts are reported separately.",
        "timing": "Serial wall-clock perf_counter_ns around each controller.action call, including failures "
                  "and per-action warm-start updates. Model loading, episode reset, plant stepping, metrics "
                  "and file writes are excluded. Mean action time pools all attempted decisions.",
        # "thread_environment": {key: os.getenv(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "scenarios": summarize(csv_rows, CONTROLLERS.keys()),
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
