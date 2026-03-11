import datetime
import time
import json
import sys
import os

from collections import defaultdict
from copy import deepcopy

import numpy as np
import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, os.path.dirname(__file__))

from src.problem import ProblemPaper as _ProblemClass     
# from src.problem import ProblemOriginal as _ProblemClass 

problem = _ProblemClass()

# ─── Algorithm and plotting imports ──────────────────────────────────────────
from src.algorithms import run_svrg_rfu,  run_mdified_korpelevich, run_modified_popov
from src.plotting   import (plot_feasible_set,
                             plot_dual_gap,
                             plot_infeasibility_y,
                             plot_infeasibility_z,
                             plot_wall_clock,
                             plot_trajectories)
from src.algorithms_settings import (SVRG_VARIANTS,
                                     VARIANTS_KORPELEVICH,
                                     VARIANTS_POPOV)

# ─── Output directory ─────────────────────────────────────────────────────────
OUT = f'./outputs/{datetime.datetime.now()}'
os.makedirs(OUT, exist_ok=True)

# ─── Experiment configuration ─────────────────────────────────────────────────
N_SEEDS     = 10
SEEDS       = list(range(N_SEEDS))
TRAJ_RECORD = 2

initial_point = np.array([-2., -2., -2., -2.])


p = 0.09
SVRG_BASE_PARAMS = dict(
    p=p, alpha=(1 - p), gamma=0.8,  beta=1.0, initial_point=initial_point,
)

# ─── Accuracy target → iteration count ───────────────────────────────────────
# Set EPSILON to the desired solution accuracy.
# The code uses Corollary 1 (SVRG-RFU) and Theorems 5/8 (Nedic) to compute
# the theoretical K for each algorithm and prints a comparison table.
#
EPSILON   = 1e-2   
K_COMPARE = None   
EPSILON = None

# ─── Problem summary ──────────────────────────────────────────────────────────
print("=" * 62)
print("  Zero-Sum Matrix Game Simulation")
print("=" * 62)
print(f"  Problem : {type(problem).__name__}")
print(f"  d={problem.d}, M={problem.M} constraints per player")
print(f"  ||A||_Frob = {problem.A_frob:.4f}  (L for Oracle 1)")
print(f"  ||A||_spec = {problem.L_F:.4f}   (L_F for Nedic step-size bound)")
print(f"  Nedic step upper bound = {3/(2*np.sqrt(5)*problem.L_F):.4f}")
_gamma, _alpha = 0.99, 1 - p
_bar_tau = np.sqrt(_gamma * (1 - _alpha)) / problem.A_frob
print(f"  SVRG τ̄ = √(γ(1-α))/L = √({_gamma}·{1-_alpha:.2f})/{problem.A_frob:.4f} = {_bar_tau:.4f}")
print(f"  SVRG variants : {len(SVRG_VARIANTS)}")
print(f"  Nedic variants: {len(VARIANTS_KORPELEVICH) + len(VARIANTS_POPOV)}")
print("=" * 62)


_first_sv = SVRG_VARIANTS[0]
_first_params = dict(**SVRG_BASE_PARAMS, tau_type=_first_sv[4], s=_first_sv[5])

# if EPSILON is not None:
#     theory_K = complexity_summary(
#         epsilon       = EPSILON,
#         problem       = problem,
#         svrg_params   = _first_params,
#         nedic_configs = VARIANTS_KORPELEVICH + VARIANTS_POPOV,
#         initial_point = initial_point,
#     )

#     # print("Theory K", theory_K)
#     if K_COMPARE is None:
#         K_COMPARE = theory_K['SVRG-RFU (ours)']
#         print(f"  K_COMPARE set from theory: {K_COMPARE:,}  (EPSILON={EPSILON:.2e})")

if K_COMPARE is None:
    K_COMPARE = 8000          

print(f"  Running each algorithm for K = {K_COMPARE:,} iterations.\n")


# ─── Run helper ───────────────────────────────────────────────────────────────

def run_method(alg_fn, alg_params: dict, label: str) -> tuple:
    """Run one algorithm and return (result_dict, wall_clock_seconds)."""
    params_log = deepcopy(alg_params)
    if 'initial_point' in params_log:
        params_log['initial_point'] = params_log['initial_point'].tolist()

    print(f"Start [{label}] ({alg_fn.__name__}):")
    print(json.dumps(params_log, indent=4, sort_keys=True))

    t0  = time.perf_counter()
    res = alg_fn(problem, **alg_params)
    dt  = time.perf_counter() - t0

    print(f"Done  [{label}]  {dt:.2f}s  "
          f"gap={res['dual_gap'][-1]:.3e}  "
          f"inf_y={res['inf_y'][-1]:.3e}  "
          f"inf_z={res['inf_z'][-1]:.3e}\n")
    return res, dt


# ─── Run all algorithms ───────────────────────────────────────────────────────
all_results = defaultdict(list)
all_times   = defaultdict(list)          # wall-clock seconds per (algorithm, seed)
n_algs      = (len(SVRG_VARIANTS)
               + len(VARIANTS_KORPELEVICH)
               + len(VARIANTS_POPOV))
alg_count   = 0

for seed in SEEDS:
    print(f"SEED #{seed}\n")

    # ── SVRG-RFU variants ─────────────────────────────────────────────────────
    for v_label, _, _, _, _, tau_type, s, N_schedule  in SVRG_VARIANTS:

        print("=======", v_label, N_schedule)
        alg_count += 1
        res, dt = run_method(
            run_svrg_rfu,
            dict(K=K_COMPARE, seed=seed, record_every=TRAJ_RECORD,N_schedule=N_schedule, **SVRG_BASE_PARAMS), 
            label=f"{v_label} [{alg_count}/{n_algs}]",
        )
        all_results[v_label].append(res)
        all_times[v_label].append(dt)

    # ── Modified Korpelevich variants ─────────────────────────────────────────────
    for v_label, _, _, _, _, alpha_type, avg_type, N_sched in VARIANTS_KORPELEVICH:
        alg_count += 1
        res, dt = run_method(
            run_mdified_korpelevich,
            dict(K=K_COMPARE, alpha_type=alpha_type, avg_type=avg_type,
                 N_schedule=N_sched, record_every=TRAJ_RECORD,
                 beta=1.0, seed=seed, initial_point=initial_point),
            label=f"{v_label} [{alg_count}/{n_algs}]",
        )
        all_results[v_label].append(res)
        all_times[v_label].append(dt)

    # ── Modified Popov variants ───────────────────────────────────────────────────
    for v_label, _, _, _, _, alpha_type, avg_type, N_sched in VARIANTS_POPOV:
        alg_count += 1
        res, dt = run_method(
            run_modified_popov,
            dict(K=K_COMPARE, alpha_type=alpha_type, avg_type=avg_type,
                 N_schedule=N_sched, record_every=TRAJ_RECORD,
                 beta=1.0, seed=seed, initial_point=initial_point),
            label=f"{v_label} [{alg_count}/{n_algs}]",
        )
        all_results[v_label].append(res)
        all_times[v_label].append(dt)

# ─── Generate figures ─────────────────────────────────────────────────────────
print("\nGenerating figures ...")

plot_feasible_set(problem, save_path=f'{OUT}/fig_a_feasible_set.png')
plot_dual_gap(all_results, K=K_COMPARE,
              save_path=f'{OUT}/fig_b_dual_gap.png',
              target_epsilon=EPSILON)

plot_infeasibility_y(all_results, K=K_COMPARE,
                     save_path=f'{OUT}/fig_c_infeasibility_y.png',
                     target_epsilon=EPSILON)
plot_infeasibility_z(all_results, K=K_COMPARE,
                     save_path=f'{OUT}/fig_d_infeasibility_z.png',
                     target_epsilon=EPSILON)

plot_wall_clock(all_times, n_seeds=N_SEEDS,
                save_path=f'{OUT}/fig_e_wall_clock.png')

# One trajectory per algorithm (first seed only — no per-seed duplication)
traj_results = {}
for alg_label, runs in all_results.items():
    if runs and 'avg_iterates' in runs[0]:
        traj_results[alg_label] = {'avg_iterates': runs[0]['avg_iterates']}

plot_trajectories(traj_results, problem, save_path=f'{OUT}/fig_g_trajectories.png')
print("\nAll done.")
