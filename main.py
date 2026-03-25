import datetime
import time
import sys
import os

from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, os.path.dirname(__file__))

from src.problem import ProblemPaper as _ProblemClass
# from src.problem import ProblemOriginal as _ProblemClass
# from src.problem import ProblemHighDim as _ProblemClass

problem = _ProblemClass()

# ─── Algorithm and plotting imports ──────────────────────────────────────────
from src.algorithms import run_svrg_rfu, run_modified_korpelevich, run_modified_popov
from src.plotting   import (
    plot_feasible_set,
    plot_dual_gap,
    plot_infeasibility_y,
    plot_infeasibility_z,
    plot_wall_clock, plot_step_sizes, plot_Nks,
    plot_trajectories
)
from src.alg_settings import AlgSettings, SVRG_VARIANTS, VARIANTS_KORPELEVICH, VARIANTS_POPOV

# ─── Output directory ─────────────────────────────────────────────────────────
OUT = f'./outputs/{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
os.makedirs(OUT, exist_ok=True)

# ─── Experiment configuration ─────────────────────────────────────────────────
N_SEEDS     = 5
SEEDS       = list(range(N_SEEDS))
TRAJ_RECORD = 2
EPSILON   = None
K_COMPARE = 12_000
initial_point = np.full(2 * problem.d, -2.0)

# ─── Problem summary ──────────────────────────────────────────────────────────
print("=" * 62)
print("  Zero-Sum Matrix Game Simulation")
print("=" * 62)
print(f"  Problem : {type(problem).__name__}")
print(f"  d={problem.d}, M={problem.M} constraints per player")
print(f"  ||A||_Frob = {problem.A_frob:.4f}  (L for Oracle 1)")
print(f"  ||A||_spec = {problem.L_F:.4f}   (L_F for Nedic step-size bound)")
print(f"  Nedic step upper bound = {3/(2*np.sqrt(5)*problem.L_F):.4f}")
_sv0 = SVRG_VARIANTS[0]
_gamma, _alpha = _sv0.gamma, _sv0.alpha
_bar_tau = np.sqrt(_gamma * (1 - _alpha)) / problem.A_frob
print(f"  SVRG τ̄ = √(γ(1-α))/L = √({_gamma}·{1-_alpha:.2f})/{problem.A_frob:.4f} = {_bar_tau:.4f}")
print(f"  SVRG variants : {len(SVRG_VARIANTS)}")
print(f"  Nedic variants: {len(VARIANTS_KORPELEVICH) + len(VARIANTS_POPOV)}")
print("=" * 62)

print(f"  Running each algorithm for K = {K_COMPARE:,} iterations.\n")


# ─── Run helper ───────────────────────────────────────────────────────────────

def run_method(alg_fn, alg_setting: AlgSettings, run_params: dict, label: str) -> tuple:
    """Run one algorithm and return (result_dict, wall_clock_seconds).

    Parameters
    ----------
    alg_fn      : one of run_svrg_rfu / run_modified_korpelevich / run_modified_popov
    alg_setting : AlgSettings or SrvgEgRfuSettings instance
    run_params  : dict with keys K, seed, record_every, initial_point
    label       : display label for logging
    """
    print(f"Start [{label}] ({alg_fn.__name__}): \n")
    print(f"    {alg_setting}")
    print(f"    K={run_params.get('K')}, seed={run_params.get('seed')} \n")

    t0  = time.perf_counter()
    res = alg_fn(problem, alg_setting, **run_params)
    dt  = time.perf_counter() - t0

    print(f"Done  [{label}]  {dt:.2f}s  "
          f"gap={res['dual_gap'][-1]:.3e}  "
          f"inf_y={res['inf_y'][-1]:.3e}  "
          f"inf_z={res['inf_z'][-1]:.3e}")
    print("="*86, "\n")
    return res, dt


# ─── Run all algorithms ───────────────────────────────────────────────────────
all_results = defaultdict(list)
all_times   = defaultdict(list)
n_algs      = len(SVRG_VARIANTS) + len(VARIANTS_KORPELEVICH) + len(VARIANTS_POPOV)
alg_count   = 0

for seed in SEEDS:
    print(f"SEED #{seed}\n")

    # ── SVRG-RFU variants ─────────────────────────────────────────────────────
    for variant in SVRG_VARIANTS:
        v_label = variant.label
        alg_count += 1
        res, dt = run_method(
            run_svrg_rfu,
            variant,
            dict(K=K_COMPARE, seed=seed, record_every=TRAJ_RECORD,
                 initial_point=initial_point),
            label=f"{v_label} [{alg_count}/{n_algs}]",
        )
        all_results[v_label].append(res)
        all_times[v_label].append(dt)

    # ── Modified Korpelevich variants ─────────────────────────────────────────
    for variant in VARIANTS_KORPELEVICH:
        v_label = variant.label
        alg_count += 1
        res, dt = run_method(
            run_modified_korpelevich,
            variant,
            dict(K=K_COMPARE, seed=seed, record_every=TRAJ_RECORD,
                 initial_point=initial_point),
            label=f"{v_label} [{alg_count}/{n_algs}]",
        )
        all_results[v_label].append(res)
        all_times[v_label].append(dt)

    # ── Modified Popov variants ───────────────────────────────────────────────
    for variant in VARIANTS_POPOV:
        v_label = variant.label
        alg_count += 1
        res, dt = run_method(
            run_modified_popov,
            variant,
            dict(K=K_COMPARE, seed=seed, record_every=TRAJ_RECORD,
                 initial_point=initial_point),
            label=f"{v_label} [{alg_count}/{n_algs}]",
        )
        all_results[v_label].append(res)
        all_times[v_label].append(dt)

# ─── Generate figures ─────────────────────────────────────────────────────────
print("\nGenerating figures ...")

# When >2 algorithms, legends are saved to a shared separate PNG (not on plot).
LEGEND_PATH = f'{OUT}/fig_legend.png'

if problem.d == 2:
    plot_feasible_set(problem, save_path=f'{OUT}/fig_a_feasible_set.png')
else:
    print(f"  Skipping feasible-set plot (d={problem.d} > 2, cannot visualise).")

plot_dual_gap(
    all_results,
    K=K_COMPARE,
    save_path=f'{OUT}/fig_b_dual_gap.png',
    target_epsilon=EPSILON,
    legend_save_path=LEGEND_PATH,
)

plot_step_sizes(
    all_results,
    K=K_COMPARE,
    save_path=f'{OUT}/fig_f_step_sizes.png',
    legend_save_path=LEGEND_PATH,
)

plot_Nks(
    all_results,
    K=K_COMPARE,
    save_path=f'{OUT}/fig_g_Nks.png',
    legend_save_path=LEGEND_PATH,
)

plot_infeasibility_y(
    all_results,
    K=K_COMPARE,
    save_path=f'{OUT}/fig_c_infeasibility_y.png',
    target_epsilon=EPSILON,
    legend_save_path=LEGEND_PATH,
)
plot_infeasibility_z(
    all_results,
    K=K_COMPARE,
    save_path=f'{OUT}/fig_d_infeasibility_z.png',
    target_epsilon=EPSILON,
    legend_save_path=LEGEND_PATH,
)

plot_wall_clock(
    all_times, 
    n_seeds=N_SEEDS,
    save_path=f'{OUT}/fig_e_wall_clock.png'
)

if problem.d == 2:
    # One trajectory per algorithm (first seed only — no per-seed duplication)
    traj_results = {}
    for alg_label, runs in all_results.items():
        traj_results[alg_label] = {'avg_iterates': runs[0]['avg_iterates']}

    TRAJECTORIES_DIR = f"{OUT}/trajectory_by_alg_variant"
    os.makedirs(TRAJECTORIES_DIR, exist_ok=True) # Used then in plot_trajectories
    plot_trajectories(
        traj_results, 
        problem, 
        directory_path=OUT, 
        trajectory_by_alg_variant_path=TRAJECTORIES_DIR, 
        main_label='fig_g_trajectories',
        ext=".png"
    )
else:
    print(f"  Skipping trajectory plots (d={problem.d} > 2, cannot visualise).")

print("\nAll done.")
