"""
algorithms.py
-------------
Run functions for all algorithms.  Every function takes a GameProblem instance
as its first argument — switching problems requires no other code change.

Each run_* function returns a dict:
  {
    'dual_gap'     : list[float]  length K
    'inf_y'        : list[float]  length K
    'inf_z'        : list[float]  length K
    'avg_iterates' : np.ndarray   shape (n_recorded, 2*d)  (if record_every > 0)
  }
"""

from functools import cache

import numpy as np
from src.alg_rfs import alg_rfs
from src.problem import Problem
from src.alg_settings import AlgSettings, SrvgEgRfuSettings
from src.alg_utils import *


# ─── Algorithm 2: SVRG-RFU ────────────────────────────────────────────────────
def run_svrg_rfu(
    problem: Problem,
    alg_setting: SrvgEgRfuSettings,
    K: int,
    seed: int,
    record_every: int,
    initial_point: np.ndarray | None = None, 
) -> dict:
    if initial_point is None:
        initial_point = np.random.randn(2 * problem.d)

    np.random.seed(seed)
    z   = problem.project_Y(initial_point)
    w   = np.copy(z)
    F_w = problem.F_full(w)

    L       = problem.A_frob
    bar_tau = np.sqrt(alg_setting.gamma * (1.0 - alg_setting.alpha)) / L  
    if isinstance(alg_setting.step_size_seq, PolynomialStepSizeSeq):
        alg_setting.step_size_seq.set_shift(bar_tau)
    if isinstance(alg_setting.step_size_seq, LogDecayStepSizeSeq):
        alg_setting.step_size_seq.set_upper(bar_tau)
    if isinstance(alg_setting.step_size_seq, ConstantStepSizeSeq):
        alg_setting.step_size_seq.set_step_size(bar_tau)

    gaps, inf_ys, inf_zs = [], [], []
    z_avg    = np.copy(z)
    avg_cnt  = 0
    tau_sum = 0
    recorded = [z.copy()]

    _Nks = []
    _step_sizes = []

    for k in range(1, K + 1):    
        tau = alg_setting.step_size_seq.get_next_step_size(k)
        _step_sizes.append(tau)

        z_bar = alg_setting.alpha * z + (1 - alg_setting.alpha) * w
        z_mid = problem.project_Y(z_bar - tau * F_w)

        i, j       = problem.sample_oracle1()
        G_xi_zmid  = problem.F_xi_oracle1(z_mid, i, j)
        G_xi_w     = problem.F_xi_oracle1(w, i, j)
        z_tilde    = problem.project_Y(z_bar - tau * (F_w + G_xi_zmid - G_xi_w))
        
        _N_k_val =  alg_setting.rfu_scheduler.get_next_N_k(k)
        _Nks.append(_N_k_val)
        z_next = alg_rfs(z_tilde, _N_k_val, alg_setting.beta, problem) 

        if alg_setting.averaging == "uniform":
            avg_cnt += 1
            z_avg = z_avg + (z_next - z_avg) / avg_cnt
        elif alg_setting.averaging == "last":
            z_avg = z_next
        elif alg_setting.averaging == "weighted":
            tau_sum += tau
            z_avg = z_avg + (tau / tau_sum) * (z_mid - z_avg)
        else:
            raise ValueError(f"Unknown avg_type: {alg_setting.averaging!r}")

        g, iy, iz = problem.all_metrics(z_avg)
        gaps.append(g); inf_ys.append(iy); inf_zs.append(iz)

        if record_every > 0 and k % record_every == 0:
            recorded.append(z_avg.copy())

        z = z_next
        if np.random.rand() < alg_setting.p:
            w   = np.copy(z)
            F_w = problem.F_full(w)

    result = {
        "dual_gap": gaps,
        "inf_y": inf_ys,
        "inf_z": inf_zs,
        "Nks": _Nks,
        "step_sizes": _step_sizes,
        'avg_iterates': np.array(recorded)
    }
    return result


# ─── Algorithm 3.1: Stochastic Korpelevich + AlgRFS ────────────────────────────────
def run_modified_korpelevich(
    problem: Problem,
    alg_setting: AlgSettings,
    K: int,
    seed: int,
    record_every: int,
    initial_point: np.ndarray | None = None, 
) -> dict:
    """
    Algorithm 3.1 (2025): Stochastic Korpelevich + AlgRFS.

      u_k   = Π_Y[ x_{k-1} - alpha_{k-1} \hat{F}(x_{k-1}) ]
      v_k   = Π_Y[ x_{k-1} - v_{k-1} \hat{F}(u_k) ]
      x_k   = AlgRFS(v_k, N_k, β)
      x̂_k  = running weighted average
    """
    if initial_point is None:
        initial_point = np.random.randn(2 * problem.d)

    np.random.seed(seed)
    x             = problem.project_Y(initial_point)
    x_hat         = np.copy(x)
    alpha_acc     = 0.0
    inv_alpha_acc = 0.0

    gaps, inf_ys, inf_zs = [], [], []
    recorded = [x.copy()]
    
    _step_sizes = []
    _Nks = []

    if isinstance(alg_setting.step_size_seq, ChakarbotyNedicStepSizeSeq):
        alg_setting.step_size_seq.set_upper(problem.L_F)

    for k in range(1, K + 1):
        alpha_k = alg_setting.step_size_seq.get_next_step_size(k)
        _step_sizes.append(alpha_k)

        u_k     = problem.project_Y(x - alpha_k * problem.F_noisy(x))
        v_k     = problem.project_Y(x - alpha_k * problem.F_noisy(u_k))

        _N_k_val =  alg_setting.rfu_scheduler.get_next_N_k(k)
        _Nks.append(_N_k_val)
        x_next  = alg_rfs(v_k, _N_k_val, alg_setting.beta, problem) 

        if alg_setting.averaging == 'uniform':
            x_hat = x_hat + (x_next - x_hat) / float(k)
        elif alg_setting.averaging == 'alpha':
            alpha_acc += alpha_k
            x_hat = x_hat + alpha_k * (x_next - x_hat) / alpha_acc
        elif alg_setting.averaging == "inv_alpha": 
            w_t            = 1.0 / alpha_k
            inv_alpha_acc += w_t
            x_hat = x_hat + w_t * (x_next - x_hat) / inv_alpha_acc
        else:
            raise ValueError(f"Got unexpected avg_type {alg_setting.averaging}")

        x = x_next
        g, iy, iz = problem.all_metrics(x_hat)
        gaps.append(g); inf_ys.append(iy); inf_zs.append(iz)

        if record_every > 0 and k % record_every == 0:
            recorded.append(x_hat.copy())

    result = {
        "dual_gap": gaps,
        "inf_y": inf_ys,
        "inf_z": inf_zs,
        "step_sizes": _step_sizes,
        "Nks": _Nks,
        "avg_iterates": np.array(recorded)
    }
    return result


# ─── Algorithm 6.1: Stochastic Popov + AlgRFS ────────────────────────────────
def run_modified_popov(    
    problem: Problem,
    alg_setting: AlgSettings,
    K: int,
    seed: int,
    record_every: int,
    initial_point: np.ndarray | None = None
) -> dict:
    """
    Algorithm 6.1 (2025): Stochastic Popov + AlgRFS.

      u_k   = Π_Y[ x_{k-1} - alpha_{k-1} \hat{F}(u_{k-1}) ]
      v_k   = Π_Y[ x_{k-1} - alpha_{k-1} \hat{F}(u_k) ]
      x_k   = AlgRFS(v_k, N_k, β)
      x̂_k  = running weighted average
    """
    if initial_point is None:
        initial_point = np.random.randn(2 * problem.d)

    np.random.seed(seed)
    x             = problem.project_Y(initial_point)
    x_hat         = np.copy(x)
    alpha_acc     = 0.0
    inv_alpha_acc = 0.0

    gaps, inf_ys, inf_zs = [], [], []
    recorded    = [x.copy()]
    F_of_u_k    = problem.F_noisy(x)

    _step_sizes = []
    _Nks = []

    if isinstance(alg_setting.step_size_seq, ChakarbotyNedicStepSizeSeq):
        alg_setting.step_size_seq.set_upper(problem.L_F)

    for k in range(1, K + 1):
        alpha_k = alg_setting.step_size_seq.get_next_step_size(k)
        _step_sizes.append(alpha_k)

        u_k      = problem.project_Y(x - alpha_k * F_of_u_k)
        F_of_u_k = problem.F_noisy(u_k)
        v_k      = problem.project_Y(x - alpha_k * F_of_u_k)

        _N_k_val =  alg_setting.rfu_scheduler.get_next_N_k(k)
        _Nks.append(_N_k_val)
        x_next  = alg_rfs(v_k, _N_k_val, alg_setting.beta, problem) 

        if alg_setting.averaging == 'uniform':
            x_hat = x_hat + (x_next - x_hat) / float(k)
        elif alg_setting.averaging == 'alpha':
            alpha_acc += alpha_k
            x_hat = x_hat + alpha_k * (x_next - x_hat) / alpha_acc
        elif alg_setting.averaging == "inv_alpha": 
            w_t            = 1.0 / alpha_k
            inv_alpha_acc += w_t
            x_hat = x_hat + w_t * (x_next - x_hat) / inv_alpha_acc
        else:
            raise ValueError(f"Got unexpected avg_type {alg_setting.averaging}")

        x = x_next
        g, iy, iz = problem.all_metrics(x_hat)
        gaps.append(g); inf_ys.append(iy); inf_zs.append(iz)

        if record_every > 0 and k % record_every == 0:
            recorded.append(x_hat.copy())

    result = {
        "dual_gap": gaps,
        "inf_y": inf_ys,
        "inf_z": inf_zs,
        "step_sizes": _step_sizes,
        "Nks": _Nks,
        "avg_iterates": np.array(recorded)
    }
    return result
