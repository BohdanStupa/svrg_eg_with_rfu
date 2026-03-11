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

import numpy as np
from src.alg_rfs import alg_rfs


# ─── Step-size helpers ────────────────────────────────────────────────────────

_NEDIC_C = 0.3


def _N_k(k: int, schedule: str) -> int:
    """Number of AlgRFS steps at outer iteration k (1-indexed)."""
    if schedule == 'sqrt':
        return max(1, int(np.ceil(np.sqrt(k))))
    elif schedule == 'cbrt':
        return max(1, int(np.ceil(k ** (1.0 / 3.0))))
    elif schedule == 'constant':
        return 5
    else:
        raise ValueError(f"Unknown N_k schedule: {schedule!r}")
    

def _step_size(k: int, T: int, alpha_type: str, L_F: float) -> float:
    upper = 3.0 / (2.0 * np.sqrt(5.0) * L_F)
    if alpha_type == 'constant':
        c_val = _NEDIC_C / np.sqrt(float(T))
    elif alpha_type == 'decaying':
        c_val = _NEDIC_C / np.sqrt(float(k))
    else:
        raise ValueError(f"Unknown alpha_type: {alpha_type!r}")
    return min(c_val, upper)


# ─── Algorithm 2: SVRG-RFU ────────────────────────────────────────────────────
def run_svrg_rfu(
    problem,
    K: int            = 2000,
    p: float          = 0.05,
    alpha: float      = 0.95,
    gamma: float      = 0.99,
    beta: float       = 1.0,
    tau: float = 0.0001,
    seed: int         = 0,
    record_every: int = 0,
    initial_point: np.ndarray = None,
    N_schedule: str   = 'sqrt',
) -> dict:

    if initial_point is None:
        initial_point = np.random.randn(2 * problem.d)

    np.random.seed(seed)
    z   = problem.project_Y(initial_point)
    w   = np.copy(z)
    F_w = problem.F_full(w)

    # L from Assumption 4: stochastic oracle Lipschitz constant = ||A||_F
    L       = problem.A_frob
    bar_tau = np.sqrt(gamma * (1.0 - alpha)) / L  
    tau = bar_tau

    gaps, inf_ys, inf_zs = [], [], []
    z_avg    = np.copy(z)
    avg_cnt  = 0
    recorded = [z.copy()]

    for k in range(1, K + 1):        
        z_bar = alpha * z + (1 - alpha) * w
        z_mid = problem.project_Y(z_bar - tau * F_w)

        i, j       = problem.sample_oracle1()
        G_xi_zmid  = problem.F_xi_oracle1(z_mid, i, j)
        G_xi_w     = problem.F_xi_oracle1(w, i, j)
        z_tilde    = problem.project_Y(z_bar - tau * (F_w + G_xi_zmid - G_xi_w))

        _N_k_val =  _N_k(k, N_schedule)
        z_next = alg_rfs(z_tilde, _N_k_val, beta, problem)

        # Running average (by our Algorithm, Theorem)
        avg_cnt += 1
        z_avg = z_avg + (z_next - z_avg) / avg_cnt  

        g, iy, iz = problem.all_metrics(z_avg)
        gaps.append(g); inf_ys.append(iy); inf_zs.append(iz)

        if record_every > 0 and k % record_every == 0:
            recorded.append(z_avg.copy())

        z = z_next
        if np.random.rand() < p:
            w   = np.copy(z)
            F_w = problem.F_full(w)

    print("RESULT SVRG+RFU", z, np.linalg.norm(z - np.concatenate((problem.y_star, problem.z_star))))
    result = {'dual_gap': gaps, 'inf_y': inf_ys, 'inf_z': inf_zs}
    if record_every > 0:
        result['avg_iterates'] = np.array(recorded)
    return result


# ─── Algorithm 3.1: Stochastic Korpelevich + AlgRFS ────────────────────────────────
def run_mdified_korpelevich(
    problem,
    K: int            = 2000,
    alpha_type: str   = 'constant',
    avg_type: str     = 'uniform',
    N_schedule: str   = 'sqrt',
    beta: float       = 1.0,
    seed: int         = 0,
    record_every: int = 0,
    initial_point: np.ndarray = None,
) -> dict:
    """
    Algorithm 3.1 (2025): Stochastic Korpelevich + AlgRFS.

      u_k   = Π_Y[ x_{k-1} - alpha_{k-1} F̂(x_{k-1}) ]
      v_k   = Π_Y[ x_{k-1} - v_{k-1} F̂(u_k) ]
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

    for k in range(1, K + 1):
        alpha_k = _step_size(k, K, alpha_type, problem.L_F)
        u_k     = problem.project_Y(x - alpha_k * problem.F_noisy(x))
        v_k     = problem.project_Y(x - alpha_k * problem.F_noisy(u_k))

        _N_k_val =  _N_k(k, N_schedule)
        x_next  = alg_rfs(v_k, _N_k_val, beta, problem)

        if avg_type == 'uniform':
            x_hat = x_hat + (x_next - x_hat) / float(k)
        elif avg_type == 'alpha':
            alpha_acc += alpha_k
            x_hat = x_hat + alpha_k * (x_next - x_hat) / alpha_acc
        elif avg_type == "inv_alpha": 
            w_t            = 1.0 / alpha_k
            inv_alpha_acc += w_t
            x_hat = x_hat + w_t * (x_next - x_hat) / inv_alpha_acc
        else:
            raise ValueError(f"Got unexpected avg_type {avg_type}")

        x = x_next
        g, iy, iz = problem.all_metrics(x_hat)
        gaps.append(g); inf_ys.append(iy); inf_zs.append(iz)

        if record_every > 0 and (k - 1) % record_every == 0:
            recorded.append(x_hat.copy())

    print("RESULT KORPELEVICH", x, np.linalg.norm(x - np.concatenate((problem.y_star, problem.z_star))))

    result = {'dual_gap': gaps, 'inf_y': inf_ys, 'inf_z': inf_zs}
    if record_every > 0:
        result['avg_iterates'] = np.array(recorded)
    return result


# ─── Algorithm 6.1: Stochastic Popov + AlgRFS ────────────────────────────────
def run_modified_popov(
    problem,
    K: int            = 2000,
    alpha_type: str   = 'constant',
    avg_type: str     = 'uniform',
    N_schedule: str   = 'sqrt',
    beta: float       = 1.0,
    seed: int         = 0,
    record_every: int = 0,
    initial_point: np.ndarray = None,
) -> dict:
    """
    Algorithm 6.1 (2025): Stochastic Popov + AlgRFS.

      u_k   = Π_Y[ x_{k-1} - alpha_{k-1} F̂(u_{k-1}) ]
      v_k   = Π_Y[ x_{k-1} - alpha_{k-1} F̂(u_k) ]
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

    for k in range(1, K + 1):
        alpha_k  = _step_size(k, K, alpha_type, problem.L_F)
        u_k      = problem.project_Y(x - alpha_k * F_of_u_k)
        F_of_u_k = problem.F_noisy(u_k)
        v_k      = problem.project_Y(x - alpha_k * F_of_u_k)
        x_next   = alg_rfs(v_k, _N_k(k, N_schedule), beta, problem)

        if avg_type == 'uniform':
            x_hat = x_hat + (x_next - x_hat) / float(k)
        elif avg_type == 'alpha':
            alpha_acc += alpha_k
            x_hat = x_hat + alpha_k * (x_next - x_hat) / alpha_acc
        elif avg_type == "inv_alpha": 
            w_t            = 1.0 / alpha_k
            inv_alpha_acc += w_t
            x_hat = x_hat + w_t * (x_next - x_hat) / inv_alpha_acc
        else:
            raise ValueError(f"Got unexpected avg_type {avg_type}")

        x = x_next
        g, iy, iz = problem.all_metrics(x_hat)
        gaps.append(g); inf_ys.append(iy); inf_zs.append(iz)

        if record_every > 0 and (k - 1) % record_every == 0:
            recorded.append(x_hat.copy())

    print("RESULT POPOV", x, np.linalg.norm(x - np.concatenate((problem.y_star, problem.z_star))))
    result = {'dual_gap': gaps, 'inf_y': inf_ys, 'inf_z': inf_zs}
    if record_every > 0:
        result['avg_iterates'] = np.array(recorded)
    return result
