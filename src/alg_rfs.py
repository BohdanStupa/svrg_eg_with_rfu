"""
alg_rfs.py
----------
Algorithm 1: AlgRFS – Random Feasibility Steps (Nedic 2025, arxiv:2509.12613).

Given a point v_hat, takes N random feasibility steps to move toward the
constraint set S = {y: g_i(y)≤0} \\times {z: g_i(z)≤0}.

Each step:
  1. Sample a random constraint index ω ∈ {0, ..., 2M-1}.
  2. If the constraint is violated (g_ω(v) > 0), apply a Polyak sub-gradient step:
       v ← Π_Y[ v - β · g_ω(v) / ||∇g_ω(v)||² · ∇g_ω(v) ]

Requirement: 0 < β < 2.
"""

import numpy as np


def alg_rfs(v_hat: np.ndarray, N: int, beta: float, problem) -> np.ndarray:
    d = problem.d
    M = problem.M
    v = np.copy(v_hat)

    for _ in range(N):
        omega = np.random.randint(0, 2 * M)

        if omega < M:                           # ── y-constraint ─────────────
            idx = omega
            y   = v[:d]
            g   = (y @ problem.By[idx] @ y
                   + problem.cy[idx] @ y
                   - problem.dy[idx])

            if g > 0:
                grad    = 2.0 * problem.By[idx] @ y + problem.cy[idx]
                d_full  = np.concatenate([grad, np.zeros(d)])
                norm_sq = np.dot(d_full, d_full)
                if norm_sq > 1e-12:
                    v = problem.project_Y(v - beta * (g / norm_sq) * d_full)

        else:                                   # ── z-constraint ─────────────
            idx = omega - M
            z   = v[d:]
            g   = (z @ problem.Bz[idx] @ z
                   + problem.cz[idx] @ z
                   - problem.dz[idx])

            if g > 0:
                grad    = 2.0 * problem.Bz[idx] @ z + problem.cz[idx]
                d_full  = np.concatenate([np.zeros(d), grad])
                norm_sq = np.dot(d_full, d_full)
                if norm_sq > 1e-12:
                    v = problem.project_Y(v - beta * (g / norm_sq) * d_full)

    return v
