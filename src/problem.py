"""
problem.py
----------
Defines the GameProblem interface and two concrete problem instances for
the zero-sum matrix game simulation (arxiv:2509.12613).

USAGE — switching problems requires changing exactly ONE line:

    from src.problem import ProblemPaper          # paper setup (p.24), d=2
    from src.problem import ProblemOriginal        # original shifted setup, d=2
    from src.problem import ProblemHighDim         # configurable d (default 10)

    problem = ProblemPaper()              # ← only this line changes
    problem = ProblemHighDim(d=10)        # higher-dimensional variant
    # Pass `problem` to every algorithm and plotting function.
    # NOTE: trajectory and feasible-set plots require d=2.

Interface
---------
Every algorithm and plotting function receives a GameProblem instance and
calls its methods. No file needs to import problem data directly.

    problem.project_Y(u)              – box projection onto [-1,1]^{2d}
    problem.F_full(u)                 – full deterministic operator
    problem.sample_oracle1()          – draw (i,j) for Oracle 1
    problem.F_xi_oracle1(u, i, j)    – stochastic matrix-part oracle
    problem.F_noisy(u)                – additive-noise oracle (Nedic)
    problem.constraint_values_y(y)       – g_i(y) values, shape (M,)
    problem.constraint_values_z(z)       – g_i(z) values, shape (M,)
    problem.constraint_subgrad_y(y, idx) – (g_value, full_2d_subgradient) for y-constraint
    problem.constraint_subgrad_z(z, idx) – (g_value, full_2d_subgradient) for z-constraint
    problem.dual_gap(u)               – stationarity residual metric
    problem.infeasibility_y(u)        – Σ max(0, g_i(y))
    problem.infeasibility_z(u)        – Σ max(0, g_i(z))
    problem.all_metrics(u)            – (dual_gap, inf_y, inf_z)

    problem.d, problem.M              – dimensions
    problem.A, problem.A_frob         – game matrix and its Frobenius norm
    problem.L_F, problem.L_ORACLE1    – Lipschitz constants
    problem.y_star, problem.z_star    – saddle-point components
    problem.By, problem.cy, problem.dy – y-constraint data
    problem.Bz, problem.cz, problem.dz – z-constraint data
"""

import numpy as np


class Problem:
    ...



# ─────────────────────────────────────────────────────────────────────────────
# Base class — interface + shared method implementations
# ─────────────────────────────────────────────────────────────────────────────

class GameProblem(Problem):
    """
    Interface for a zero-sum matrix game on the box [-1,1]^{2d} with per-player quadratic constraints.

    Problem:
        min_y max_z  y^T A z  +  (bias terms)
        s.t.  y ∈ [-1,1]^d,   g_i^y(y) = y^T By[i] y + cy[i]^T y - dy[i] ≤ 0
              z ∈ [-1,1]^d,   g_i^z(z) = z^T Bz[i] z + cz[i]^T z - dz[i] ≤ 0

    Operator:
        F(u) = [Az + b_y ; -A^T y + b_z]
        with  b_y = -A z★,  b_z = A^T y★  ⟹  F(u★) = 0.

    Subclasses must set the data attributes listed below in their own
    ``__init__``, call ``super().__init__()``, and then call ``self._finalize()``.
    """

    def __init__(self) -> None:
        # ── Problem dimensions ─────────────────────────────────────────────
        self.d: int = 0                          # per-player variable dimension
        self.M: int = 0                          # number of constraints per player
        self.SIGMA_NOISE: float = 0.0            # noise std for additive oracle

        # ── Game matrix ────────────────────────────────────────────────────
        self.A: np.ndarray = np.empty((0, 0))    # (d, d) game matrix

        # ── Saddle-point components ────────────────────────────────────────
        self.y_star: np.ndarray = np.empty(0)    # (d,) optimal y
        self.z_star: np.ndarray = np.empty(0)    # (d,) optimal z

        # ── Constraint data (y-player) ─────────────────────────────────────
        self.By: np.ndarray = np.empty((0, 0, 0))  # (M, d, d) PSD matrices
        self.cy: np.ndarray = np.empty((0, 0))      # (M, d)    linear terms
        self.dy: np.ndarray = np.empty(0)            # (M,)      offsets

        # ── Constraint data (z-player) ─────────────────────────────────────
        self.Bz: np.ndarray = np.empty((0, 0, 0))  # (M, d, d) PSD matrices
        self.cz: np.ndarray = np.empty((0, 0))      # (M, d)    linear terms
        self.dz: np.ndarray = np.empty(0)            # (M,)      offsets

        # ── Derived attributes (set by _finalize) ─────────────────────────
        self.A_frob: float = 0.0                 # ||A||_F  (Frobenius norm)
        self.L_F: float = 0.0                    # ||A||_2  (spectral norm)
        self.L_ORACLE1: float = 0.0              # = A_frob (Oracle-1 Lipschitz)
        self.ROW_PROBS: np.ndarray = np.empty(0) # (d,) row sampling probs
        self.COL_PROBS: np.ndarray = np.empty(0) # (d,) col sampling probs
        self.b_y: np.ndarray = np.empty(0)       # (d,) = -A z★
        self.b_z: np.ndarray = np.empty(0)       # (d,) =  A^T y★

    # ── Projection ────────────────────────────────────────────────────────────

    def project_Y(self, u: np.ndarray) -> np.ndarray:
        """Project onto the box Y = [-1, 1]^{2d}."""
        return np.clip(u, -1.0, 1.0)

    # ── Operator oracles ──────────────────────────────────────────────────────

    def F_full(self, u: np.ndarray) -> np.ndarray:
        """
        Full deterministic operator F(u) = [Az + b_y ; -A^T y + b_z].
        Satisfies F(u★) = 0 at the saddle point u★ = [y★; z★].
        """
        y, z = u[:self.d], u[self.d:]
        return np.concatenate([self.A @ z + self.b_y,
                               -self.A.T @ y + self.b_z])

    def sample_oracle1(self) -> tuple[int, int]:
        """Draw (i, j) from the fixed Oracle-1 distribution Q."""
        i = np.random.choice(self.d, p=self.ROW_PROBS)
        j = np.random.choice(self.d, p=self.COL_PROBS)
        return i, j

    def F_xi_oracle1(self, u: np.ndarray, i: int, j: int) -> np.ndarray:
        """
        Stochastic MATRIX part of Oracle 1 (no bias term).

            G_xi(u)_y[i] = A[i,:] z / r_i,   G_xi(u)_z[j] = -A[:,j] y / c_j.
            E[G_xi(u)] = [Au_z ; -A^T u_y].

        The bias b_y, b_z cancels in the SVRG variance-reduction correction:
            F(w) + G_xi(z_mid) - G_xi(w)  =  F(z_mid).
        """
        y, z = u[:self.d], u[self.d:]
        G_y = np.zeros(self.d)
        G_y[i] = (self.A[i, :] @ z) / self.ROW_PROBS[i]
        G_z = np.zeros(self.d)
        G_z[j] = -(self.A[:, j] @ y) / self.COL_PROBS[j]
        return np.concatenate([G_y, G_z])

    def F_noisy(self, u: np.ndarray) -> np.ndarray:
        """Additive-noise oracle: F(u) + ξ,  ξ ~ N(0, σ²·I_{2d})."""
        return self.F_full(u) + self.SIGMA_NOISE * np.random.randn(2 * self.d)

    # ── Constraint evaluation ─────────────────────────────────────────────────

    def constraint_values_y(self, y: np.ndarray) -> np.ndarray:
        """g_i(y) = y^T By[i] y + cy[i]^T y - dy[i],  shape (M,)."""
        return (np.einsum('i,nij,j->n', y, self.By, y)
                + self.cy @ y - self.dy)

    def constraint_values_z(self, z: np.ndarray) -> np.ndarray:
        """g_i(z) = z^T Bz[i] z + cz[i]^T z - dz[i],  shape (M,)."""
        return (np.einsum('i,nij,j->n', z, self.Bz, z)
                + self.cz @ z - self.dz)

    # ── Constraint subgradients (used by AlgRFS) ────────────────────────────

    def constraint_subgrad_y(self, y: np.ndarray, idx: int) -> tuple[float, np.ndarray]:
        """Evaluate y-constraint idx and return (g_value, full_subgradient_2d).

        g_i(y)  = y^T B_i y + c_i^T y - d_i
        ∇g_i(y) = 2 B_i y + c_i

        The full 2d-subgradient has ∇g_i in the y-block and zeros in the z-block.
        """
        g = float(y @ self.By[idx] @ y + self.cy[idx] @ y - self.dy[idx])
        grad = 2.0 * self.By[idx] @ y + self.cy[idx]
        d_full = np.concatenate([grad, np.zeros(self.d)])
        return g, d_full

    def constraint_subgrad_z(self, z: np.ndarray, idx: int) -> tuple[float, np.ndarray]:
        """Evaluate z-constraint idx and return (g_value, full_subgradient_2d).

        g_i(z)  = z^T B_i z + c_i^T z - d_i
        ∇g_i(z) = 2 B_i z + c_i

        The full 2d-subgradient has zeros in the y-block and ∇g_i in the z-block.
        """
        g = float(z @ self.Bz[idx] @ z + self.cz[idx] @ z - self.dz[idx])
        grad = 2.0 * self.Bz[idx] @ z + self.cz[idx]
        d_full = np.concatenate([np.zeros(self.d), grad])
        return g, d_full

    # ── Metrics ───────────────────────────────────────────────────────────────

    def dual_gap(self, u: np.ndarray) -> float:
        """
        Stationarity residual: ||A(z - z★)||₁ + ||A^T(y - y★)||₁.
        Zero at u★; positive everywhere else on Y.
        """
        y, z = u[:self.d], u[self.d:]
        return float(
            np.linalg.norm(self.A @ (z - self.z_star), ord=1) +
            np.linalg.norm(self.A.T @ (y - self.y_star), ord=1)
        )

    def infeasibility_y(self, u: np.ndarray) -> float:
        """Σᵢ max(0, gᵢ(y)) — total constraint violation for y-player."""
        return float(np.sum(np.maximum(self.constraint_values_y(u[:self.d]), 0.0)))

    def infeasibility_z(self, u: np.ndarray) -> float:
        """Σᵢ max(0, gᵢ(z)) — total constraint violation for z-player."""
        return float(np.sum(np.maximum(self.constraint_values_z(u[self.d:]), 0.0)))

    def all_metrics(self, u: np.ndarray) -> tuple[float, float, float]:
        """Return (dual_gap, infeasibility_y, infeasibility_z)."""
        return self.dual_gap(u), self.infeasibility_y(u), self.infeasibility_z(u)

    # ── Shared initialisation helper ──────────────────────────────────────────

    def _finalize(self) -> None:
        """
        Compute derived constants from (A, y_star, z_star) and validate u★.
        Must be called at the end of __init__ in every subclass.
        """
        A_sq           = np.linalg.norm(self.A, 'fro') ** 2
        self.A_frob    = float(np.sqrt(A_sq))
        self.L_F       = float(np.linalg.norm(self.A, ord=2))
        self.L_ORACLE1 = self.A_frob
        self.ROW_PROBS = np.linalg.norm(self.A, axis=1) ** 2 / A_sq
        self.COL_PROBS = np.linalg.norm(self.A, axis=0) ** 2 / A_sq
        self.b_y       = -self.A @ self.z_star
        self.b_z       =  self.A.T @ self.y_star

        # Validate strict feasibility and box containment of u★
        gy = self.constraint_values_y(self.y_star)
        gz = self.constraint_values_z(self.z_star)
        assert np.all(gy < 0), (
            f"{type(self).__name__}: y★ violates {(~(gy < 0)).sum()} y-constraints")
        assert np.all(gz < 0), (
            f"{type(self).__name__}: z★ violates {(~(gz < 0)).sum()} z-constraints")
        assert (np.all(np.abs(self.y_star) < 1.0) and
                np.all(np.abs(self.z_star) < 1.0)), (
            f"{type(self).__name__}: u★ lies outside the box [-1,1]^{{2d}}")


# ─────────────────────────────────────────────────────────────────────────────
# Concrete problem instances
# ─────────────────────────────────────────────────────────────────────────────

class ProblemOriginal(GameProblem):
    """
    Original shifted formulation.

    A   ~ √100 · N(0,1)^{d×d}   (non-symmetric, random-normal entries)
    B_i ~ L_i L_i^T / 10        (Wishart, L_i ~ N)
    c_i ~ N(0, I_d)
    d_i ~ U[0.1, 1.0]

    Saddle point y★ = [0.30, 0.40],  z★ = [0.28, 0.42].
    Constraints are recentered around (y★, z★) so that g_i(y★) = -d_i < 0.

    Recentering formula:
        g_i(y) := (y - y★)^T B_i (y - y★) + c_i^T (y - y★) - d_i
        expanded: y^T B_i y + (c_i - 2 B_i y★)^T y - (d_i + c_i^T y★ - y★^T B_i y★)
    """

    def __init__(self) -> None:
        super().__init__()
        rng = np.random.default_rng(46)

        self.d           = 2
        self.M           = 1000
        self.SIGMA_NOISE = 0.5

        self.A      = self.SIGMA_NOISE * rng.standard_normal((self.d, self.d))

        # Optimal point, because if (0, 0) and (0, 0) then the optimal point is (0, 0)
        self.y_star = np.array([0.28, 0.42])
        self.z_star = np.array([0.28, 0.42])

        # Raw constraint data
        _Ly    = rng.standard_normal((self.M, self.d, self.d))
        By_raw = np.einsum('nij,nkj->nik', _Ly, _Ly) / 10.0
        cy_raw = rng.standard_normal((self.M, self.d))
        dy_raw = rng.uniform(0.1, 1.0, self.M)

        _Lz    = rng.standard_normal((self.M, self.d, self.d))
        Bz_raw = np.einsum('nij,nkj->nik', _Lz, _Lz) / 10.0
        cz_raw = rng.standard_normal((self.M, self.d))
        dz_raw = rng.uniform(0.1, 1.0, self.M)

        # Recenter constraints around y★
        _By_ys  = np.einsum('nij,j->ni', By_raw, self.y_star)
        self.By = By_raw
        self.cy = cy_raw - 2.0 * _By_ys
        self.dy = (dy_raw
                   + cy_raw @ self.y_star
                   - np.einsum('ni,i->n', _By_ys, self.y_star))

        # Recenter constraints around z★
        _Bz_zs  = np.einsum('nij,j->ni', Bz_raw, self.z_star)
        self.Bz = Bz_raw
        self.cz = cz_raw - 2.0 * _Bz_zs
        self.dz = (dz_raw
                   + cz_raw @ self.z_star
                   - np.einsum('ni,i->n', _Bz_zs, self.z_star))

        self._finalize()


class ProblemPaper(GameProblem):
    """
    Experimental setup from arxiv:2509.12613, p.24.

    A   — symmetric PSD, eigenvalues i.i.d. U[0,4], via QR factorisation
          (L = ||Ã||_2 = ||A||_2)
    B_i — symmetric PSD, eigenvalues i.i.d. U[0,2], via QR factorisation
    c_i — each component i.i.d. U[-10, -5]
    d_i — paper uses U[-1,0]; stored as dy = -d_paper ∈ U[0,1]

    Saddle point y★ = z★ = 0 (origin is strictly feasible since dy > 0).
    Operator F(u) = [Az ; -A^T y]  (no bias, since y★ = z★ = 0).
    """

    def __init__(self) -> None:
        super().__init__()
        rng = np.random.default_rng(46)

        self.d           = 2
        self.M           = 1000
        self.SIGMA_NOISE = 0.5

        # Game matrix: symmetric PSD, eigenvalues ~ U[0,4]
        _lam     = rng.uniform(0, 4, self.d)
        _Q, _    = np.linalg.qr(rng.standard_normal((self.d, self.d)))
        self.A   = _Q @ np.diag(_lam) @ _Q.T

        self.y_star = np.array([0.28, 0.42])
        self.z_star = np.array([0.28, 0.42])

        # The following points are not in the feasible set of the problem
        # self.y_star = np.array([-0.5,-0.5])
        # self.z_star = np.array([-0.5,-0.5])

        self.By = self._psd_matrices(rng, self.M, self.d, lam_max=2.0)
        self.cy = rng.uniform(-10, -5, (self.M, self.d))
        self.dy = rng.uniform(0, 1, self.M)    # -d_paper, d_paper ~ U[-1,0]

        self.Bz = self._psd_matrices(rng, self.M, self.d, lam_max=2.0)
        self.cz = rng.uniform(-10, -5, (self.M, self.d))
        self.dz = rng.uniform(0, 1, self.M)

        self._finalize()

    @staticmethod
    def _psd_matrices(rng, M: int, d: int, lam_max: float) -> np.ndarray:
        """Generate M symmetric PSD (d times d) matrices via QR with U[0, lam_max] eigenvalues."""
        M_rand = rng.standard_normal((M, d, d))
        lams   = rng.uniform(0, lam_max, (M, d))
        B = np.zeros((M, d, d))
        for i in range(M):
            Q_i, _ = np.linalg.qr(M_rand[i])
            B[i]   = Q_i @ np.diag(lams[i]) @ Q_i.T
        return B


class ProblemHighDim(GameProblem):
    """
    Higher-dimensional variant of ProblemPaper.

    Same mathematical structure (symmetric PSD game matrix, quadratic
    constraints with QR-generated PSD matrices), but the per-player
    variable dimension d is configurable (default 10).

    Saddle point y★ = z★ = 0.28 · 1_d  (strictly inside the box and
    feasible due to the constraint generation).

    Parameters
    ----------
    d     : int   — per-player variable dimension (default 10).
    M     : int   — number of constraints per player (default 1000).
    seed  : int   — random seed for reproducibility (default 46).
    """

    def __init__(self, d: int = 10, M: int = 1000, seed: int = 46) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)

        self.d           = d
        self.M           = M
        self.SIGMA_NOISE = 0.5

        # Game matrix: symmetric PSD, eigenvalues ~ U[0, 4]
        _lam     = rng.uniform(0, 4, self.d)
        _Q, _    = np.linalg.qr(rng.standard_normal((self.d, self.d)))
        self.A   = _Q @ np.diag(_lam) @ _Q.T

        # Saddle point inside [-1, 1]^d
        self.y_star = np.full(self.d, 0.28)
        self.z_star = np.full(self.d, 0.28)

        self.By = ProblemPaper._psd_matrices(rng, self.M, self.d, lam_max=2.0)
        self.cy = rng.uniform(-10, -5, (self.M, self.d))
        self.dy = rng.uniform(0, 1, self.M)

        self.Bz = ProblemPaper._psd_matrices(rng, self.M, self.d, lam_max=2.0)
        self.cz = rng.uniform(-10, -5, (self.M, self.d))
        self.dz = rng.uniform(0, 1, self.M)

        self._finalize()
