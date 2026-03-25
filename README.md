# Simulation for "A Variance Reduction Stochastic Extragradient Method With Randomized Feasibility Updates For Variational Inequality Problems"

This repository contains simulation code for the numerical experiments in [arxiv:2509.12613](https://arxiv.org/abs/2509.12613).

We benchmark three optimization algorithms on constrained zero-sum matrix games:

1. **SVRG-EG+RFU** from our work "A Variance Reduction Stochastic Extragradient Method With Randomized Feasibility Updates For Variational Inequality Problems"
2. **Modified Stochastic Korpelevich** and **Popov** methods from "Randomized Feasibility-Update Algorithms for Stochastic Variational Inequality Problems" by Abhishek Chakraborty, Angelia Nedic

---

## How to use this simulation code

### Prerequisites

- Python 3.10+

### Local setup

1. (Optional) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # macOS / Linux
   .venv\Scripts\activate      # Windows
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the simulation

```bash
python main.py
```

By default the simulation runs all 14 algorithm variants (6 SVRG-EG+RFU, 4 Modified Korpelevich, 4 Modified Popov) for 1 000 iterations on the paper problem setup.

### Configuration

Key parameters in `main.py`:

| Parameter | Default | Description |
|---|---|---|
| `_ProblemClass` | `ProblemPaper` | Problem setup. Uncomment one of `ProblemPaper`, `ProblemOriginal`, or `ProblemHighDim` |
| `K_COMPARE` | `12_000` | Number of iterations per algorithm |
| `N_SEEDS` | `5` | Number of random seeds (runs) to average over |
| `initial_point` | all `-2.0` | Starting point (intentionally infeasible) |

### Output

Results are saved to `./outputs/{TIMESTAMP}/` and include:

| File | Description |
|---|---|
| `fig_a_feasible_set.png` | Feasible region for both players (2D problems only) |
| `fig_b_dual_gap.png` | Dual gap convergence curves (log scale) |
| `fig_c_infeasibility_y.png` | Player 1 (y) constraint violation over iterations |
| `fig_d_infeasibility_z.png` | Player 2 (z) constraint violation over iterations |
| `fig_e_wall_clock.png` | Wall-clock execution time comparison (bar chart) |
| `fig_f_step_sizes.png` | Step-size schedules over iterations |
| `fig_g_Nks.png` | Number of RFU steps (N_k) over iterations |
| `fig_g_trajectories_y.png` | Player 1 iterate trajectories (2D only) |
| `fig_g_trajectories_z.png` | Player 2 iterate trajectories (2D only) |
| `fig_legend.png` | Shared legend for all plots |

### Project structure

```
simulation/
├── main.py              # Entry point: configure, run, and plot
├── requirements.txt     # Python dependencies
└── src/
    ├── algorithms.py    # SVRG-EG+RFU, Modified Korpelevich, Modified Popov
    ├── alg_rfs.py       # Algorithm 1 — Random Feasibility Steps subroutine
    ├── alg_settings.py  # Algorithm variant definitions and plot styling
    ├── alg_utils.py     # Step-size sequences and RFU schedulers
    ├── plotting.py      # All figure-generation functions
    └── problem.py       # Problem classes: ProblemPaper, ProblemOriginal, ProblemHighDim
```

---

## Problem

We implemented several scenarios for the following problem:

$$
\min_{y} \max_{z} \; \mathbb{E}[y^T A z + \langle \zeta_1, y \rangle - \langle \zeta_2, z \rangle]
$$

subject to

$$
y \in [-1,1]^2, \quad z \in [-1,1]^2
$$

$$
\langle y, B_i y \rangle + \langle c_i, y \rangle - d_i \le 0
$$

$$
\langle z, B_i z \rangle + \langle c_i, z \rangle - d_i \le 0, \quad i = 1,\dots,1000
$$

where $\zeta_1, \zeta_2 \sim \mathcal{N}(0, 0.5^2 \mathbf{I}_2)$.

Since $\mathbb{E}[\zeta_1] = \mathbb{E}[\zeta_2] = 0$, the objective reduces to $y^T A z$.

---

### Problem setup 1 — problem setup from the paper

We generate $A$ with eigenvalues in $[0, 4]$: form a diagonal matrix $\Lambda_A$ with entries from $\mathcal{U}[0,4]$, draw a random $M$, compute its QR factorization $M = QR$, and set $A = Q\Lambda_A Q^T$.
The matrices $B_i$ have eigenvalues from $\mathcal{U}[0,2]$; the vectors $c_i$ from $\mathcal{U}[-10,-5]$; and the scalars $d_i$ from $\mathcal{U}[-1,0]$.
The generated feasible set and the optimal point are illustrated in Figure~\ref{fig:subfig-feasible}; the constraint set has nonempty interior, so Assumption~\ref{assumption:error-bound} is satisfied.

![](./simulations/problem_formulation_1_from_paper/fig_a_feasible_set.png)
![](./simulations/problem_formulation_1_from_paper/fig_legend.png)
![](./simulations/problem_formulation_1_from_paper/fig_b_dual_gap.png)
![](./simulations/problem_formulation_1_from_paper/fig_c_infeasibility_y.png)
![](./simulations/problem_formulation_1_from_paper/fig_d_infeasibility_z.png)
![](./simulations/problem_formulation_1_from_paper/fig_g_trajectories_y.png)
![](./simulations/problem_formulation_1_from_paper/fig_g_trajectories_z.png)
![](./simulations/problem_formulation_1_from_paper/fig_e_wall_clock.png)

---

### Problem setup 2 — original setup

The game matrix $A$ is a dense non-symmetric random matrix with entries scaled by $\sqrt{100}$, i.e. $A = 0.5 \cdot N(0,1)^{d \times d}$.
The constraint matrices $B_i$ are generated as Wishart-type matrices $B_i = L_i L_i^T / 10$ where $L_i \sim \mathcal{N}(0, 1)^{d \times d}$; the vectors $c_i \sim \mathcal{N}(0, \mathbf{I}_d)$; and the scalars $d_i \sim \mathcal{U}[0.1, 1.0]$.
The saddle point is $y^\star = [0.28, 0.42]$, $z^\star = [0.28, 0.42]$.
Constraints are recentered around the saddle point so that $g_i(y^\star) = -d_i < 0$, ensuring strict feasibility:

$$
g_i(y) := (y - y^\star)^T B_i (y - y^\star) + c_i^T (y - y^\star) - d_i
$$

![](./simulations/problem_formulation_2/fig_a_feasible_set.png)
![](./simulations/problem_formulation_2/fig_legend.png)
![](./simulations/problem_formulation_2/fig_b_dual_gap.png)
![](./simulations/problem_formulation_2/fig_c_infeasibility_y.png)
![](./simulations/problem_formulation_2/fig_d_infeasibility_z.png)
![](./simulations/problem_formulation_2/fig_g_trajectories_y.png)
![](./simulations/problem_formulation_2/fig_g_trajectories_z.png)
![](./simulations/problem_formulation_2/fig_e_wall_clock.png)

---

### Problem setup 3 — higher dimensional setup

Higher dimensional version of Problem setup 1. The per-player variable dimension $d$ is configurable (default $d = 10$), while all other generation rules remain the same: symmetric PSD game matrix with eigenvalues from $\mathcal{U}[0,4]$, PSD constraint matrices with eigenvalues from $\mathcal{U}[0,2]$, $c_i \sim \mathcal{U}[-10,-5]$, and $d_i \sim \mathcal{U}[-1,0]$. The saddle point is $y^\star = z^\star = 0.28 \cdot \mathbf{1}_d$. Trajectory and feasible-set plots are not available for $d > 2$.

![](./simulations/problem_fromulation_3_higher_dim/fig_a_feasible_set.png)
![](./simulations/problem_fromulation_3_higher_dim/fig_legend.png)
![](./simulations/problem_fromulation_3_higher_dim/fig_b_dual_gap.png)
![](./simulations/problem_fromulation_3_higher_dim/fig_c_infeasibility_y.png)
![](./simulations/problem_fromulation_3_higher_dim/fig_d_infeasibility_z.png)
![](./simulations/problem_fromulation_3_higher_dim/fig_e_wall_clock.png)
