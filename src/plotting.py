"""
plotting.py
-----------
  plot_feasible_set(problem, save_path, …)
      (a) Constraint boundary curves for both players in [-1,1]^2.

  plot_dual_gap(all_results, K, save_path)
      (b) Expected Modified Dual Gap Function vs iterations.

  plot_infeasibility_y(all_results, K, save_path)
      (c) Infeasibility gap Σ g_i^+(y) vs iterations (Player 1).

  plot_infeasibility_z(all_results, K, save_path)
      (d) Infeasibility gap Σ g_i^+(z) vs iterations (Player 2).

  plot_trajectories(traj_results, problem, save_path)
      Iterate paths overlaid on feasible-set background.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.alg_settings import STYLE_BY_LABEL


FIG_WIDTH = 8
FIG_HEIGHT = 5.5
MARK_EVERY = 300
SMOOTH_DEFAULT = 25
ZERO_FLOOR = 1e-8

# ─────────────────────────────────────────────────────────────────────────────
# Shared style registry
# ─────────────────────────────────────────────────────────────────────────────

def _get_style(label: str) -> dict:
    """Look up visual style for *label* from the algorithm settings registry."""
    style = STYLE_BY_LABEL.get(label)
    if style is not None:
        return style
    return dict(color="gray", lw=1.2, ls="-", zorder=1)


def _build_legend_handles(all_results: dict) -> tuple:
    handles, labels = [], []
    for lbl in all_results.keys():
        st = _get_style(lbl)
        h  = Line2D([0], [0],
                    color=st['color'],
                    lw=st.get('lw', 1.4),
                    ls=st.get('ls', '-'),
                    marker=st.get('marker', ''),
                    markersize=st.get('markersize', 5))
        handles.append(h)
        labels.append(lbl)
    return handles, labels


def _smooth(x: np.ndarray, w: int = 30) -> np.ndarray:
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, 'same')


def _aggregate(results_list: list, key: str) -> np.ndarray:
    return np.stack([np.array(r[key]) for r in results_list], axis=0)


def _savefig(fig: plt.Figure, save_path) -> None:
    if save_path:
        # bbox_inches='tight' guarantees the dropped-down legend isn't cut off
        fig.savefig(save_path, dpi=250, bbox_inches='tight', format='png')
        print(f"  Saved: {save_path}")


def _eval_constraints(B, c, d_vals, pts: np.ndarray) -> np.ndarray:
    N_pts = pts.shape[0]
    CHUNK = 100
    out   = np.empty((B.shape[0], N_pts))
    for s in range(0, B.shape[0], CHUNK):
        e           = min(s + CHUNK, B.shape[0])
        Bc, cc, dc  = B[s:e], c[s:e], d_vals[s:e]
        Bp          = np.einsum('nde,pe->npd', Bc, pts)
        quad        = np.einsum('pd,npd->np', pts, Bp)
        lin         = pts @ cc.T
        out[s:e]    = quad + lin.T - dc[:, None]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# (a) Feasible-set figure
# ─────────────────────────────────────────────────────────────────────────────
def plot_feasible_set(
    problem,
    save_path=None,
    display_contour_lines: bool = False,
) -> plt.Figure:
    """
    Visualise S = X ∩ Y for each player in the shared domain Y = [-1,1]^{2}.

    X is the set of points satisfying all functional (quadratic) constraints.
    Y = [-1,1]^{2} is the bounding box (the entire plot domain).
    S = X ∩ Y is coloured; the infeasible part of Y is left white.

    Both players share the same constraint *structure* (independent random
    instances with the same law), so their feasible sets are shown in the same
    coordinate space with distinct colours.

    Parameters
    ----------
    problem                 : GameProblem instance.
    save_path               : file path to save PNG, or None.
    display_contour_lines   : draw individual constraint level-zero curves.
    """
    res    = 300
    xs     = np.linspace(-1.0, 1.0, res)
    XX, YY = np.meshgrid(xs, xs)
    pts    = np.column_stack([XX.ravel(), YY.ravel()])

    # --- evaluate all M constraints for each player at every grid point -------
    g_y = _eval_constraints(problem.By, problem.cy, problem.dy, pts)  # (M, res^{2})
    g_z = _eval_constraints(problem.Bz, problem.cz, problem.dz, pts)  # (M, res^{2})

    # S_y = {y ∈ Y : g_i^y(y) ≤ 0  ∀i}   (True where feasible)
    # S_z = {z ∈ Y : g_i^z(z) ≤ 0  ∀i}
    feas_y = (g_y <= 0).all(axis=0).reshape(res, res).astype(float)
    feas_z = (g_z <= 0).all(axis=0).reshape(res, res).astype(float)

    # colours
    COLOR_Y  = '#2ca02c'   # green  – Player 1 feasible set
    COLOR_Z  = '#1f77b4'   # blue   – Player 2 feasible set
    ALPHA_Y  = 0.50
    ALPHA_Z  = 0.38

    fig, ax = plt.subplots(figsize=(6, 6))

    # Draw the bounding box Y = [-1,1]^{2} as a light background so the
    # infeasible area is visually distinct (light grey).
    ax.set_facecolor('#f5f5f5')

    # Shade S_y and S_z.  The mask is 1 where feasible, 0 where infeasible;
    # contourf with levels=[0.5, 1.5] fills exactly the feasible (value=1) cells.
    ax.contourf(XX, YY, feas_y, levels=[0.5, 1.5],
                colors=[COLOR_Y], alpha=ALPHA_Y, zorder=2)
    ax.contourf(XX, YY, feas_z, levels=[0.5, 1.5],
                colors=[COLOR_Z], alpha=ALPHA_Z, zorder=3)

    # Draw the boundary of the feasible set for each player as a solid contour.
    try:
        ax.contour(XX, YY, feas_y, levels=[0.5],
                   colors=[COLOR_Y], linewidths=1.2, zorder=4)
    except Exception:
        pass
    try:
        ax.contour(XX, YY, feas_z, levels=[0.5],
                   colors=[COLOR_Z], linewidths=1.0, zorder=4)
    except Exception:
        pass

    # Optionally draw individual constraint level-zero curves.
    if display_contour_lines:
        for i in range(0, problem.M):
            try:
                ax.contour(XX, YY, g_y[i].reshape(res, res), levels=[0.0],
                           colors=[COLOR_Y], linewidths=0.25, alpha=0.40, zorder=5)
            except Exception:
                pass
            try:
                ax.contour(XX, YY, g_z[i].reshape(res, res), levels=[0.0],
                           colors=[COLOR_Z], linewidths=0.20, alpha=0.30, zorder=5)
            except Exception:
                pass

    # Draw the bounding box Y border.
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        spine.set_edgecolor('black')

    # Mark the optimal saddle point(s).
    y_opt = problem.y_star
    z_opt = problem.z_star
    same_point = np.allclose(y_opt, z_opt, atol=1e-8)

    handles = [
        Patch(facecolor=COLOR_Y, alpha=ALPHA_Y + 0.2, label=r'$S_y = X_y \cap Y$  (Player 1 feasible)'),
        Patch(facecolor=COLOR_Z, alpha=ALPHA_Z + 0.2, label=r'$S_z = X_z \cap Y$  (Player 2 feasible)'),
        Patch(facecolor='#f5f5f5', edgecolor='black', lw=1.0, label=r'$Y = [-1,1]^d$  (infeasible part)'),
    ]

    if same_point:
        # Both players share the same saddle point — show a single gold star.
        ax.plot(y_opt[0], y_opt[1], marker='*', color='gold',
                markersize=16, zorder=10, markeredgecolor='#333', markeredgewidth=0.8)
        handles.append(
            Line2D([0], [0], marker='*', color='w',
                   label=r'$y^\star = z^\star$ (saddle point)',
                   markerfacecolor='gold', markeredgecolor='#333',
                   markeredgewidth=0.6, markersize=13)
        )
    else:
        ax.plot(y_opt[0], y_opt[1], marker='*', color='darkgreen',
                markersize=14, zorder=10, markeredgecolor='white', markeredgewidth=0.8)
        ax.plot(z_opt[0], z_opt[1], marker='*', color='darkblue',
                markersize=14, zorder=10, markeredgecolor='white', markeredgewidth=0.8)
        handles += [
            Line2D([0], [0], marker='*', color='w', label=r'$y^\star$ (Player 1 optimal)',
                   markerfacecolor='darkgreen', markersize=12),
            Line2D([0], [0], marker='*', color='w', label=r'$z^\star$ (Player 2 optimal)',
                   markerfacecolor='darkblue',  markersize=12),
        ]

    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
    ax.set_xlabel('Coordinate 1', fontsize=11)
    ax.set_ylabel('Coordinate 2', fontsize=11)
    ax.set_title(r'Feasible set $S = X \cap Y$ for each player', fontsize=13)
    ax.grid(True, alpha=0.20, lw=0.4, zorder=0)
    ax.legend(handles=handles, fontsize=8.5, loc='upper right',
              framealpha=0.92, edgecolor='gray')
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig


def _draw_metric(ax, all_results, key, ylabel, title, K, smooth_w=25, target_epsilon=None, auto_xlim=False) -> None:
    K_plot = K
    if auto_xlim:
        max_k = 0
        for label, results_list in all_results.items():
            arr = _aggregate(results_list, key)
            # Find where values are strictly above the visual "zero" floor
            mask = arr > 1e-8
            if np.any(mask):
                max_k = max(max_k, np.max(np.where(mask)[1]))
        
        if max_k > 0:
            # Add a 5% visual margin after hitting zero
            margin = max(10, int(K * 0.02))
            K_plot = min(K, int(max_k * 1.05) + margin)

    iters = np.arange(1, K_plot + 1)
    
    for label, results_list in all_results.items():
        # Slice arrays up to K_plot
        arr  = _aggregate(results_list, key)[:, :K_plot]
        mean = arr.mean(axis=0)
        st   = _get_style(label)
        
        # for row in arr:
        #     ax.semilogy(iters, np.maximum(row, 1e-8), color=st['color'], lw=0.4, alpha=0.18)
        
        ax.semilogy(iters, np.maximum(_smooth(mean, smooth_w), 1e-8),
                    color=st['color'], lw=st.get('lw', 1.6), ls=st.get('ls', '-'),
                    marker=st.get('marker', ''), markevery=st.get('markevery', None),
                    markersize=st.get('markersize', 5), label=label, zorder=st.get('zorder', 3))

    if target_epsilon is not None:
        ax.axhline(target_epsilon, color='black', lw=1.1, ls='--', alpha=0.65, zorder=6)
        ax.text(K_plot * 0.015, target_epsilon * 1.25, fr'$\varepsilon = {target_epsilon:.1e}$',
                fontsize=8.5, color='black', alpha=0.75, va='bottom')

    ax.set_xlabel('Number of iterations', fontsize=11)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=13)
    ax.set_xlim(0, K_plot)
    ax.grid(True, which='both', alpha=0.25, lw=0.4)


_legend_already_saved: set = set()


def _save_legend_image(all_results: dict, save_path: str) -> None:
    """Save a standalone PNG containing only the legend (no axes/plot).

    Writes the file at most once per save_path per process run.
    """
    if save_path in _legend_already_saved:
        return
    _legend_already_saved.add(save_path)

    handles, labels = _build_legend_handles(all_results)
    n = len(labels)

    # Create a minimal figure just for the legend
    fig_leg = plt.figure(figsize=(max(6, 0.12 * max(len(l) for l in labels)), max(1.5, 0.38 * n)))
    fig_leg.legend(handles, labels, loc='center', ncol=1, fontsize=10,
                   framealpha=0.95, edgecolor='gray', borderpad=1.0,
                   handlelength=3.0, handletextpad=0.8, labelspacing=0.6)
    fig_leg.savefig(save_path, dpi=250, bbox_inches='tight', format='png')
    print(f"  Saved legend: {save_path}")
    plt.close(fig_leg)


def _add_legend(fig, ax, all_results, legend_save_path=None) -> None:
    handles, labels = _build_legend_handles(all_results)
    # Remove any per-axes legend that matplotlib may have auto-created
    ax_legend = ax.get_legend()
    if ax_legend is not None:
        ax_legend.remove()

    if len(all_results) > 2 and legend_save_path is not None:
        # Many algorithms: save legend to a separate image, keep figure clean
        _save_legend_image(all_results, legend_save_path)
    else:
        # Few algorithms: place the legend below the axes on the figure
        fig.legend(handles, labels, loc='upper center', ncol=1, fontsize=9,
                   bbox_to_anchor=(0.5, 0.0), framealpha=0.9, edgecolor='gray',
                   borderaxespad=1.0)


# ─────────────────────────────────────────────────────────────────────────────
# (b–d) Convergence figures
# ─────────────────────────────────────────────────────────────────────────────
def _make_metric_figure(all_results: dict, external_legend: bool = False) -> tuple:
    if external_legend:
        # Legend will be saved to a separate file — no extra vertical space needed
        fig, ax = plt.subplots(figsize=(8, 5.5))
    else:
        n_legend = len(all_results)
        legend_height = max(1.2, 0.35 * n_legend)
        fig, ax = plt.subplots(figsize=(8, 5.5 + legend_height))
        fig.subplots_adjust(bottom=legend_height / (5.5 + legend_height))
    return fig, ax


def plot_dual_gap(all_results: dict, K: int, save_path=None, target_epsilon=None,
                  legend_save_path=None) -> plt.Figure:
    external = len(all_results) > 2 and legend_save_path is not None
    fig, ax = _make_metric_figure(all_results, external_legend=external)
    _draw_metric(ax, all_results, key='dual_gap', ylabel='Expected Empirical Dual Gap',
                 title='Expected Modified Dual Gap Function', K=K, target_epsilon=target_epsilon,
                 auto_xlim=False)
    _add_legend(fig, ax, all_results, legend_save_path=legend_save_path)
    if external:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=[0, fig.subplotpars.bottom, 1, 1])
    _savefig(fig, save_path)
    return fig

def plot_step_sizes(all_results: dict, K: int, save_path=None,
                    legend_save_path=None) -> plt.Figure:
    external = len(all_results) > 2 and legend_save_path is not None
    fig, ax = _make_metric_figure(all_results, external_legend=external)
    _draw_metric(ax, all_results, key='step_sizes', ylabel='Step size',
                 title='Step size schedule', K=K,  auto_xlim=False)
    _add_legend(fig, ax, all_results, legend_save_path=legend_save_path)
    if external:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=[0, fig.subplotpars.bottom, 1, 1])
    _savefig(fig, save_path)
    return fig

def plot_Nks(all_results: dict, K: int, save_path=None,
             legend_save_path=None) -> plt.Figure:
    external = len(all_results) > 2 and legend_save_path is not None
    fig, ax = _make_metric_figure(all_results, external_legend=external)
    _draw_metric(ax, all_results, key='Nks', ylabel='N',
                 title='RFU Steps size N_k', K=K,  auto_xlim=False)
    _add_legend(fig, ax, all_results, legend_save_path=legend_save_path)
    if external:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=[0, fig.subplotpars.bottom, 1, 1])
    _savefig(fig, save_path)
    return fig


def plot_infeasibility_y(all_results: dict, K: int, save_path=None, target_epsilon=None,
                         legend_save_path=None) -> plt.Figure:
    external = len(all_results) > 2 and legend_save_path is not None
    fig, ax = _make_metric_figure(all_results, external_legend=external)
    _draw_metric(ax, all_results, key='inf_y', ylabel=r'Averaged $\sum g_i^+(y)$',
                 title='Infeasibility Gap (Player 1)', K=K,
                 auto_xlim=True)
    _add_legend(fig, ax, all_results, legend_save_path=legend_save_path)
    if external:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=[0, fig.subplotpars.bottom, 1, 1])
    _savefig(fig, save_path)
    return fig


def plot_infeasibility_z(all_results: dict, K: int, save_path=None, target_epsilon=None,
                         legend_save_path=None) -> plt.Figure:
    external = len(all_results) > 2 and legend_save_path is not None
    fig, ax = _make_metric_figure(all_results, external_legend=external)
    _draw_metric(ax, all_results, key='inf_z', ylabel=r'Averaged $\sum g_i^+(z)$',
                 title='Infeasibility Gap (Player 2)', K=K,
                 auto_xlim=True)
    _add_legend(fig, ax, all_results, legend_save_path=legend_save_path)
    if external:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=[0, fig.subplotpars.bottom, 1, 1])
    _savefig(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# (e) Wall-clock time bar chart
# ─────────────────────────────────────────────────────────────────────────────
def plot_wall_clock(all_times: dict, n_seeds: int, save_path=None) -> plt.Figure:
    labels = list(all_times.keys())
    means  = [np.mean(all_times[l]) for l in labels]
    stds   = [np.std(all_times[l])  for l in labels] if n_seeds > 1 else None
    colors = [_get_style(l)['color'] for l in labels]

    # Sort slowest-at-top so the fastest algorithm is at the bottom
    order  = np.argsort(means)[::-1]
    labels = [labels[i] for i in order]
    means  = [means[i]  for i in order]
    colors = [colors[i] for i in order]
    if stds is not None:
        stds = [stds[i] for i in order]

    n = len(labels)
    bar_height = max(0.55, 0.8 if n <= 5 else 0.5)
    fig_h = max(3.0, 0.7 * n + 1.5)
    fig, ax = plt.subplots(figsize=(9, fig_h))

    y_pos = np.arange(n)
    xerr  = stds if stds is not None else None
    bars  = ax.barh(y_pos, means, height=bar_height, color=colors, alpha=0.85,
                    edgecolor='black', linewidth=0.6, xerr=xerr,
                    capsize=4, error_kw=dict(lw=1.0, capthick=1.0))

    # Annotate each bar with the numeric value
    for bar, m in zip(bars, means):
        ax.text(bar.get_width() + max(means) * 0.015, bar.get_y() + bar.get_height() / 2,
                f'{m:.1f}s', va='center', fontsize=9, fontweight='bold')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('Wall-clock time (seconds)', fontsize=11)
    ax.set_title(f'Average wall-clock time per algorithm  (N_seeds={n_seeds})', fontsize=13)
    ax.set_xlim(0, max(means) * 1.18)
    ax.grid(True, axis='x', alpha=0.3, lw=0.4)
    ax.invert_yaxis()
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Trajectory plot
# ─────────────────────────────────────────────────────────────────────────────
def plot_trajectories(
    traj_results: dict, 
    problem, 
    directory_path: str, 
    trajectory_by_alg_variant_path:str, 
    main_label:str,
    ext:str,
) -> plt.Figure:
    import matplotlib.colors as mcolors
    from matplotlib.collections import LineCollection

    res    = 200
    xs     = np.linspace(-1.0, 1.0, res)
    XX, YY = np.meshgrid(xs, xs)
    pts    = np.column_stack([XX.ravel(), YY.ravel()])

    g_y_grid   = _eval_constraints(problem.By, problem.cy, problem.dy, pts)
    g_z_grid   = _eval_constraints(problem.Bz, problem.cz, problem.dz, pts)
    feasible_y = (g_y_grid <= 0).all(axis=0).reshape(res, res)
    feasible_z = (g_z_grid <= 0).all(axis=0).reshape(res, res)

    def _plot_player(ax, feasible_grid, title, dim_slice, player_tag, g_grid, line_color, results_to_draw):
        color = '#2ca02c' if player_tag == 'y' else '#1f77b4'
        feas  = feasible_grid.astype(float)
        ax.set_facecolor('#f5f5f5')
        ax.contourf(XX, YY, feas, levels=[0.5, 1.5], colors=[color], alpha=0.40, zorder=1)
        try: ax.contour(XX, YY, feas, levels=[0.5], colors=[color], linewidths=1.0, zorder=2)
        except: pass
        
        for i in range(0, problem.M, 15):
            try: ax.contour(XX, YY, g_grid[i].reshape(res, res), levels=[0.0], colors=[line_color], linewidths=0.20, alpha=0.30, zorder=2)
            except: pass

        for label, res_dict in results_to_draw.items():
            if 'avg_iterates' not in res_dict: continue
            coords = res_dict['avg_iterates'][:, dim_slice]
            n      = len(coords)
            if n < 2: continue
            st     = _get_style(label)
            base_c = mcolors.to_rgb(st['color'])
            pale   = tuple(base_c)

            points   = coords.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            t_vals   = np.linspace(0.0, 1.0, n - 1)
            colors_seg = [tuple(pale[c] + t * (base_c[c] - pale[c]) for c in range(3)) for t in t_vals]
            lc = LineCollection(segments, colors=colors_seg, linewidths=st.get('lw', 2.2), linestyle=st.get('ls', '-'), zorder=4, alpha=1)
            ax.add_collection(lc)
            ax.scatter(coords[:, 0], coords[:, 1], color=st['color'], s=12, zorder=6, alpha=0.9, edgecolors='white', linewidths=0.4)

            step = max(1, n // 10)
            for idx in range(step, n - 1, step):
                dx = coords[idx, 0] - coords[idx - 1, 0]
                dy = coords[idx, 1] - coords[idx - 1, 1]
                if np.hypot(dx, dy) < 0.005: continue
                ax.annotate('', xy=(coords[idx, 0], coords[idx, 1]), xytext=(coords[idx, 0] - dx * 0.01, coords[idx, 1] - dy  * 0.01),
                            arrowprops=dict(arrowstyle='->', color=st['color'], lw=1.6), zorder=5)

            ax.plot(coords[0,  0], coords[0,  1], 'o', color=st['color'], ms=7, zorder=6, markeredgecolor='white', markeredgewidth=0.8)
            ax.plot(coords[-1, 0], coords[-1, 1], '*', color=st['color'], ms=11, zorder=6, markeredgecolor='white', markeredgewidth=0.6)

        opt = problem.y_star if player_tag == 'y' else problem.z_star
        ax.plot(opt[0], opt[1], marker='*', color='gold', markersize=15, zorder=9, markeredgecolor='#333', markeredgewidth=0.8)

        ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel(f'{player_tag}₁', fontsize=11)
        ax.set_ylabel(f'{player_tag}₂', fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.2, lw=0.4)

    def _legend(results):
        handles, labels = [], []
        for label in results:
            st = _get_style(label)
            handles.append(Line2D([0], [0], color=st['color'], lw=st.get('lw', 1.6), ls=st.get('ls', '-')))
            labels.append(label)
        handles += [
            Line2D([0], [0], marker='o', color='gray', ls='', ms=7, markeredgecolor='white'),
            Line2D([0], [0], marker='*', color='gray', ls='', ms=11, markeredgecolor='white'),
            Line2D([0], [0], marker='*', color='w', ls='', ms=13, markerfacecolor='gold', markeredgecolor='#333', markeredgewidth=0.6),
        ]
        labels += ['Start', 'End', r'$u^\star$ (saddle point)']
        return handles, labels

    # ── Main combined figures ──────────────────────────────────────────────────
    # Increased vertical size from (6.5, 6) to (8, 10)
    fig_y = plt.figure(figsize=(8, 10))
    ax_y  = fig_y.add_subplot(111)
    _plot_player(ax_y, feasible_y, 'Player 1 space  (y₁ vs y₂)', slice(0, 2), 'y', g_y_grid, 'black', results_to_draw=traj_results)
    h, l = _legend(traj_results)
    # ax_y.legend(h, l, loc='upper center', ncol=1, fontsize=9, bbox_to_anchor=(0.5, -0.1), framealpha=0.9)
    fig_y.suptitle('Iterate Trajectories (Running Average)', fontsize=13)
    fig_y.tight_layout()

    fig_z = plt.figure(figsize=(8, 10))
    ax_z  = fig_z.add_subplot(111)
    _plot_player(ax_z, feasible_z, 'Player 2 space  (z₁ vs z₂)', slice(2, 4), 'z', g_z_grid, 'navy', results_to_draw=traj_results)
    h, l = _legend(traj_results)
    # ax_z.legend(h, l, loc='upper center', ncol=1, fontsize=9, bbox_to_anchor=(0.5, -0.1), framealpha=0.9)
    fig_z.suptitle('Iterate Trajectories (Running Average)', fontsize=13)
    fig_z.tight_layout()

    if main_label:
        _savefig(fig_y, f"{directory_path}/{main_label}_y{ext}")
        _savefig(fig_z, f"{directory_path}/{main_label}_z{ext}")

        for label, res_dict in traj_results.items():
            if 'avg_iterates' not in res_dict: continue
            single = {label: res_dict}
            safe_label   = label.replace(' ', '_')

            for player_tag, feasible_grid, g_grid, dim_slice, lc in [
                ('y', feasible_y, g_y_grid, slice(0, 2), 'black'),
                ('z', feasible_z, g_z_grid, slice(2, 4), 'navy'),
            ]:
                fig_s = plt.figure(figsize=(8, 10))
                ax_s  = fig_s.add_subplot(111)
                _plot_player(ax_s, feasible_grid, f'Player {1 if player_tag == "y" else 2} space – {label}', dim_slice, player_tag, g_grid, lc, results_to_draw=single)
                h, l = _legend(single)
                ax_s.legend(h, l, loc='upper center', ncol=1, fontsize=9, bbox_to_anchor=(0.5, -0.1), framealpha=0.9)
                fig_s.suptitle(f'Iterate Trajectory – {label}', fontsize=13)
                fig_s.tight_layout()
                _savefig(fig_s, f"{trajectory_by_alg_variant_path}/{safe_label}_{player_tag}{ext}")
                plt.close(fig_s)

    plt.close(fig_z)
    return fig_y


def plot_stationarity(stationarity_errors: list, save_path=None) -> plt.Figure:
    smoothed = np.convolve(stationarity_errors, np.ones(100) / 100, 'valid')
    fig, ax  = plt.subplots(figsize=(8, 6))
    ax.plot(smoothed, color='steelblue', lw=1.5)
    ax.set_yscale('log')
    ax.set_title(r'Stationarity Error $\|z_{k+1/2} - z_k\|^2$', fontsize=13)
    ax.set_xlabel('Iteration (k)', fontsize=11)
    ax.set_ylabel('Squared Norm (Log Scale)', fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig


def plot_feasibility_violation(feasibility_errors: list, save_path=None) -> plt.Figure:
    smoothed = np.convolve(feasibility_errors, np.ones(100) / 100, 'valid')
    fig, ax  = plt.subplots(figsize=(8, 6))
    ax.plot(smoothed, color='firebrick', lw=1.5)
    ax.set_yscale('log')
    ax.set_title('Squared Max Constraint Violation', fontsize=13)
    ax.set_xlabel('Iteration (k)', fontsize=11)
    ax.set_ylabel('Violation² (Log Scale)', fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig


if __name__ == "__main__":
    import datetime
    from src.problem import ProblemPaper

    problem = ProblemPaper()
    OUT = f'../{datetime.datetime.now()}'
    os.makedirs(OUT, exist_ok=True)
    plot_feasible_set(problem, save_path=f'{OUT}/fig_a_feasible_set.png', display_contour_lines=True)
