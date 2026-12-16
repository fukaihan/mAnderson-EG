import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# ============================================================
# Parameters setting
# ============================================================

D = 5                         
SEED = 306
M_VALUES = (1, 2, 3)
Q_VALUES = (0.8, 0.9, 0.99)
TAU_VALUES = (1.1, 1.5, 2.0)  
KAPPA = 10.0
COEFFICIENT_LIMIT = 5000.0
STEP_FACTOR = 0.9             # eta=t=STEP_FACTOR/L
TOL = 1.0e-8                 
MAX_ITER = 500                
PRINT_ALL_COUNTS = False      # optional: print every plotted integer count
PRINT_TRUNCATION_DIAGNOSTICS = False  # optional: explain tau-invariant runs


# ============================================================
# Problem setting
# ============================================================

class AffineSPDProblem:
   
    def __init__(self, A, solution):
        self.A = np.asarray(A, dtype=float).copy()
        self.x_star = np.asarray(solution, dtype=float).copy()
        self.b = self.A @ self.x_star
        eigenvalues = np.linalg.eigvalsh(self.A)
        self.a = float(eigenvalues[0])
        self.L = float(np.linalg.norm(self.A, 2))


    def F(self, x):
        return self.A @ (x - self.x_star)

    @staticmethod
    def project(x):
        return x

    @staticmethod
    def residual_from_F(x, fx, eta):
        return -eta * fx


def generate_problem(d=5, seed=306):
    rng = np.random.default_rng(seed)
    n = 2 * d

    b = rng.standard_normal(n)       
    x0 = rng.standard_normal(n)
    A0 = rng.standard_normal((n, n))
    A = A0.T @ A0 + np.eye(n)
    solution = np.linalg.solve(A, b)  
    
    return AffineSPDProblem(A, solution), x0


# ============================================================
# Algorithms: unregularized Anderson LS and fixed-step EG
# ============================================================


def solve_anderson_alpha(F_cols):

    _, p = F_cols.shape
    m_k = p - 1

    if m_k == 0:
        return np.ones(1)

    Fk = F_cols[:, -1]
    D = F_cols[:, :-1] - Fk[:, None]

    try:
        alpha_head, *_ = np.linalg.lstsq(D, -Fk, rcond=None)
    except np.linalg.LinAlgError:
        alpha_head = np.zeros(m_k)

    if alpha_head.size != m_k or not np.all(np.isfinite(alpha_head)):
        alpha_head = np.zeros(m_k)

    alpha = np.empty(m_k + 1, dtype=float)
    alpha[:-1] = alpha_head
    alpha[-1] = 1.0 - np.sum(alpha_head)

    if not np.all(np.isfinite(alpha)):
        alpha = np.zeros(m_k + 1, dtype=float)
        alpha[-1] = 1.0

    return alpha


def fixed_step_eg(problem, z, eta, fz):

    if fz is None:
        fz = problem.F(z)
    u = problem.project(z - eta * fz)
    
    return problem.project(z - eta * problem.F(u))


def manderson_eg(problem, x0, eta, m, q_values, M, kappa, tau, tol, max_iter):

    qs = np.asarray(q_values, dtype=float)
    x = x0.copy()
    sigma = 1
    residual_history = []
    G_history = []
    R_history = []
    counts = np.zeros(len(qs), dtype=int)
    count_history = []
    rows = []
    
    aa_steps = 0
    damped_steps = 0
    rejected_steps = 0
    evaluations = 0
    
    converged = False
    
    # Step 1
    for k in range(max_iter + 1):

        fx = problem.F(x)
        evaluations += 1
        norm_fx = float(np.linalg.norm(fx))
        
        if not np.isfinite(norm_fx):
            raise FloatingPointError(f"Nonfinite residual at m={m}, k={k}.")
            
        residual_history.append(norm_fx)
        
        if norm_fx <= tol or k == max_iter:
            converged = norm_fx <= tol
            count_history.append(counts.copy())
            break

        r_eta = problem.residual_from_F(x, fx, eta)
        gx = problem.project(x + r_eta)
        G_history.append(gx.copy())
        R_history.append(r_eta.copy())
        G_history = G_history[-(m + 1):]
        R_history = R_history[-(m + 1):]

    # Step 2
        m_k = min(m, k)
        R_cols = np.column_stack(R_history)
        G_cols = np.column_stack(G_history)
        
        alpha = solve_anderson_alpha(R_cols)

        z_aa = G_cols[:, -1].copy()
        if m_k:
            z_aa += (G_cols[:, :-1] - G_cols[:, [-1]]) @ alpha[:-1]

    # Step 3
        direction = z_aa - x
        direction_norm = float(np.linalg.norm(direction))
        alpha_l1 = float(np.sum(np.abs(alpha)))
        
        sigma_before = sigma
        cap = kappa * sigma ** (-tau)
        active = bool(alpha_l1 <= M and direction_norm != 0.0)
        
        if not np.all(np.isfinite(z_aa)) or not np.isfinite(direction_norm):
            raise FloatingPointError("Nonfinite Anderson predictor.")
            
        if active:
            damping = min(1.0, cap / direction_norm)
            z = x + damping * direction
            sigma += 1
            aa_steps += 1
            damped_steps += int(damping < 1.0)
        else:
            z = x.copy()
            damping = 0.0
            rejected_steps += 1

        fz = problem.F(z)
        evaluations += 1
        norm_fz = float(np.linalg.norm(fz))
        norm_r_x = eta * norm_fx
        norm_r_z = eta * norm_fz

        effective = active & (norm_fz <= qs * norm_fx)
        
        if k >= 1:
            counts += effective.astype(int)
        count_history.append(counts.copy())
        rows.append({
            "k": k, "m_k": m_k, "sigma_before": sigma_before,
            "sigma_after": sigma, "alpha_l1": alpha_l1,
            "alpha_sum": float(np.sum(alpha)), "active": active,
            "direction_norm": direction_norm, "cap": cap,
            "damping": damping, "norm_R_x": norm_r_x,
            "norm_R_z": norm_r_z, "norm_F_x": norm_fx,
            "norm_F_z": norm_fz, "ratio": norm_fz / norm_fx,
            "effective": effective.copy(), "counts": counts.copy(),
        })

    # Step 4.
        x = fixed_step_eg(problem, z, eta, fz=fz)
        evaluations += 1
        if not np.all(np.isfinite(x)):
            raise FloatingPointError("Nonfinite fixed-step EG update.")

    count_array = np.asarray(count_history, dtype=int)
    
    return {
        "method": f"mAnderson-EG({m})", "m": m, "tau": float(tau), "stop_iter": k,
        "converged": converged, "N": np.arange(k + 1), "counts": count_array,
        "final_counts": counts.copy(),
        "x_final": x,
        "aa_steps": aa_steps, "damped_steps": damped_steps,
        "rejected_steps": rejected_steps, 
         "rows": rows,
    }


def run_tau_experiments(tau_values, d, seed, m_values,
                        q_values, kappa, M, step_factor,
                        tol, max_iter):

    problem, x0 = generate_problem(d, seed)
    eta = step_factor / problem.L
    experiments = []
    for tau in tau_values:
        results = [manderson_eg(problem, x0, eta, m, q_values, M,
                               kappa, tau, tol, max_iter) for m in m_values]
        experiments.append({"tau": float(tau), "results": results})

    return problem, x0, eta, experiments      


# ============================================================
# Plotting
# ============================================================


def summary_table(results, q_values):

    headers = ["Methods", "Total iteration"]
    headers += [f"S_K({q:g})" for q in q_values]

    lines = ["| " + " | ".join(headers) + " |"]

    for result in results:
        method = f"m = {result['m']}"
        K = str(result['stop_iter'])
        if not result['converged']:
            K += " (MAX_ITER)"
        counts = ([str(int(v)) for v in result['final_counts']]
                  if 'final_counts' in result
                  else ["—"] * len(q_values))
        cells = [method, K] + counts
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def print_results(experiments, q_values,
                  print_all_counts, print_truncation_diagnostics):

    for experiment in experiments:
        results = experiment['results']
        tau = experiment['tau']
        print(f"\ntau = {tau:.1f}\n")
        print(summary_table(results, q_values))
        if print_truncation_diagnostics:
            print("\nTruncation diagnostics (tau changes the cap, not the LS problem):")
            for result in results:
                active_rows = [row for row in result['rows'] if row['active']]
                required = max((row['direction_norm'] * row['sigma_before']**tau
                                for row in active_rows), default=0.0)
                print(f"m={result['m']}: active={result['aa_steps']}, "
                      f"damped={result['damped_steps']}, rejected={result['rejected_steps']}, "
                      f"max(||z_AA-x||*sigma^tau)={required:.6g}")
        if print_all_counts:
            print("\nALL PLOTTED COUNTS (a dash means the method has stopped)")
            labels = [f"m{r['m']},q{q:g}" for r in results for q in q_values]
            print(f"{'N':>5}" + ''.join(f" {label:>12}" for label in labels))
            for N in range(max(r['stop_iter'] for r in results) + 1):
                values = []
                for result in results:
                    values += [str(int(v)) for v in result['counts'][N]] if N <= result['stop_iter'] else ["-"] * len(q_values)
                print(f"{N:>5}" + ''.join(f" {v:>12}" for v in values))


def plot_effective_counts(experiments, q_values=None):

    q_values = Q_VALUES if q_values is None else q_values
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 12,
    })
    colors = ('#0072B2', '#D55E00', '#009E73')
    styles = ('-', '--', '-.')
    markers = ('o', 's', '^')
    fig, axes_grid = plt.subplots(1, len(experiments), figsize=(5.1 * len(experiments), 5.6),
                                 sharex=True, sharey=True, squeeze=False)
    axes = axes_grid[0]
    all_results = [result for experiment in experiments for result in experiment['results']]
    max_K = max(result['stop_iter'] for result in all_results)
    max_count = max(int(result['counts'].max()) for result in all_results)
    marker_every = max(4, max_K // 12)
    
    for ax, experiment in zip(axes, experiments):
        
        for i, result in enumerate(experiment['results']):
            color = colors[i % len(colors)]
            
            for j, q in enumerate(q_values):
                ax.plot(result['N'], result['counts'][:, j],
                        color=color, linestyle=styles[j % len(styles)], linewidth=2,
                        marker=markers[j % len(markers)], markersize=4,
                        markerfacecolor='white', markeredgewidth=1.0,
                        markevery=(j * max(1, marker_every // 3), marker_every),
                        label=rf'$m={result["m"]},\ q={q:g}$', zorder=3)
            K = result['stop_iter']
            ax.axvline(K, color=color, linestyle=':', linewidth=1.5, alpha=0.95, zorder=2)

            ax.text(K, 0.975 - 0.12 * (i % 2), rf'$K_{{{result["m"]}}}={K}$',
                    transform=ax.get_xaxis_transform(), color=color, fontsize=11,
                    ha='center', va='top',
                    bbox=dict(facecolor='white', edgecolor='none', pad=1.0), zorder=5)
        ax.set_title(rf'$\tau={experiment["tau"]:.1f}$', fontsize=19, pad=12)
        ax.set_xlabel(r'$N$', fontsize=14)
        ax.set_xlim(0, max(1, max_K) * 1.08)
        ax.set_ylim(0, max(1, max_count) * 1.10)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.tick_params(direction='in', top=True, right=True)
        
        for spine in ax.spines.values():
            spine.set_linewidth(1.1)
            
        ax.spines['bottom'].set_zorder(1)
        ax.grid(False)
        
    axes[0].set_ylabel(r'$S_N(q)$', fontsize=16)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.52, 0.015),
               ncol=3, fontsize=12, frameon=True, edgecolor='black', fancybox=False,
               framealpha=1, handlelength=3, columnspacing=2.8)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.87, bottom=0.30, wspace=0.12)
    
    return fig, axes


def main():
    problem, x0, eta, experiments = run_tau_experiments(
        tau_values=TAU_VALUES, d=D, seed=SEED, m_values=M_VALUES, q_values=Q_VALUES,
        kappa=KAPPA, M=COEFFICIENT_LIMIT, step_factor=STEP_FACTOR,
        tol=TOL, max_iter=MAX_ITER,
    )
    print(f"dimension={x0.size}, ...")
    print_results(experiments, Q_VALUES,
                  print_all_counts=PRINT_ALL_COUNTS,
                  print_truncation_diagnostics=PRINT_TRUNCATION_DIAGNOSTICS)
    plot_effective_counts(experiments, Q_VALUES)
    plt.show()
    return experiments            


if __name__ == '__main__':
    main()
