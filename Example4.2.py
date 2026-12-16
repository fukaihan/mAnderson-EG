import numpy as np
import matplotlib.pyplot as plt
import time
import os

# ============================================================
# Dimension-dependent initial stepsizes for Example 4.2
# ============================================================

STEP_SIZES = {
    500:   {"eta": 0.07,  "gamma": 0.03,   "eta0": 0.03},
    1000:  {"eta": 0.03,  "gamma": 0.02,   "eta0": 0.01},
    2000:  {"eta": 0.016, "gamma": 0.008,  "eta0": 0.007},
    5000:  {"eta": 0.004, "gamma": 0.002,  "eta0": 0.0009},
    8000:  {"eta": 0.003, "gamma": 0.001,  "eta0": 0.0009},
    10000: {"eta": 0.002, "gamma": 0.0009, "eta0": 0.0008},
}


def get_step_sizes(n):
    if n not in STEP_SIZES:
        supported = ", ".join(str(k) for k in sorted(STEP_SIZES))
        raise ValueError(
            f"No prescribed stepsizes for n={n}. "
            f"Supported dimensions are: {supported}."
        )
    cfg = STEP_SIZES[n]
    return cfg["eta"], cfg["gamma"], cfg["eta0"]


# ============================================================
# Example 4.2: variational inequality on Omega = {x : x >= e}
# ============================================================


def proj_omega(x):
    """Projection onto Omega = {x in R^n : x >= e}."""
    return np.maximum(x, 1.0)


class NCPProblem:

    def __init__(self, P0, U0, q, beta=0.01, x_star=None):
        self.P0 = P0
        self.U0 = U0
        self.q = q
        self.beta = float(beta)
        self.x_star = None if x_star is None else x_star.copy()

    def P_times(self, x):
        return self.P0.T @ (self.P0 @ x) + x

    def U_quad(self, x):
        U0x = self.U0 @ x
        return float(np.dot(U0x, U0x))

    def H(self, x):
        quad = self.U_quad(x)
        exp_term = np.exp(-min(quad, 700.0))

        # The first branch is used only when x >= 0 componentwise.
        beta_factor = self.beta if np.all(x >= 0.0) else 2.0 * self.beta
        scale = exp_term + beta_factor
        return scale * (self.P_times(x) + self.q)


def generate_ncp_problem(n, seed=1, beta=0.01):

    rng = np.random.default_rng(seed)

    while True:
        P0 = rng.standard_normal((n, n))
        U0 = rng.standard_normal((n, n))

        x_bar = 1.0 + np.maximum(0.0, rng.standard_normal(n))
        r = rng.random(n)

        # P x_bar = P0^T(P0 x_bar) + x_bar because P = P0^T P0 + I.
        p_xbar = P0.T @ (P0 @ x_bar) + x_bar

        q = -p_xbar.copy()
        boundary = x_bar == 1.0
        q[boundary] += r[boundary]

        if np.linalg.norm(q) > 0.0:
            break

    x0 = 1.0 + rng.random(n)

    problem = NCPProblem(P0=P0, U0=U0, q=q, beta=beta, x_star=x_bar)
    return problem, x0

def residual_norm(problem, x):
    Hx = problem.H(x)
    return np.linalg.norm(x - proj_omega(x - Hx))

def G_pg(problem, x, t):
    return proj_omega(x - t * problem.H(x))

def eg_linesearch(problem, z, gamma=0.03, rho=0.8, mu=0.5, max_line_search=100):

    if gamma <= 0.0:
        raise ValueError("gamma must be positive.")
    if not (0.0 < rho < 1.0):
        raise ValueError("rho must lie in (0, 1).")
    if not (0.0 < mu < 1.0):
        raise ValueError("mu must lie in (0, 1).")
    if max_line_search <= 0:
        raise ValueError("max_line_search must be positive.")

    t = float(gamma)
    Hz = problem.H(z)

    for ls in range(max_line_search):
        u = proj_omega(z - t * Hz)
        Hu = problem.H(u)
        xnext = proj_omega(z - t * Hu)

        lhs = t * np.dot(Hu - Hz, u - xnext)
        rhs = 0.5 * mu * (
            np.linalg.norm(z - u) ** 2 + np.linalg.norm(u - xnext) ** 2
        )

        if np.isfinite(lhs) and np.isfinite(rhs) and lhs <= rhs:
            return u, xnext, t, ls

        t *= rho

    raise RuntimeError(
        "EG line search failed to satisfy the acceptance condition "
        f"after {max_line_search} reductions. "
        f"Initial gamma={gamma:.3e}, final trial t={t:.3e}."
    )


# ============================================================
# EG method with line search
# ============================================================


def eg_line_search(
    problem,
    x0,
    gamma=0.03,
    rho=0.8,
    mu=0.5,
    tol=1e-8,
    max_iter=10_000,
):
    """Extra-gradient method with line search."""
    x = x0.copy()
    hist = []
    ls_total = 0

    for k in range(max_iter + 1):
        rk = residual_norm(problem, x)
        hist.append(rk)

        if rk < tol or k == max_iter:
            break

        _, xnext, _, ls = eg_linesearch(
            problem, x, gamma=gamma, rho=rho, mu=mu
        )
        ls_total += ls

        if not np.all(np.isfinite(xnext)):
            break

        x = xnext

    info = {"line_search_reductions": ls_total}
    return np.array(hist), info


# ============================================================
# EG-Anderson(1)
# ============================================================


def eg_anderson1(
    problem,
    x0,
    gamma=0.03,
    rho=0.8,
    mu=0.5,
    omega=30.0,
    M=5000.0,
    tau=0.6,
    tol=1e-8,
    max_iter=10_000,
):

    x = x0.copy()
    hist = []
    sigma = 1.0
    aa_steps = 0
    ls_total = 0

    for k in range(max_iter + 1):
        rk = residual_norm(problem, x)
        hist.append(rk)

        if rk < tol or k == max_iter:
            break

        y_half, y_next, _, ls = eg_linesearch(
            problem, x, gamma=gamma, rho=rho, mu=mu
        )
        ls_total += ls

        F = y_half - x
        F_tilde = y_next - x

        norm_F = np.linalg.norm(F)
        norm_F_tilde = np.linalg.norm(F_tilde)

        if norm_F_tilde < min(norm_F, omega * sigma ** (-tau)):
            d = F_tilde - F
            den = np.dot(d, d)
            if den > 1e-300:
                alpha = np.dot(F_tilde, d) / den
            else:
                alpha = M + 1.0
        else:
            alpha = M + 1.0

        if abs(alpha) <= M:
            xnext = alpha * x + (1.0 - alpha) * y_next
            sigma += 1.0
            aa_steps += 1
        else:
            xnext = y_next

        if not np.all(np.isfinite(xnext)):
            xnext = y_next

        x = xnext

    info = {"aa_steps": aa_steps, "line_search_reductions": ls_total}
    return np.array(hist), info


# ============================================================
# Wang(2026): Anderson-accelerated method with self-adaptive step size(AAEG)
# ============================================================


def aaeg(
    problem,
    x0,
    eta0=0.006,
    lam=20.0,
    xi=0.6,
    epsilon=0.9,
    N=5000.0,
    tol=1e-8,
    max_iter=10_000,
    max_step_updates=50,
    step_rtol=1e-12,
):

    if eta0 <= 0.0:
        raise ValueError("eta0 must be positive.")
    if lam < 0.0:
        raise ValueError("lam must be nonnegative.")
    if xi <= 0.5:
        raise ValueError("xi must be greater than 1/2.")
    if not (0.0 < epsilon < 1.0):
        raise ValueError("epsilon must lie in (0, 1).")
    if N <= 0.0:
        raise ValueError("N must be positive.")

    u = x0.copy()
    eta_prev = float(eta0)
    alpha_counter = 1.0

    hist = []
    accepted_count = 0
    rejected_count = 0
    eta_hist = []

    for k in range(max_iter + 1):
        Hu = problem.H(u)
        rk = np.linalg.norm(u - proj_omega(u - Hu))
        hist.append(rk)

        if rk < tol or k == max_iter:
            break

        eta = eta_prev
        updates_this_iteration = 0

        for _ in range(max_step_updates):
            v_half = proj_omega(u - eta * Hu)
            Hv_half = problem.H(v_half)
            v_next = proj_omega(u - eta * Hv_half)

            d_first = v_half - u
            d_second = v_half - v_next
            denominator = float(np.dot(Hv_half - Hu, d_second))

            if denominator <= 1e-300:
                break

            numerator = epsilon * (
                float(np.dot(d_first, d_first))
                + float(np.dot(d_second, d_second))
            )
            eta_candidate = numerator / (2.0 * denominator)

            if not np.isfinite(eta_candidate) or eta_candidate <= 0.0:
                break

            eta_new = min(eta_prev, eta_candidate)

            if eta_new >= eta * (1.0 - step_rtol):
                break

            eta = eta_new
            updates_this_iteration += 1
        else:

            v_half = proj_omega(u - eta * Hu)
            Hv_half = problem.H(v_half)
            v_next = proj_omega(u - eta * Hv_half)

        eta_prev = eta
        eta_hist.append(eta)

        F = v_half - u
        F_tilde = v_next - u

        norm_F = np.linalg.norm(F)
        norm_F_tilde = np.linalg.norm(F_tilde)
        threshold = lam * alpha_counter ** (-xi)

        use_candidate = norm_F_tilde < min(norm_F, threshold)

        if use_candidate:
            difference = F_tilde - F
            denominator_tau = float(np.dot(difference, difference))

            if denominator_tau > 1e-300:
                tau_k = float(
                    np.dot(F_tilde, difference) / denominator_tau
                )
            else:
                tau_k = N + 1.0
        else:
            tau_k = N + 1.0

        if np.isfinite(tau_k) and abs(tau_k) <= N:
            u_next = tau_k * u + (1.0 - tau_k) * v_next

            if np.all(np.isfinite(u_next)):
                u = u_next
                alpha_counter += 1.0
                accepted_count += 1
            else:
                u = v_next
                rejected_count += 1
        else:
            u = v_next
            rejected_count += 1

    info = {
        "accepted_count": accepted_count,
        "rejected_count": rejected_count,
        "final_eta": eta_prev,
    }

    return np.array(hist), info


# ============================================================
# Anderson(m)-EG with line search
# ============================================================


def solve_anderson_alpha(F_cols):
    """
    Solve Anderson coefficients directly in the constrained form:

        min || F_k + sum_{j=0}^{m_k-1} alpha_j (F_{k-m_k+j} - F_k) ||^2,

    then recover : alpha_{m_k} = 1 - sum_{j=0}^{m_k-1} alpha_j.

    F_cols: [F_{k-m_k}, F_{k-m_k+1}, ..., F_k].
    """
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


def solve_anderson_alpha1_explicit(F_old, F_new, eps=1e-300):

    d = F_old - F_new
    den = np.dot(d, d)

    if den <= eps:
        return np.array([0.0, 1.0])

    alpha0 = -np.dot(F_new, d) / den
    alpha = np.array([alpha0, 1.0 - alpha0], dtype=float)

    if not np.all(np.isfinite(alpha)):
        alpha = np.array([0.0, 1.0], dtype=float)

    return alpha


def anderson_m(
    problem,
    x0,
    gamma=0.03,
    m=1,
    tol=1e-8,
    max_iter=10_000,
):
    """
        x_{k+1} = sum_{j=0}^{m_k} alpha_j G(x_{k-m_k+j}).
    """
    x = x0.copy()
    hist = []

    G_hist = []
    F_hist = []

    for k in range(max_iter + 1):
        rk = residual_norm(problem, x)
        hist.append(rk)

        if rk < tol or k == max_iter:
            break

        gx = G_pg(problem, x, gamma)
        fx = gx - x

        G_hist.append(gx.copy())
        F_hist.append(fx.copy())

        m_k = min(m, k)
        start = k - m_k

        G_cols = np.column_stack(G_hist[start:k + 1])

        if m_k == 0:
            alpha = np.ones(1)
        elif m_k == 1:
            alpha = solve_anderson_alpha1_explicit(F_hist[start], F_hist[k])
        else:
            F_cols = np.column_stack(F_hist[start:k + 1])
            alpha = solve_anderson_alpha(F_cols)

        if alpha.size == m_k + 1 and np.all(np.isfinite(alpha)):
            x_next = G_cols @ alpha
        else:
            x_next = gx

        if not np.all(np.isfinite(x_next)):
            x_next = gx

        x = x_next

    return np.array(hist)


def manderson_eg(
    problem,
    x0,
    gamma=0.03,
    m=1,
    rho=0.8,
    mu=0.5,
    M=1.0e4,
    omega=200.0,
    tau=1.1,
    tol=1e-8,
    max_iter=5000,
):
    """
    Step 1:
        F_gamma(x_k) = G_gamma(x_k) - x_k.

    Step 2:
        Compute Anderson(m) and set

            z_k^AA = sum_{j=0}^{m_k} alpha_j G_gamma(x_{k-m_k+j}).

    Step 3:
        If ||alpha||_1 <= M and z_k^AA is valid, set

            lambda_k = min{1, omega sigma_k^{-tau} / ||z_k^AA-x_k||},
            z_k = x_k + lambda_k (z_k^AA - x_k).

        Otherwise set z_k = x_k.

    Step 4:
        Perform an EG line-search correction from z_k.
    """
    x = x0.copy()
    hist = []

    sigma = 1.0
    full_count = 0
    damped_count = 0
    rejected_count = 0
    coef_bad_count = 0
    zero_count = 0
    ls_total = 0

    Gg_hist = []
    Fg_hist = []
    lambda_hist = []

    for k in range(max_iter + 1):
        rk = residual_norm(problem, x)
        hist.append(rk)

        if rk < tol or k == max_iter:
            break

        # Step 1: compute F_gamma(x_k).
        gx_gamma = G_pg(problem, x, gamma)
        F_gamma = gx_gamma - x

        Gg_hist.append(gx_gamma.copy())
        Fg_hist.append(F_gamma.copy())

        # Step 2: Anderson(m) in direct constrained-coefficient form.
        m_k = min(m, k)
        start = k - m_k

        G_cols = np.column_stack(Gg_hist[start:k + 1])

        if m_k == 0:
            alpha = np.ones(1)
        elif m_k == 1:
            alpha = solve_anderson_alpha1_explicit(Fg_hist[start], Fg_hist[k])
        else:
            F_cols = np.column_stack(Fg_hist[start:k + 1])
            alpha = solve_anderson_alpha(F_cols)

        finite_coefficients = (
            alpha.size == m_k + 1
            and np.all(np.isfinite(alpha))
        )

        if finite_coefficients:
            z_aa = G_cols @ alpha
        else:
            alpha = np.zeros(m_k + 1, dtype=float)
            alpha[-1] = 1.0
            z_aa = gx_gamma
            coef_bad_count += 1

        alpha_l1 = np.sum(np.abs(alpha))

        if alpha_l1 > M:
            coef_bad_count += 1

        # Step 3: damped Anderson predictor with coefficient bound.
        finite_predictor = (
            finite_coefficients
            and np.all(np.isfinite(alpha))
            and np.all(np.isfinite(z_aa))
        )

        if finite_predictor and alpha_l1 <= M:
            s = z_aa - x
            s_norm = np.linalg.norm(s)

            if s_norm <= 1e-300:
                z = x
                lambda_k = 0.0
                zero_count += 1
            else:
                threshold = omega * sigma ** (-tau)
                lambda_k = min(1.0, threshold / s_norm)
                z = x + lambda_k * s

                sigma += 1.0

                if lambda_k >= 1.0 - 1e-14:
                    full_count += 1
                else:
                    damped_count += 1
        else:
            z = x
            lambda_k = 0.0
            rejected_count += 1

        lambda_hist.append(lambda_k)

        # Step 4: EG correction with line search from z.
        _, xnext, _, ls = eg_linesearch(
            problem, z, gamma=gamma, rho=rho, mu=mu
        )
        ls_total += ls

        if not np.all(np.isfinite(xnext)):
            _, xnext, _, ls2 = eg_linesearch(
                problem, x, gamma=gamma, rho=rho, mu=mu
            )
            ls_total += ls2
            rejected_count += 1

        x = xnext

    info = {
        "full_count": full_count,
        "damped_count": damped_count,
        "rejected_count": rejected_count,
        "coef_bad_count": coef_bad_count,
        "zero_count": zero_count,
        "line_search_reductions": ls_total,
        "mean_lambda": float(np.mean(lambda_hist)) if lambda_hist else 0.0,
        "min_lambda": float(np.min(lambda_hist)) if lambda_hist else 0.0,
        "max_lambda": float(np.max(lambda_hist)) if lambda_hist else 0.0,
    }

    return np.array(hist), info




# ============================================================
# Peng et al. (2026), Algorithm 1
# ============================================================


def peng_alg1(
    problem,
    x0,
    mu=0.5,
    theta=None,
    tau=1.0,
    gamma=1.0,
    lambda1=1.0,
    tol=1e-8,
    max_iter=10_000,
):

    if theta is None:
        theta = 0.99 * (1.0 - mu) / 2.0
    if not (0.0 < mu < 1.0 and 0.0 <= theta < (1.0 - mu) / 2.0):
        raise ValueError("Require 0 < mu < 1 and 0 <= theta < (1-mu)/2.")
    if not (tau > 0.0 and gamma > 0.0 and lambda1 > 0.0):
        raise ValueError("tau, gamma and lambda1 must be positive.")

    x_prev = np.array(x0, dtype=float, copy=True)
    x = x_prev.copy()
    lam = float(lambda1)
    hist = []
    stepsize_reductions = 0
    halfspace_projections = 0

    for k in range(max_iter + 1):
        rk = residual_norm(problem, x)
        if not np.isfinite(rk):
            raise FloatingPointError("Peng Alg1 produced a non-finite residual.")
        hist.append(rk)
        if rk < tol or k == max_iter:
            break

        # Paper index n starts at 1; inertia is used for odd n only.
        n = k + 1
        w = x + theta * (x - x_prev) if n % 2 == 1 else x.copy()
        Fw = problem.H(w)
        y = proj_omega(w - tau * lam * Fw)
        Fy = problem.H(y)
        delta = w - y
        Fdiff = Fw - Fy

        # Compute lambda_{n+1}, but use lambda_n throughout this update.
        Fdiff_norm = np.linalg.norm(Fdiff)
        lam_next = lam
        if Fdiff_norm > 0.0:
            lam_next = min(mu * np.linalg.norm(delta) / Fdiff_norm, lam)
        if lam_next < lam:
            stepsize_reductions += 1

        d = delta - tau * lam * Fdiff
        d_sq = float(np.dot(d, d))
        rho_n = ((1.0 + mu * tau) * float(np.dot(delta, delta)) / d_sq
                 if d_sq > 0.0 else 0.0)
        z = w - gamma * lam * rho_n * Fy

        # H_n = {v : <normal, v-y> <= 0}; zero normal means H_n = R^n.
        normal = w - tau * lam * Fw - y
        normal_sq = float(np.dot(normal, normal))
        violation = float(np.dot(normal, z - y))
        if normal_sq > 0.0 and violation > 0.0:
            x_next = z - (violation / normal_sq) * normal
            halfspace_projections += 1
        else:
            x_next = z

        if not np.all(np.isfinite(x_next)):
            raise FloatingPointError("Peng Alg1 produced a non-finite iterate.")
        x_prev, x = x, x_next
        lam = lam_next

    info = {
        "stepsize_reductions": stepsize_reductions,
        "halfspace_projections": halfspace_projections,
        "final_lambda": lam,
    }
    return np.array(hist), info


# ============================================================
# Xie et al. (2021), Algorithm 3
# ============================================================


def xie_alg3(
    problem, x0, gamma=2.4, beta=0.6, ell=0.5, mu=0.9,
    alpha=0.5, eta_scale=1e-8, tol=1e-8, max_iter=10_000,
):
    """Algorithm 3 with its Armijo rule (8) and inertia rule (58).

    x_0=x_1=x0; xi_n=1/(n+1)**1.1; f(z)=z/20.
    eta_n=eta_scale/(n+1). In the single experiment, gamma=0.1.
    Use the common natural residual ||x - P_Omega(x - F(x)) ||.
    """
    if gamma <= 0 or not (0 < beta < 1 and 0 < ell < 1 and 0 < mu < 1):
        raise ValueError("Require gamma>0 and beta, ell, mu in (0,1).")
    if alpha < 0 or not 0 < eta_scale <= 1:
        raise ValueError("Require alpha>=0 and 0<eta_scale<=1.")

    x_prev = np.array(x0, dtype=float, copy=True)
    x = x_prev.copy()
    hist = []
    ls_total = 0
    status = "max_iter"
    last_tau = float(gamma)

    for k in range(max_iter + 1):
        rk = residual_norm(problem, x)
        if not np.isfinite(rk):
            raise FloatingPointError("Xie Alg3: non-finite residual.")
        hist.append(rk)

        if rk < tol:
            status = "converged"
            break
        if k == max_iter:
            break

        n = k + 1
        xi_n = 1.0 / (n + 1.0) ** 1.1
        diff = x - x_prev
        diff_norm = np.linalg.norm(diff)
        alpha_n = min(alpha, xi_n / diff_norm) if diff_norm > 0 else alpha
        w = x + alpha_n * diff

        Fw = problem.H(w)
        tau = float(gamma)

        for reductions in range(200):
            y = proj_omega(w - tau * Fw)
            Fy = problem.H(y)
            z = proj_omega(w - beta * tau * Fy)

            lhs = tau * float(np.dot(Fw - Fy, z - y))
            rhs = mu * np.linalg.norm(w - y) * np.linalg.norm(z - y)

            if not (np.isfinite(lhs) and np.isfinite(rhs)):
                raise FloatingPointError("Xie Alg3: non-finite line search.")
            if lhs <= rhs:
                break
            tau *= ell
        else:
            raise RuntimeError("Xie Alg3 line search exceeded 200 trials.")

        ls_total += reductions
        last_tau = tau

        if np.array_equal(w, y) or not np.any(Fy):
            hist.append(residual_norm(problem, y))
            status = "paper_stop"
            break

        eta_n = eta_scale / (n + 1.0)
        x_next = eta_n * (z / 20.0) + (1.0 - eta_n) * z

        if not np.all(np.isfinite(x_next)):
            raise FloatingPointError("Xie Alg3: non-finite iterate.")

        x_prev, x = x, x_next

    return np.array(hist), {
        "line_search_reductions": ls_total,
        "final_tau": last_tau,
        "status": status,
    }

# ============================================================
# Run experiments
# ============================================================


def run_one_dimension(
    n,
    m=1,
    seed=121,
    gamma=None,
    rho=0.8,
    mu=0.5,
    tol=1e-8,
    max_iter=10_000,
):
    """Compare the six methods for Example 4.2 at the requested depth m"""

    eta_default, gamma_default, eta0 = get_step_sizes(n)
    if gamma is None:
        gamma = eta_default

    # The single experiment is fixed to mAnderson-EG(1).
    m = 1

    problem, x0 = generate_ncp_problem(n, seed=seed, beta=0.01)

    print(f"n = {n}, m = {m}, seed = {seed}")
    print(
        f"eta = {gamma}, gamma = {gamma_default}, eta0 = {eta0}, "
        f"rho = {rho}, mu = {mu}"
    )
    print("Xie initial line-search step = 0.1")

    if problem.x_star is not None:
        print(f"known-solution residual = {residual_norm(problem, problem.x_star):.3e}")

    # 1. EG
    start = time.process_time()
    hist_eg, info_eg = eg_line_search(
        problem,
        x0,
        gamma=gamma,
        rho=rho,
        mu=mu,
        tol=tol,
        max_iter=max_iter,
    )
    cpu_eg = time.process_time() - start

    # 2. EG-Anderson(1)
    start = time.process_time()
    hist_eg_aa, info_eg_aa = eg_anderson1(
        problem,
        x0,
        gamma=gamma_default,
        rho=0.8,
        mu=0.5,
        omega=30.0,
        M=5000.0,
        tau=0.6,
        tol=tol,
        max_iter=max_iter,
    )
    cpu_eg_aa = time.process_time() - start

    # 3. AA-EG
    start = time.process_time()
    hist_aa_eg, info_aa_eg = aaeg(
        problem,
        x0,
        eta0=eta0,
        lam=0.5,
        xi=0.6,
        epsilon=0.9,
        N=5000.0,
        tol=tol,
        max_iter=max_iter,
    )
    cpu_aa_eg = time.process_time() - start

    # 4. mAnderson-EG(m)
    start = time.process_time()
    hist_ameg, info_ameg = manderson_eg(
        problem,
        x0,
        gamma=gamma,
        m=1,
        rho=rho,
        mu=mu,
        M=5000,
        omega=400.0,
        tau=1.1,
        tol=tol,
        max_iter=max_iter,
    )
    cpu_ameg = time.process_time() - start

    # 5. Peng et al. (2026), Algorithm 1
    start = time.process_time()
    hist_peng, info_peng = peng_alg1(
        problem,
        x0,
        mu=0.5,
        theta=None,
        tau=1.0,
        gamma=1.0,
        lambda1=1,
        tol=tol,
        max_iter=max_iter,
    )
    cpu_peng = time.process_time() - start

    # 6. Xie et al. (2021), Algorithm 3
    start = time.process_time()
    hist_xie, info_xie = xie_alg3(
        problem,
        x0,
        gamma=0.1,
        beta=0.6,
        ell=0.5,
        mu=0.9,
        alpha=0.5,
        eta_scale=1e-8,
        tol=tol,
        max_iter=max_iter,
    )
    cpu_xie = time.process_time() - start

    print(
        f"EG:              iter = {len(hist_eg) - 1}, "
        f"line-search reductions = {info_eg['line_search_reductions']}, "
        f"final residual = {hist_eg[-1]:.3e}, "
        f"CPU time = {cpu_eg:.4f} s"
    )

    print(
        f"EG-Anderson(1):  iter = {len(hist_eg_aa) - 1}, "
        f"AA steps = {info_eg_aa['aa_steps']}, "
        f"line-search reductions = {info_eg_aa['line_search_reductions']}, "
        f"final residual = {hist_eg_aa[-1]:.3e}, "
        f"CPU time = {cpu_eg_aa:.4f} s"
    )

    print(
        f"AA-EG:           iter = {len(hist_aa_eg) - 1}, "
        f"final residual = {hist_aa_eg[-1]:.3e}, "
        f"accepted = {info_aa_eg['accepted_count']}, "
        f"rejected = {info_aa_eg['rejected_count']}, "
        f"final eta = {info_aa_eg['final_eta']:.3e}, "
        f"CPU time = {cpu_aa_eg:.4f} s"
    )

    print(
        f"mAnderson-EG(m): iter = {len(hist_ameg) - 1}, "
        f"final residual = {hist_ameg[-1]:.3e}, "
        f"full = {info_ameg['full_count']}, "
        f"damped = {info_ameg['damped_count']}, "
        f"rejected = {info_ameg['rejected_count']}, "
        f"coef_bad = {info_ameg['coef_bad_count']}, "
        f"mean_lambda = {info_ameg['mean_lambda']:.2e}, "
        f"line-search reductions = {info_ameg['line_search_reductions']}, "
        f"CPU time = {cpu_ameg:.4f} s"
    )

    print(
        f"Peng Alg1:       iter = {len(hist_peng) - 1}, "
        f"final residual = {hist_peng[-1]:.3e}, "
        f"stepsize reductions = {info_peng['stepsize_reductions']}, "
        f"halfspace projections = {info_peng['halfspace_projections']}, "
        f"final lambda = {info_peng['final_lambda']:.3e}, "
        f"CPU time = {cpu_peng:.4f} s"
    )

    print(
        f"Xie Alg3:        iter = {len(hist_xie) - 1}, "
        f"final residual = {hist_xie[-1]:.3e}, "
        f"line-search reductions = {info_xie['line_search_reductions']}, "
        f"final tau = {info_xie['final_tau']:.3e}, "
        f"status = {info_xie['status']}, "
        f"CPU time = {cpu_xie:.4f} s"
    )

    return hist_eg, hist_eg_aa, hist_aa_eg, hist_ameg, hist_peng, hist_xie

def plot_single_experiment(
    n=5000,
    m=1,
    seed=20260301,
    gamma=None,
    rho=0.8,
    mu=0.5,
    tol=1e-8,
    max_iter=10_000,
):
    """Plot the six algorithms required for the single experiment."""
    
    hist_eg, hist_eg_aa, hist_aa_eg, hist_ameg, hist_peng, hist_xie = run_one_dimension(
        n=n,
        m=1,
        seed=seed,
        gamma=gamma,
        rho=rho,
        mu=mu,
        tol=tol,
        max_iter=max_iter,
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.semilogy(hist_eg,    linewidth=2, linestyle="--", label="EG", color='#B3D46B')
    ax.semilogy(hist_eg_aa, linewidth=2, linestyle="-.", label="EG-Anderson(1)", color='#80B1D2')
    ax.semilogy(hist_aa_eg, linewidth=3, linestyle=":",  label="Wang Alg3.1", color='#FAAF7F')
    ax.semilogy(hist_ameg,  linewidth=2, linestyle="-",  label="mAnderson-EG(1)", color='#F18072')
    ax.semilogy(hist_peng,  linewidth=2, linestyle=(0, (5, 2)), label="Peng Alg1", color='#9B79B6')
    ax.semilogy(hist_xie,   linewidth=2, linestyle=(0, (3, 1, 1, 1)), label="Xie Alg3", color='#1B9E77')

    all_hists = [hist_eg, hist_eg_aa, hist_aa_eg, hist_ameg, hist_peng, hist_xie]

    ax.set_xlim(0, None)
    positive_values = np.concatenate([h[h > 0] for h in all_hists if np.any(h > 0)])
    y_top = 10 ** np.ceil(np.log10(max(np.max(positive_values), 1e-8)))
    ax.set_ylim(1e-8, y_top)

    ax.tick_params(axis='both', which='major', direction='in', width=2, length=7)
    ax.set_xlabel("Iteration (k)", fontsize=12)
    ax.set_ylabel(r"$\|r(x_k)\|$", fontsize=12)
    ax.tick_params(axis='both', labelsize=12)
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    ax.grid(False)

    leg = ax.legend(
        fontsize=12,
        ncol=1,
        edgecolor='black',
        fancybox=False,
        framealpha=1,
        loc='best',
    )
    leg.get_frame().set_linewidth(2)

    plt.tight_layout()

    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),"figs")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"Example4.2-n={n}.eps")
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.show()


def run_multi_m_dimension(
    n,
    m_values,
    seed,
    gamma=None,
    rho=0.8,
    mu=0.5,
    tol=1e-8,
    max_iter=10_000,
):

    eta_default, gamma_default, eta0 = get_step_sizes(n)
    if gamma is None:
        gamma = eta_default

    problem, x0 = generate_ncp_problem(n, seed=seed, beta=0.01)

    print(f"n = {n}, m_values = {m_values}, seed = {seed}")
    print(
        f"eta = {gamma}, gamma = {gamma_default}, eta0 = {eta0}, "
        f"rho = {rho}, mu = {mu}"
    )
    print(f"initial residual = {residual_norm(problem, x0):.3e}")
    if problem.x_star is not None:
        print(f"known-solution residual = {residual_norm(problem, problem.x_star):.3e}")

    # start = time.process_time()
    # hist_eg_aa, info_eg_aa = eg_anderson1(
    #     problem,
    #     x0,
    #     gamma=gamma_default,
    #     rho=rho,
    #     mu=mu,
    #     omega=30.0,
    #     M=5000.0,
    #     tau=0.6,
    #     tol=tol,
    #     max_iter=max_iter,
    # )
    # cpu_eg_aa = time.process_time() - start

    # print(
    #     f"EG-Anderson(1): iter = {len(hist_eg_aa) - 1}, "
    #     f"AA steps = {info_eg_aa['aa_steps']}, "
    #     f"line-search reductions = {info_eg_aa['line_search_reductions']}, "
    #     f"final residual = {hist_eg_aa[-1]:.3e}, "
    #     f"CPU time = {cpu_eg_aa:.4f} s"
    # )

    anderson_hists = {}
    ameg_hists = {}
    ameg_infos = {}

    for m in m_values:
        start = time.process_time()
        hist_anderson = anderson_m(
            problem,
            x0,
            gamma=gamma,
            m=m,
            tol=tol,
            max_iter=max_iter,
        )
        cpu_anderson = time.process_time() - start

        start = time.process_time()
        hist_ameg, info_ameg = manderson_eg(
            problem,
            x0,
            gamma=gamma,
            m=m,
            rho=rho,
            mu=mu,
            M=5000,
            omega=400.0,
            tau=1.1,
            tol=tol,
            max_iter=max_iter,
        )
        cpu_ameg = time.process_time() - start

        anderson_hists[m] = hist_anderson
        ameg_hists[m] = hist_ameg
        ameg_infos[m] = info_ameg

        print(
            f"Anderson({m}):    iter = {len(hist_anderson) - 1}, "
            f"final residual = {hist_anderson[-1]:.3e}, "
            f"CPU time = {cpu_anderson:.4f} s"
        )

        print(
            f"Anderson-mEG({m}): iter = {len(hist_ameg) - 1}, "
            f"final residual = {hist_ameg[-1]:.3e}, "
            f"full = {info_ameg['full_count']}, "
            f"damped = {info_ameg['damped_count']}, "
            f"rejected = {info_ameg['rejected_count']}, "
            f"coef_bad = {info_ameg['coef_bad_count']}, "
            f"mean_lambda = {info_ameg['mean_lambda']:.2e}, "
            f"line-search reductions = {info_ameg['line_search_reductions']}, "
            f"CPU time = {cpu_ameg:.4f} s"
        )

    return anderson_hists, ameg_hists, ameg_infos



def plot_multi_m_experiment(
    n=5000,
    m_values=(1, 2, 3, 10),
    seed=20260301,
    gamma=None,
    rho=0.8,
    mu=0.5,
    tol=1e-8,
    max_iter=10_000,
):

    anderson_hists, ameg_hists, _ = run_multi_m_dimension(
        n=n,
        m_values=m_values,
        seed=seed,
        gamma=gamma,
        rho=rho,
        mu=mu,
        tol=tol,
        max_iter=max_iter,
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    colors = plt.cm.tab10.colors      

    m_color = {m: colors[i % len(colors)] for i, m in enumerate(m_values)}


    # ax.semilogy(
    #     hist_eg_aa,
    #     linewidth=2,
    #     linestyle="-.",
    #     color=eg_color,
    #     label="EG-Anderson(1)",
    # )


    all_hists = []


    for m in m_values:
        hist = anderson_hists[m]
        ax.semilogy(
            hist,
            linewidth=2,
            linestyle="--",
            color=m_color[m],
            label=f"Anderson({m})",
        )
        all_hists.append(hist)


    for m in m_values:
        hist = ameg_hists[m]
        ax.semilogy(
            hist,
            linewidth=2,
            linestyle="-",
            color=m_color[m],
            label=f"mAnderson-EG({m})",
        )
        all_hists.append(hist)

    ax.set_xlim(0, None)

    positive_values = np.concatenate([h[h > 0] for h in all_hists if np.any(h > 0)])
    y_top = 10 ** np.ceil(np.log10(max(np.max(positive_values), 1e-8)))
    ax.set_ylim(1e-8, y_top)


    ax.tick_params(axis='both', which='major', direction='in', width=2, length=7)
    ax.set_xlabel("Iteration (k)", fontsize=12)
    ax.set_ylabel(r"$\|r(x_k)\|$", fontsize=12)
    ax.tick_params(axis='both', labelsize=12)
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    ax.grid(False)

    leg = ax.legend(
        fontsize=12,
        ncol=1,
        edgecolor='black',
        fancybox=False,
        framealpha=1,
        loc='best',
    )
    leg.get_frame().set_linewidth(2)

    plt.tight_layout()

    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),"figs")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"Example4.2-multi-n={n}.eps")
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.show()


if __name__ == "__main__":

    figure_type = "single"

    if figure_type == "single":
        plot_single_experiment(
            n=1000,
            m=1,
            seed=256,
            rho=0.8,
            mu=0.5,
        )
    elif figure_type == "multi":
        plot_multi_m_experiment(
            n=500,
            m_values=(1, 2, 3, 10),
            seed=256,
            rho=0.8,
            mu=0.5,
        )
    else:
        raise ValueError("figure_type must be 'single' or 'multi'.")
