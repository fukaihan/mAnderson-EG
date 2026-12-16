import numpy as np
import matplotlib.pyplot as plt
import time
import os

# ============================================================
# Quadratic fractional programming problem
# ============================================================

def proj_box(x, low=2.0, high=10.0):
    return np.clip(x, low, high)

class FractionalProblem:
    """
    f(x) = (x^T Q x + a^T x + a0) / (b^T x + b0)
    Omega  = {x in R^n : 2 <= x_i <= 10}
    The operator is defined on all of R^n by
        F(x) = ((b^T x+b0)(2Qx+a)-b(x^T Qx+a^T x+a0)) / (b^T x+b0)^2
    when b^T x+b0 != 0, and F(x)=0 otherwise.
    On Omega, F(x)=grad f(x). It is continuous at every point of Omega,
    although this extension need not be continuous on all of R^n.
    """

    def __init__(self, Q0, a, b, a0, b0):
        self.Q0 = Q0
        self.a = a
        self.b = b
        self.a0 = float(a0)
        self.b0 = float(b0)

    def Q_times(self, x):
        return self.Q0.T @ (self.Q0 @ x) + x

    def H(self, x):
        """Evaluate the globally defined operator F from the paper."""
        Qx = self.Q_times(x)
        denom = float(np.dot(self.b, x) + self.b0)
        numer = float(np.dot(x, Qx) + np.dot(self.a, x) + self.a0)

        # Match the piecewise definition exactly: only the zero-denominator
        # hyperplane uses the zero-vector branch; nonzero values are not clipped.
        if denom == 0.0:
            return np.zeros_like(x, dtype=float)

        return (denom * (2.0 * Qx + self.a) - self.b * numer) / (denom ** 2)

def generate_fractional_problem(n, seed=1):
    """
        Q = Q0^T Q0 + I,
        a = l + c,
        b = l + d,
        a0 = 1 + c0,
        b0 = 1 + d0,
    where Q0, c, d, c0, d0 are randomly generated from Uniform(-1, 1).
    """
    rng = np.random.default_rng(seed)

    Q0 = rng.uniform(-1.0, 1.0, size=(n, n))

    ones = np.ones(n)
    c = rng.uniform(-1.0, 1.0, size=n)
    d = rng.uniform(-1.0, 1.0, size=n)
    c0 = rng.uniform(-1.0, 1.0)
    d0 = rng.uniform(-1.0, 1.0)

    a = ones + c
    b = ones + d
    a0 = 1.0 + c0
    b0 = 1.0 + d0

    problem = FractionalProblem(Q0=Q0, a=a, b=b, a0=a0, b0=b0)
    x0 = rng.uniform(2.0, 10.0, size=n)

    return problem, x0

def residual_norm(problem, x):
    Hx = problem.H(x)
    return np.linalg.norm(x - proj_box(x - Hx))

def G_pg(problem, x, t):
    """the fixed-point map G_t(x)=P_Omega(x-tH(x))."""
    return proj_box(x - t * problem.H(x))

def eg_linesearch(problem, z, gamma=0.6, rho=0.8, mu=0.5):
    t = gamma
    ls = 0
    Hz = problem.H(z)

    while True:
        u = proj_box(z - t * Hz)
        Hu = problem.H(u)
        xnext = proj_box(z - t * Hu)

        lhs = t * np.dot(Hu - Hz, u - xnext)
        rhs = 0.5 * mu * (
            np.linalg.norm(z - u) ** 2
            + np.linalg.norm(u - xnext) ** 2
        )

        if not (np.isfinite(lhs) and np.isfinite(rhs)):
            raise FloatingPointError(
                "Line search produced non-finite lhs or rhs."
            )

        if lhs <= rhs:
            return u, xnext, t, ls

        t *= rho
        ls += 1


# ============================================================
# EG method with line search
# ============================================================

def eg_line_search(
    problem,
    x0,
    gamma=0.6,
    rho=0.8,
    mu=0.5,
    tol=1e-8,
    max_iter=10_000,
):

    x = x0.copy()
    hist = []
    ls_total = 0

    for k in range(max_iter + 1):
        rk = residual_norm(problem, x)
        hist.append(rk)

        if rk < tol or k == max_iter:
            break

        _, xnext, _, ls = eg_linesearch(
            problem,
            x, 
            gamma = gamma, 
            rho = rho, 
            mu = mu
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
    gamma=0.6,
    rho=0.8,
    mu=0.5,
    omega=30.0,
    M=5000.0,
    tau=0.6,
    tol=1e-8,
    max_iter=10_000,
):
    """EG-Anderson(1) with line search."""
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
            problem, 
            x, 
            gamma = gamma, 
            rho = rho, 
            mu = mu
        )
        ls_total += ls

        F = y_half - x
        F_tilde = y_next - x

        norm_F = np.linalg.norm(F)
        norm_F_tilde = np.linalg.norm(F_tilde)

        use_candidate = norm_F_tilde < min(norm_F, omega * sigma ** (-tau))

        if use_candidate:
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
    eta0=1.6,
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
        rk = np.linalg.norm(u - proj_box(u - Hu))
        hist.append(rk)

        if rk < tol or k == max_iter:
            break

        eta = eta_prev
        updates_this_iteration = 0

        for _ in range(max_step_updates):
            v_half = proj_box(u - eta * Hu)
            Hv_half = problem.H(v_half)
            v_next = proj_box(u - eta * Hv_half)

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
            v_half = proj_box(u - eta * Hu)
            Hv_half = problem.H(v_half)
            v_next = proj_box(u - eta * Hv_half)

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
# mAnderson-EG(m)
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
    gamma=0.6,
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
    gamma=0.6,
    m=1,
    rho=0.8,
    mu=0.5,
    M=5000.0,
    omega=150.0,
    tau=1.1,
    tol=1e-8,
    max_iter=10_000,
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

                sigma+= 1.0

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
        _, x_next, _, ls = eg_linesearch(
            problem, z, gamma=gamma, rho=rho, mu=mu
        )
        ls_total += ls

        if not np.all(np.isfinite(x_next)):
            _, x_next, _, ls2 = eg_linesearch(
                problem, x, gamma=gamma, rho=rho, mu=mu
            )
            ls_total += ls2
            rejected_count += 1

        x = x_next

    info = {
        "full_count": full_count,
        "damped_count": damped_count,
        "rejected_count": rejected_count,
        "coef_bad_count": coef_bad_count,
        "zero_count": zero_count,
        "line_search_reductions": ls_total,
        "mean_lambda": float(np.mean(lambda_hist)) if lambda_hist else 0.0,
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
    tau=5.0,
    gamma=1.5,
    lambda1=0.005,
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
        y = proj_box(w - tau * lam * Fw)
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
    problem, 
    x0, 
    gamma=2.4, 
    beta=0.6, 
    ell=0.5, 
    mu=0.9,
    alpha=0.5, 
    eta_scale=1e-8, 
    tol=1e-8, 
    max_iter=10_000,
):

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
            y = proj_box(w - tau * Fw)
            Fy = problem.H(y)
            z = proj_box(w - beta * tau * Fy)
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
        "line_search_reductions": ls_total, "final_tau": last_tau,
        "status": status,
    }


# ============================================================
# Run experiments
# ============================================================


def run_one_dimension(
    n,
    m,
    seed,
    gamma=0.6,
    rho=0.8,
    mu=0.5,
    tol=1e-8,
    max_iter=10_000,
):
    """Run one parameter setting and compare six algorithms."""
    problem, x0 = generate_fractional_problem(n, seed=seed)

    print(f"n = {n}, m = {m}, seed = {seed}")
    print(f"gamma = {gamma}, rho = {rho}, mu = {mu}")

    start = time.process_time()
    hist_eg_aa, info_eg_aa = eg_anderson1(
        problem,
        x0,
        gamma=0.6,
        rho=rho,
        mu=mu,
        omega=30.0,
        M=5000.0,
        tau=0.6,
        tol=tol,
        max_iter=max_iter,
    )
    cpu_eg_aa = time.process_time() - start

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
    cpu_aa_eg = time.process_time() - start

    start = time.process_time()
    hist_aaeg, info_aaeg = aaeg(
        problem,
        x0,
        eta0=0.6,
        lam=0.5,
        xi=0.6,
        epsilon=0.9,
        N=5000.0,
        tol=tol,
        max_iter=max_iter,
    )
    cpu_aaeg = time.process_time() - start

    start = time.process_time()
    hist_peng, info_peng = peng_alg1(
        problem,
        x0,
        mu=0.5,
        theta=0.99 * (1.0 - 0.5) / 2.0,
        tau=1.0,
        gamma=1.0,
        lambda1=1,
        tol=tol,
        max_iter=max_iter,
    )
    cpu_peng = time.process_time() - start

    print(
        f"EG-Anderson(1): iter = {len(hist_eg_aa) - 1}, "
        f"AA steps = {info_eg_aa['aa_steps']}, "
        f"line-search reductions = {info_eg_aa['line_search_reductions']}, "
        f"final residual = {hist_eg_aa[-1]:.3e}, "
        f"CPU time = {cpu_eg_aa:.4f} s"
    )

    print(
        f"EG method:      iter = {len(hist_eg) - 1}, "
        f"line-search reductions = {info_eg['line_search_reductions']}, "
        f"final residual = {hist_eg[-1]:.3e}, "
        f"CPU time = {cpu_eg:.4f} s"
    )

    print(
        f"mAnderson-EG({m}): iter = {len(hist_ameg) - 1}, "
        f"final residual = {hist_ameg[-1]:.3e}, "
        f"full = {info_ameg['full_count']}, "
        f"damped = {info_ameg['damped_count']}, "
        f"rejected = {info_ameg['rejected_count']}, "
        f"coef_bad = {info_ameg['coef_bad_count']}, "
        f"line-search reductions = {info_ameg['line_search_reductions']}, "
        f"CPU time = {cpu_aa_eg:.4f} s"
    )

    print(
        f"AAEG: iter = {len(hist_aaeg) - 1}, "
        f"final residual = {hist_aaeg[-1]:.3e}, "
        f"accepted = {info_aaeg['accepted_count']}, "
        f"rejected = {info_aaeg['rejected_count']}, "
        f"final eta = {info_aaeg['final_eta']:.3e}, "
        f"CPU time = {cpu_aaeg:.4f} s"
    )

    print(
        f"Peng Alg1: iter = {len(hist_peng) - 1}, "
        f"final residual = {hist_peng[-1]:.3e}, "
        f"final lambda = {info_peng['final_lambda']:.3e}, "
        f"CPU time = {cpu_peng:.4f} s"
    )

    start = time.process_time()
    hist_xie, info_xie = xie_alg3(
        problem, 
        x0, 
        gamma=2.4, 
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
        f"Xie Alg3: iter = {len(hist_xie) - 1}, "
        f"final residual = {hist_xie[-1]:.3e}, "
        f"line-search reductions = {info_xie['line_search_reductions']}, "
        f"status = {info_xie['status']}, CPU time = {cpu_xie:.4f} s"
    )

    return hist_eg_aa, hist_eg, hist_ameg, hist_aaeg, hist_peng, hist_xie



def plot_single_experiment(
    n=500,
    m=1,
    seed=202601,
    gamma=2.0,
    rho=0.8,
    mu=0.5,
    tol=1e-8,
    max_iter=10_000,
):
    """
    Plot six methods used in Figure 2.
    """
    hist_eg_aa, hist_eg, hist_ameg, hist_aaeg, hist_peng, hist_xie = run_one_dimension(
        n=n,
        m=m,
        seed=seed,
        gamma=gamma,
        rho=rho,
        mu=mu,
        tol=tol,
        max_iter=max_iter,
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.semilogy(hist_eg_aa, linewidth=2, linestyle="-.", label="EG-Anderson(1)", color='#80B1D2')
    ax.semilogy(hist_aaeg, linewidth=3, linestyle=":", label="Wang Alg3.1", color='#FAAF7F')
    ax.semilogy(hist_ameg, linewidth=2, linestyle="-", label=f"mAnderson-EG({m})", color='#F18072')
    ax.semilogy(hist_eg, linewidth=2, linestyle="--", label="EG", color='#B3D46B')
    ax.semilogy(hist_peng, linewidth=2, linestyle=(0, (5, 1, 1, 1)), label="Peng Alg1", color='#9370DB')

    all_hists = [hist_eg_aa, hist_aaeg, hist_ameg, hist_eg, hist_peng]

    ax.semilogy(hist_xie, linewidth=2, linestyle=(0, (3, 1, 1, 1)),
                color="#1B9E77", label="Xie Alg3")
    all_hists.append(hist_xie)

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
        loc='best'            
    )
    leg.get_frame().set_linewidth(2)

    plt.tight_layout()

    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),"figs")
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, f"Example4.1-n={n}.eps")
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.05)

    plt.show()



def run_multi_m_dimension(
    n,
    m_values,
    seed,
    gamma=2.0,
    rho=0.8,
    mu=0.5,
    tol=1e-8,
    max_iter=10_000,
):
    """
    Run EG-Anderson(1), Anderson(m), and Anderson-mEG(m) for m
    """
    problem, x0 = generate_fractional_problem(n, seed=seed)

    print(f"n = {n}, m_values = {m_values}, seed = {seed}")
    print(f"gamma = {gamma}, rho = {rho}, mu = {mu}")
    print(f"initial residual = {residual_norm(problem, x0):.3e}")

    start = time.process_time()
    hist_eg_aa, info_eg_aa = eg_anderson1(
        problem,
        x0,
        gamma=0.6,
        rho=rho,
        mu=mu,
        omega=30.0,
        M=5000.0,
        tau=0.6,
        tol=tol,
        max_iter=max_iter,
    )
    cpu_eg_aa = time.process_time() - start

    print(
        f"EG-Anderson(1): iter = {len(hist_eg_aa) - 1}, "
        f"AA steps = {info_eg_aa['aa_steps']}, "
        f"line-search reductions = {info_eg_aa['line_search_reductions']}, "
        f"final residual = {hist_eg_aa[-1]:.3e}, "
        f"CPU time = {cpu_eg_aa:.4f} s"
    )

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

    return hist_eg_aa, anderson_hists, ameg_hists, ameg_infos


def plot_multi_m_experiment(
    n=500,
    m_values=(1, 2, 3, 10),
    seed=202601,
    gamma=2.0,
    rho=0.8,
    mu=0.5,
    tol=1e-8,
    max_iter=10_000,
):

    hist_eg_aa, anderson_hists, ameg_hists, _ = run_multi_m_dimension(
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
    # eg_color = 'black'         

    m_color = {m: colors[i % len(colors)] for i, m in enumerate(m_values)}

    # ax.semilogy(hist_eg_aa, linewidth=2, linestyle="-.", color=eg_color,
    #             label="EG-Anderson(1)")

    all_hists = [hist_eg_aa]

    for m in m_values:
        hist = anderson_hists[m]
        ax.semilogy(hist, linewidth=2, linestyle="--", color=m_color[m],
                    label=f"Anderson({m})")
        all_hists.append(hist)

    for m in m_values:
        hist = ameg_hists[m]
        ax.semilogy(hist, linewidth=2, linestyle="-", color=m_color[m],
                    label=f"mAnderson-EG({m})")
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
        loc='best'
    )
    leg.get_frame().set_linewidth(2)

    plt.tight_layout()

    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),"figs")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"Example4.1-multi-n={n}.eps")
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.show()


if __name__ == "__main__":

    figure_type = "single"

    if figure_type == "single":
        plot_single_experiment(
            n=10000,
            m=1,
            seed=256,
            gamma=2.4,
            rho=0.8,
            mu=0.5,
        )
    elif figure_type == "multi":
        plot_multi_m_experiment(
            n=5000,
            m_values=(1, 2, 3, 10),
            seed=530,
            gamma=2.4,
            rho=0.8,
            mu=0.5,
        )
    else:
        raise ValueError("figure_type must be 'single' or 'multi'.")
