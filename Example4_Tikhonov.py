from __future__ import annotations
import math
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg


# ============================================================
# Image-restoration problem
# ============================================================


def gaussian_kernel(kernel_size=9, sigma=2.0):
    """Return a normalized square Gaussian kernel."""

    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive.")

    radius = kernel_size // 2
    grid = np.arange(-radius, radius + 1, dtype=np.float64)
    xx, yy = np.meshgrid(grid, grid, indexing="xy")
    kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    kernel /= np.sum(kernel)

    return kernel


def blur_matrix(kernel, shape):

    if len(shape) != 2:
        raise ValueError("shape must be a two-dimensional image shape.")

    m, n = shape
    kh, kw = kernel.shape
    if kh > m or kw > n:
        raise ValueError("The blur kernel cannot be larger than the image.")
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("The blur kernel must have odd dimensions.")

    d = m * n
    rh = kh // 2
    rw = kw // 2
    entries_per_row = kh * kw

    index_dtype = np.int32 if d < np.iinfo(np.int32).max else np.int64

    indices = np.empty(d * entries_per_row, dtype=index_dtype)
    data = np.empty(d * entries_per_row, dtype=np.float64)
    indptr = np.arange(
        0,
        (d + 1) * entries_per_row,
        entries_per_row,
        dtype=np.int64,
    )

    indices_by_row = indices.reshape(d, entries_per_row)
    data_by_row = data.reshape(d, entries_per_row)

    pixel_ids = np.arange(d, dtype=index_dtype).reshape(m, n)

    entry = 0
    for a in range(kh):
        di = a - rh
        for b in range(kw):
            dj = b - rw
            source_ids = np.roll(pixel_ids, shift=(di, dj), axis=(0, 1))
            indices_by_row[:, entry] = source_ids.ravel()
            data_by_row[:, entry] = kernel[a, b]
            entry += 1

    B = csr_matrix((data, indices, indptr), shape=(d, d))
    B.sort_indices()
    return B


def load_grayscale_image(path, size):
    """Read grayscale pixels and resize the clean image before degradation."""

    image_path = Path(path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}.")
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size <= 0:
        raise ValueError("size must be a positive integer.")

    with Image.open(image_path) as image:
        image = image.convert("L")
        target_size = (int(size), int(size))
        if image.size != target_size:
            image = image.resize(target_size, resample=Image.Resampling.LANCZOS)
        array = np.asarray(image, dtype=np.float64) / 255.0

    return array


class ImageRestorationVIProblem:

    def __init__(
        self,
        x_true,
        y,
        kernel,
        B,
        lipschitz,
        reg_lambda=1.0e-4,
    ):
        self.x_true = x_true
        self.y = y
        self.kernel = kernel
        self.B = B
        self.lipschitz = lipschitz
        self.reg_lambda = float(reg_lambda)

    @classmethod
    def create(
        cls,
        x_true,
        kernel_size=9,
        blur_sigma=2.0,
        noise_sigma_graylevels=0.5,
        seed=2026,
        reg_lambda=1.0e-4,
    ):
        if not np.isfinite(reg_lambda) or reg_lambda <= 0:
            raise ValueError("reg_lambda must be finite and positive.")

        kernel = gaussian_kernel(kernel_size, blur_sigma)
        B = blur_matrix(kernel, x_true.shape)
        x_true_vec = x_true.ravel()
        blurred_vec = B @ x_true_vec

        rng = np.random.default_rng(seed)
        noise_sigma = noise_sigma_graylevels / 255.0
        noise_vec = rng.normal(0.0, noise_sigma, size=x_true_vec.size)
        y_vec = blurred_vec + noise_vec
        y = y_vec.reshape(x_true.shape)

        lipschitz = 1.0 + 2.0 * reg_lambda

        return cls(
            x_true=x_true,
            y=y,
            kernel=kernel,
            B=B,
            lipschitz=lipschitz,
            reg_lambda=reg_lambda,
        )

    @staticmethod
    def project(x):
        return np.clip(x, 0.0, 1.0)

    def blur(self, x):
        x_vec = np.asarray(x, dtype=np.float64).ravel()
        return (self.B @ x_vec).reshape(self.x_true.shape)

    def F(self, x):
        """F(x)=B^T(Bx-y)+2*reg_lambda*x """
        x_vec = np.asarray(x, dtype=np.float64).ravel()
        y_vec = self.y.ravel()
        data_residual = self.B @ x_vec - y_vec
        fx_vec = self.B.T @ data_residual + 2.0 * self.reg_lambda * x_vec
        return np.asarray(fx_vec).reshape(self.x_true.shape)

    def raw_natural_residual_from_fx(
        self,
        x,
        fx,
    ):
        return float(np.linalg.norm((x - self.project(x - fx)).ravel()))

    def relative_natural_residual_from_fx(
        self,
        x,
        fx,
    ):
        raw = self.raw_natural_residual_from_fx(x, fx)
        return raw / max(1.0, float(np.linalg.norm(x.ravel())))

    def raw_natural_residual(self, x):
        return self.raw_natural_residual_from_fx(x, self.F(x))

    def relative_natural_residual(self, x):
        return self.relative_natural_residual_from_fx(x, self.F(x))

    def snr_db(self, x):
        error_norm = float(np.linalg.norm((x - self.x_true).ravel()))
        signal_norm = float(np.linalg.norm(self.x_true.ravel()))
        if error_norm <= np.finfo(float).tiny:
            return math.inf
        return 20.0 * math.log10(signal_norm / error_norm)

    def objective(self, x):
        """Evaluate 0.5||Bx-y||^2 + reg_lambda*||x||^2."""
        x_vec = np.asarray(x, dtype=np.float64).ravel()
        residual = self.B @ x_vec - self.y.ravel()
        return (0.5 * float(np.dot(residual, residual))
                + self.reg_lambda * float(np.dot(x_vec, x_vec)))


# ============================================================
# Shared metric helpers 
# ============================================================


def append_metrics(
    problem,
    x,
    fx,
    residual_history,
    snr_history,
):
    """Append monitoring quantities and return the raw natural residual."""
    raw_residual = problem.raw_natural_residual_from_fx(x, fx)
    residual_history.append(raw_residual)
    snr_history.append(problem.snr_db(x))
    return raw_residual


def finalize_result(
    name,
    problem,
    x,
    residual_history,
    snr_history,
    cpu_history,
    total_cpu_seconds,
    iterations,
    operator_evaluations,
    stopping_reason,
    info = None,
):
    """Collect the histories and scalar indicators of one algorithm."""
    if not residual_history:
        raise RuntimeError("No iteration metrics were recorded.")

    residual_array = np.asarray(residual_history, dtype=np.float64)
    snr_array = np.asarray(snr_history, dtype=np.float64)
    cpu_array = np.asarray(cpu_history, dtype=np.float64)

    # A perfect reconstruction has SNR=+inf and is a valid best iterate.
    comparable_snr = np.where(np.isnan(snr_array), -np.inf, snr_array)
    best_index = int(np.argmax(comparable_snr))

    return {
        "name": name,
        "x": x.copy(),
        "residual_history": residual_array,
        "snr_history": snr_array,
        "cpu_history": cpu_array,
        "iterations": int(iterations),
        "operator_evaluations": int(operator_evaluations),
        "final_natural_residual": float(residual_array[-1]),
        "final_snr_db": float(snr_array[-1]),
        "final_projected_snr_db": problem.snr_db(problem.project(x)),
        "best_snr_db": float(snr_array[best_index]),
        "best_snr_iteration": best_index,
        "cpu_at_best_snr": float(cpu_array[best_index]),
        "total_cpu_seconds": float(total_cpu_seconds),
        "stopping_reason": stopping_reason,
        "final_objective": problem.objective(x),
        "final_projected_objective": problem.objective(problem.project(x)),
        "info": {} if info is None else info,
    }


def weighted_sum(arrays: list[np.ndarray], coefficients: np.ndarray) -> np.ndarray:
    output = np.zeros_like(arrays[0], dtype=np.float64)
    for coefficient, array in zip(coefficients, arrays):
        output += coefficient * array
    return output


# ============================================================
# EG-Anderson(1)
# ============================================================


def solve_anderson_alpha1(
    f_old,
    f_new,
):
    """Exact one-column least squares, with common scaling and no penalty."""
    scale = max(float(np.max(np.abs(f_old))), float(np.max(np.abs(f_new))))
    if scale == 0.0:
        return np.array([0.0, 1.0], dtype=np.float64)
    old_scaled = f_old.ravel() / scale
    new_scaled = f_new.ravel() / scale
    difference = old_scaled - new_scaled
    denominator = float(np.dot(difference, difference))
    if denominator == 0.0:
        # Identical residuals: every pair summing to one is a minimizer.
        return np.array([0.0, 1.0], dtype=np.float64)

    alpha0 = -float(np.dot(new_scaled, difference)) / denominator
    return np.array([alpha0, 1.0 - alpha0], dtype=np.float64)


def solve_anderson_alpha(
    residuals,
):
    """Solve manuscript (3.1)/(4.1), without normal equations or ridge.

    Substitute alpha[-1] = 1 - sum(alpha[:-1]) and solve
        min_a ||D a + f_k||_2,
    where D[:, j] = f_j - f_k. SVD least squares handles numerical rank
    deficiency without adding a coefficient penalty. A common scaling of
    D and f_k leaves the minimizers unchanged. The M safeguard is applied
    separately by manderson_eg, after this unconstrained solve.
    """
    p = len(residuals)
    if p == 0:
        raise ValueError("At least one residual is required.")
    m_k = p - 1
    if m_k == 0:
        return np.ones(1, dtype=np.float64)
    if m_k == 1:
        return solve_anderson_alpha1(residuals[0], residuals[1])

    scale = max(float(np.max(np.abs(f))) for f in residuals)
    if scale == 0.0:
        alpha = np.zeros(p, dtype=np.float64)
        alpha[-1] = 1.0
        return alpha
    f_k = residuals[-1].ravel() / scale
    d_matrix = np.column_stack(
        [residuals[j].ravel() / scale - f_k for j in range(m_k)]
    )
    alpha_head, *_ = np.linalg.lstsq(d_matrix, -f_k, rcond=None)

    alpha = np.empty(m_k + 1, dtype=np.float64)
    alpha[:-1] = alpha_head
    alpha[-1] = 1.0 - float(np.sum(alpha_head))

    return alpha


def eg_mixing_coefficient(f_first, f_eg):
    """Qu Eq. (3.2) / Wang Eq. (5), evaluated with common scaling."""
    scale = max(float(np.max(np.abs(f_first))), float(np.max(np.abs(f_eg))))
    if scale == 0.0:
        return math.inf
    first_scaled = f_first.ravel() / scale
    eg_scaled = f_eg.ravel() / scale
    difference = eg_scaled - first_scaled
    denominator = float(np.dot(difference, difference))
    if denominator == 0.0:
        return math.inf
    return float(np.dot(eg_scaled, difference)) / denominator


def validate_fixed_eg_step(problem, step):
    """Check the fixed-step condition once, before the iteration loop."""
    L = float(problem.lipschitz)
    if not np.isfinite(L) or L <= 0.0:
        raise ValueError("The Lipschitz constant must be finite and positive.")
    if not np.isfinite(step) or not (0.0 < step < 1.0 / L):
        raise ValueError("The fixed EG step must satisfy 0 < step < 1/L.")
    return float(step)


def fixed_eg_step(problem, x, fx, step):
    """Standard EG pair from x, using the same prescribed step throughout."""
    half = problem.project(x - step * fx)
    fhalf = problem.F(half)
    next_x = problem.project(x - step * fhalf)
    return half, next_x


def eg_anderson1(
    problem,
    x0,
    step,
    num_iterations,
    residual_tolerance,
    omega = 30.0,
    M = 5000.0,
    tau = 0.6,
):
    """Fixed-step EG with the original EG-Anderson(1) acceleration rules."""
    step = validate_fixed_eg_step(problem, step)
    if not (np.isfinite(omega) and omega >= 0.0 and np.isfinite(M) and M > 0.0):
        raise ValueError("omega must be nonnegative and M must be positive.")
    if not np.isfinite(tau) or tau <= 0.5:
        raise ValueError("EG-Anderson requires tau > 1/2.")
    x = x0.copy()
    residual_history: list[float] = []
    snr_history: list[float] = []
    cpu_history: list[float] = []

    sigma_counter = 1.0
    accepted_count = 0
    rejected_count = 0
    operator_evaluations = 0
    iterations_done = 0
    stopping_reason = "max_iterations"

    start = time.process_time()
    for k in range(num_iterations + 1):

        fx = problem.F(x)
        operator_evaluations += 1
        raw_residual = append_metrics(
            problem, x, fx, residual_history, snr_history
        )
        cpu_history.append(time.process_time() - start)

        if raw_residual < residual_tolerance:
            stopping_reason = "residual"
            iterations_done = k
            break
        if k >= num_iterations:
            stopping_reason = "max_iterations"
            iterations_done = k
            break

        y_half, y_next = fixed_eg_step(problem, x, fx, step)
        operator_evaluations += 1

        f_first = y_half - x
        f_eg = y_next - x
        norm_first = float(np.linalg.norm(f_first.ravel()))
        norm_eg = float(np.linalg.norm(f_eg.ravel()))
        use_candidate = norm_eg < min(
            norm_first,
            omega * sigma_counter ** (-tau),
        )

        if use_candidate:
            alpha = eg_mixing_coefficient(f_first, f_eg)
        else:
            alpha = M + 1.0

        if np.isfinite(alpha) and abs(alpha) <= M:
            candidate = alpha * x + (1.0 - alpha) * y_next
            if np.all(np.isfinite(candidate)):
                x = candidate
                sigma_counter += 1.0
                accepted_count += 1
            else:
                x = y_next
                rejected_count += 1
        else:
            x = y_next
            rejected_count += 1

        iterations_done = k + 1

    total_cpu_seconds = time.process_time() - start
    return finalize_result(
        "EG-Anderson(1)",
        problem,
        x,
        residual_history,
        snr_history,
        cpu_history,
        total_cpu_seconds,
        iterations_done,
        operator_evaluations,
        stopping_reason,
        {
            "accepted_count": accepted_count,
            "rejected_count": rejected_count,
            "step": step,
            "sigma_final": sigma_counter,
        },
    )


# ============================================================
# mAnderson-EG(m)
# ============================================================


def manderson_eg(
    problem,
    x0,
    gamma,
    m,
    num_iterations,
    residual_tolerance,
    method_name,
    M = 5000.0,
    omega = 400.0,
    tau = 1.1,
):
    """Manuscript Anderson predictor/damping followed by fixed-step EG."""
    gamma = validate_fixed_eg_step(problem, gamma)
    if not isinstance(m, (int, np.integer)) or m < 0:
        raise ValueError("m must be a nonnegative integer.")
    if not (np.isfinite(omega) and omega >= 0.0 and np.isfinite(M) and M > 0.0):
        raise ValueError("omega must be nonnegative and M must be positive.")
    if not np.isfinite(tau) or tau <= 1.0:
        raise ValueError("mAnderson-EG requires tau > 1.")
    x = x0.copy()
    residual_history: list[float] = []
    snr_history: list[float] = []
    cpu_history: list[float] = []
    fg_history: list[np.ndarray] = []
    gg_history: list[np.ndarray] = []

    sigma_counter = 1.0
    full_count = 0
    damped_count = 0
    rejected_count = 0
    coefficient_bad_count = 0
    operator_evaluations = 0
    lambda_history: list[float] = []
    iterations_done = 0
    stopping_reason = "max_iterations"

    start = time.process_time()
    for k in range(num_iterations + 1):
        # Step 1: monitor x_k and form F_gamma(x_k)=G_gamma(x_k)-x_k.
        fx = problem.F(x)
        operator_evaluations += 1
        raw_residual = append_metrics(
            problem, x, fx, residual_history, snr_history
        )
        cpu_history.append(time.process_time() - start)

        if raw_residual < residual_tolerance:
            stopping_reason = "residual"
            iterations_done = k
            break
        if k >= num_iterations:
            stopping_reason = "max_iterations"
            iterations_done = k
            break

        gx = problem.project(x - gamma * fx)
        f_gamma = gx - x
        fg_history.append(f_gamma.copy())
        gg_history.append(gx.copy())

        if len(fg_history) > m + 1:
            fg_history.pop(0)
            gg_history.pop(0)

        # Step 2: Anderson predictor.
        alpha = solve_anderson_alpha(fg_history)
        finite_coefficients = (
            alpha.size == len(fg_history) and np.all(np.isfinite(alpha))
        )
        if finite_coefficients:
            z_aa = weighted_sum(gg_history, alpha)
        else:
            alpha = np.zeros(len(fg_history), dtype=np.float64)
            alpha[-1] = 1.0
            z_aa = gx
            coefficient_bad_count += 1

        alpha_l1 = float(np.sum(np.abs(alpha)))
        if alpha_l1 > M:
            coefficient_bad_count += 1

        # Step 3: safeguarded/damped Anderson predictor.
        finite_predictor = finite_coefficients and np.all(np.isfinite(z_aa))
        if finite_predictor and alpha_l1 <= M:
            direction = z_aa - x
            direction_norm = float(np.linalg.norm(direction.ravel()))
            if direction_norm == 0.0:
                z = x
                lambda_k = 0.0
                rejected_count += 1
            else:
                threshold = omega * sigma_counter ** (-tau)
                lambda_k = min(1.0, threshold / direction_norm)
                z = x + lambda_k * direction
                # Algorithm 1 increments sigma whenever the coefficient and
                # nonzero-direction tests pass, including the case omega=0.
                sigma_counter += 1.0
                if lambda_k >= 1.0 - 1.0e-14:
                    full_count += 1
                else:
                    damped_count += 1
        else:
            z = x
            lambda_k = 0.0
            rejected_count += 1

        lambda_history.append(lambda_k)

        # Step 4: standard EG correction from z, with constant step gamma.
        if lambda_k == 0.0:
            fz = fx
        else:
            fz = problem.F(z)
            operator_evaluations += 1
        _, x_next = fixed_eg_step(problem, z, fz, gamma)
        operator_evaluations += 1

        x = x_next
        iterations_done = k + 1

    total_cpu_seconds = time.process_time() - start
    return finalize_result(
        method_name,
        problem,
        x,
        residual_history,
        snr_history,
        cpu_history,
        total_cpu_seconds,
        iterations_done,
        operator_evaluations,
        stopping_reason,
        {
            "full_count": full_count,
            "damped_count": damped_count,
            "rejected_count": rejected_count,
            "coefficient_bad_count": coefficient_bad_count,
            "step": gamma,
            "sigma_final": sigma_counter,
            "mean_lambda": (
                float(np.mean(lambda_history)) if lambda_history else 0.0
            ),
        },
    )


# ============================================================
# Wang(2026)
# ============================================================


def aaeg(
    problem,
    x0,
    step,
    num_iterations,
    residual_tolerance,
    lam = 0.5,
    xi = 0.6,
    N = 5000.0,
):
    """Fixed-step EG with Wang Algorithm 3.1's rules (5)-(7)."""
    step = validate_fixed_eg_step(problem, step)
    if not np.isfinite(xi) or xi <= 0.5:
        raise ValueError("xi must be greater than 1/2.")
    if not (np.isfinite(lam) and lam >= 0.0 and np.isfinite(N) and N > 0.0):
        raise ValueError("lam must be nonnegative and N must be positive.")

    u = x0.copy()
    alpha_counter = 1.0

    residual_history: list[float] = []
    snr_history: list[float] = []
    cpu_history: list[float] = []

    accepted_count = 0
    rejected_count = 0
    operator_evaluations = 0
    iterations_done = 0
    stopping_reason = "max_iterations"

    start = time.process_time()
    for k in range(num_iterations + 1):
        fu = problem.F(u)
        operator_evaluations += 1
        raw_residual = append_metrics(
            problem, u, fu, residual_history, snr_history
        )
        cpu_history.append(time.process_time() - start)

        if raw_residual < residual_tolerance:
            stopping_reason = "residual"
            iterations_done = k
            break
        if k >= num_iterations:
            stopping_reason = "max_iterations"
            iterations_done = k
            break

        v_half, v_next = fixed_eg_step(problem, u, fu, step)
        operator_evaluations += 1

        f_first = v_half - u
        f_eg = v_next - u
        norm_first = float(np.linalg.norm(f_first.ravel()))
        norm_eg = float(np.linalg.norm(f_eg.ravel()))
        threshold = lam * alpha_counter ** (-xi)
        use_candidate = norm_eg < min(norm_first, threshold)

        if use_candidate:
            tau_k = eg_mixing_coefficient(f_first, f_eg)
        else:
            tau_k = N + 1.0

        if np.isfinite(tau_k) and abs(tau_k) <= N:
            candidate = tau_k * u + (1.0 - tau_k) * v_next
            if np.all(np.isfinite(candidate)):
                u = candidate
                alpha_counter += 1.0
                accepted_count += 1
            else:
                u = v_next
                rejected_count += 1
        else:
            u = v_next
            rejected_count += 1

        iterations_done = k + 1

    total_cpu_seconds = time.process_time() - start
    return finalize_result(
        "Wang Alg3.1",
        problem,
        u,
        residual_history,
        snr_history,
        cpu_history,
        total_cpu_seconds,
        iterations_done,
        operator_evaluations,
        stopping_reason,
        {
            "accepted_count": accepted_count,
            "rejected_count": rejected_count,
            "alpha_final": alpha_counter,
            "step": step,
        },
    )


# ============================================================
# Agorithm comparison
# ============================================================


def quadratic_baseline(problem, x0, num_iterations, residual_tolerance,
                       method, rho=1.0, admm_cg_rtol=1.0e-12,
                       admm_cg_maxiter=1000):
    """Same box-constrained Tikhonov objective and stopping test as EG.

    ADMM: x=z split, sparse inner-CG x-solve, box projection for z.
    Inner CG solves (B.T B + (2*lambda+rho)I)x = B.T y + rho(z-u).
    It uses warm starts and raises on failure to meet its linear tolerance.
    FISTA: smooth quadratic plus box indicator, step 1/L.
    CPU includes setup and monitoring, as in the original solvers.
    """
    start = time.process_time()
    x = problem.project(x0.copy())
    histories = [[], [], []]
    residual_history, snr_history, cpu_history = histories
    evaluations = 0
    info = {}
    if method == "ADMM":
        if not np.isfinite(rho) or rho <= 0:
            raise ValueError("ADMM rho must be finite and positive.")
        if not np.isfinite(admm_cg_rtol) or admm_cg_rtol <= 0:
            raise ValueError("admm_cg_rtol must be finite and positive.")
        if admm_cg_maxiter <= 0:
            raise ValueError("admm_cg_maxiter must be positive.")
        bt = problem.B.T.tocsr()
        shift = 2.0 * problem.reg_lambda + rho
        inner_matvec_count = 0

        def admm_matvec(v):
            nonlocal inner_matvec_count
            inner_matvec_count += 1
            return bt @ (problem.B @ v) + shift * v

        system = LinearOperator(problem.B.shape, matvec=admm_matvec,
                                dtype=np.float64)
        b = (bt @ problem.y.ravel()).reshape(x.shape)
        primal = x.copy()
        dual = np.zeros_like(x)
        info = {"rho": rho, "linear_solver": "sparse inner CG",
                "inner_cg_rtol": admm_cg_rtol,
                "inner_cg_maxiter": admm_cg_maxiter}
    elif method == "FISTA":
        extrapolated = x.copy()
        momentum = 1.0
        info = {"step": 1.0 / problem.lipschitz}
    else:
        raise ValueError("Unknown baseline method.")

    stopping_reason = "max_iterations"
    for k in range(num_iterations + 1):
        gradient = problem.F(x)
        evaluations += 1
        residual = append_metrics(problem, x, gradient, residual_history,
                                  snr_history)
        cpu_history.append(time.process_time() - start)
        if residual < residual_tolerance:
            stopping_reason = "residual"
            break
        if k == num_iterations:
            break
        if method == "FISTA":
            gy = problem.F(extrapolated)
            evaluations += 1
            next_x = problem.project(extrapolated - gy / problem.lipschitz)
            next_momentum = (1.0 + math.sqrt(1.0 + 4.0 * momentum**2)) / 2.0
            extrapolated = next_x + ((momentum - 1.0) / next_momentum) * (next_x - x)
            x, momentum = next_x, next_momentum
        elif method == "ADMM":
            rhs = b + rho * (x - dual)
            solution, cg_status = cg(system, rhs.ravel(), x0=primal.ravel(),
                                     rtol=admm_cg_rtol, atol=0.0,
                                     maxiter=admm_cg_maxiter)
            if cg_status != 0:
                raise RuntimeError(
                    f"ADMM inner CG failed at iteration {k}: status={cg_status}. "
                    "Increase admm_cg_maxiter or check the linear system."
                )
            primal = solution.reshape(x.shape)
            x = problem.project(primal + dual)
            dual += primal - x
    if method == "ADMM":
        info["inner_cg_matvecs"] = inner_matvec_count
    return finalize_result(method, problem, x, residual_history, snr_history,
                           cpu_history, time.process_time() - start,
                           k, evaluations, stopping_reason, info)


def algorithm_comparison(
    image_path,
    size,
    kernel_size,
    blur_sigma,
    noise_sigma,
    seed,
    num_iterations,
    residual_tolerance,
    step_factor,
    M,
    anderson_omega,
    anderson_tau,
    eg_anderson_omega,
    eg_anderson_tau,
    aa_lam,
    aa_xi,
    reg_lambda=1.0e-4,
    admm_rho=1.0,
    admm_cg_rtol=1.0e-12,
    admm_cg_maxiter=1000,
):
    x_true = load_grayscale_image(image_path, size)
    problem = ImageRestorationVIProblem.create(
        x_true=x_true,
        kernel_size=kernel_size,
        blur_sigma=blur_sigma,
        noise_sigma_graylevels=noise_sigma,
        seed=seed,
        reg_lambda=reg_lambda,
    )

    x0 = problem.project(problem.y)
    L = problem.lipschitz
    step = step_factor / L

    height, width = problem.x_true.shape
    print(f"requested size = {size} x {size}, actual shape = {problem.x_true.shape}, "
          f"d = {problem.x_true.size}, seed = {seed}")
    if (height, width) != (size, size):
        raise RuntimeError("Loaded image dimensions do not match the requested size.")
    print(f"sparse B: shape = {problem.B.shape}, nnz = {problem.B.nnz}")
    print(f"F(x) = B^T(Bx-y)+2*lambda*x, lambda = {reg_lambda:.3e}, L = {L:.8e}, step = {step:.8e}")

    result_eg_anderson1 = eg_anderson1(
        problem=problem,
        x0=x0,
        step=step,
        num_iterations=num_iterations,
        residual_tolerance=residual_tolerance,
        omega=eg_anderson_omega,
        M=M,
        tau=eg_anderson_tau,
    )
    print_method_metrics(result_eg_anderson1)

    result_aa_eg = aaeg(
        problem=problem,
        x0=x0,
        step=step,
        num_iterations=num_iterations,
        residual_tolerance=residual_tolerance,
        lam=aa_lam,
        xi=aa_xi,
        N=M,
    )
    print_method_metrics(result_aa_eg)

    anderson_results = []
    for depth in (1, 2, 3, 10):
        result = manderson_eg(
            problem=problem, x0=x0, gamma=step, m=depth,
            num_iterations=num_iterations, residual_tolerance=residual_tolerance,
            method_name=f"mAnderson-EG({depth})", M=M,
            omega=anderson_omega, tau=anderson_tau,
        )
        print_method_metrics(result)
        anderson_results.append(result)

    results = anderson_results + [result_eg_anderson1, result_aa_eg]
    for method in ("ADMM", "FISTA"):
        result = quadratic_baseline(problem, x0, num_iterations,
                                    residual_tolerance, method, rho=admm_rho,
                                    admm_cg_rtol=admm_cg_rtol,
                                    admm_cg_maxiter=admm_cg_maxiter)
        print_method_metrics(result)
        results.append(result)
    return problem, results


def print_method_metrics(result):
    """Print one algorithm's indicators in the style of Example 4.1."""
    name = result["name"]
    info = result["info"]

    if name == "EG-Anderson(1)":
        diagnostics = (
            f", accepted = {info['accepted_count']}"
            f", rejected = {info['rejected_count']}"
            f", fixed step = {info['step']:.3e}"
        )
    elif name == "Wang Alg3.1":
        diagnostics = (
            f", accepted = {info['accepted_count']}"
            f", rejected = {info['rejected_count']}"
            f", fixed step = {info['step']:.3e}"
        )
    elif "full_count" in info:
        diagnostics = (
            f", full = {info['full_count']}"
            f", damped = {info['damped_count']}"
            f", rejected = {info['rejected_count']}"
            f", coef_bad = {info['coefficient_bad_count']}"
            f", mean_lambda = {info['mean_lambda']:.2e}"
            f", fixed step = {info['step']:.3e}"
        )

    else:
        diagnostics = f", settings = {info}"

    print(
        f"{name}: iter = {result['iterations']}, "
        f"final residual = {result['final_natural_residual']:.3e}, "
        f"final SNR = {result['final_snr_db']:.3f} dB, "
        f"saved image SNR = {result['final_projected_snr_db']:.3f} dB, "
        f"best SNR = {result['best_snr_db']:.3f} dB, "
        f"best iter = {result['best_snr_iteration']}, "
        f"CPU at best SNR = {result['cpu_at_best_snr']:.4f} s, "
        f"total CPU time = {result['total_cpu_seconds']:.4f} s"
        f", stop = {result['stopping_reason']}"
        f"{diagnostics}"
    )


def save_uint8_image(path, array):
    image = np.clip(np.rint(255.0 * array), 0.0, 255.0).astype(np.uint8)
    Image.fromarray(image, mode="L").save(path)


def save_outputs(
    problem,
    results,
    output_dir,
    show,
):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    save_uint8_image(output_path / "original.png", problem.x_true)
    save_uint8_image(
        output_path / "blurred_noisy.png",
        problem.project(problem.y),
    )

    # Save the final iterate projected onto [0, 1]. Its SNR before uint8
    # quantization is final_projected_snr_db. best_snr_db instead refers to
    # the best value over the raw-iterate history.
    for result in results:
        safe_name = (
            result["name"].lower()
            .replace("(", "")
            .replace(")", "")
            .replace("-", "_")
        )
        save_uint8_image(
            output_path / f"restored_{safe_name}.png",
            problem.project(result["x"]),
        )


    method_colors = {
        "mAnderson-EG(1)": "#0000FF",
        "mAnderson-EG(2)": "#FF0000",
        "mAnderson-EG(3)": "#FF00FF",
        "mAnderson-EG(10)": "#A2142F",
        "EG-Anderson(1)": "#FFFF00",
        "Wang Alg3.1": "#00FFFF",
        "ADMM": "#4DBEEE",
        "FISTA": "#000000",
    }
    curve_linewidth = 3.0
    
    
    fig_residual, ax_residual = plt.subplots(figsize=(7.2, 5.2))
    for result in results:
        ax_residual.semilogy(
            np.arange(result["residual_history"].size),
            result["residual_history"],
            linewidth=curve_linewidth,
            color=method_colors[result["name"]],
            label=result["name"],
        )
    ax_residual.margins(x=0, y=0)
    ax_residual.set_xlim(left=0)
    # Logarithmic residual axis: zero is not a valid ordinate.
    ax_residual.set_xlabel("Iteration (k)")
    ax_residual.set_ylabel(r"$\|r(x_k)\|$")
    ax_residual.tick_params(direction="in")
    ax_residual.legend(loc="best", edgecolor="black", fancybox=False, framealpha=1.0)
    ax_residual.grid(False)
    fig_residual.tight_layout()
    fig_residual.savefig(
        output_path / "residual_history.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig_residual.savefig(
        output_path / "residual_history.eps",
        bbox_inches="tight",
    )

    # SNR history.
    fig_snr, ax_snr = plt.subplots(figsize=(7.2, 5.2))
    for result in results:
        ax_snr.plot(
            np.arange(result["snr_history"].size),
            result["snr_history"],
            linewidth=curve_linewidth,
            color=method_colors[result["name"]],
            label=result["name"],
        )
    ax_snr.margins(x=0, y=0)
    ax_snr.set_xlim(left=0)
    ax_snr.set_xlabel("Iteration (k)")
    ax_snr.set_ylabel("SNR (dB)")
    ax_snr.tick_params(direction="in")
    ax_snr.legend(loc="best", edgecolor="black", fancybox=False, framealpha=1.0)
    ax_snr.grid(False)
    fig_snr.tight_layout()
    fig_snr.savefig(
        output_path / "snr_history.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig_snr.savefig(
        output_path / "snr_history.eps",
        bbox_inches="tight",
    )

    panels: list[tuple[str, np.ndarray]] = [
        ("Original", problem.x_true),
        ("Blurred + noisy", problem.project(problem.y)),
    ]
    panels.extend(
        [
            (
                f"{result['name']}",
                problem.project(result["x"]),
            )
            for result in results
        ]
    )

    # Four panels in rows 1 and 2; two centered panels in row 3.
    fig_images = plt.figure(figsize=(13.2, 10.2))
    grid = fig_images.add_gridspec(3, 8)
    axes = [fig_images.add_subplot(grid[row, col:col + 2])
            for row in (0, 1) for col in (0, 2, 4, 6)]
    axes += [fig_images.add_subplot(grid[2, col:col + 2]) for col in (2, 4)]
    for axis, (title, image) in zip(axes, panels):
        axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    fig_images.tight_layout()
    fig_images.savefig(
        output_path / "restoration_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig_images.savefig(
        output_path / "restoration_comparison.eps",
        bbox_inches="tight",
    )

    print(f"\nResults saved to: {output_path.resolve()}")
    if show:
        plt.show()
    else:
        plt.close("all")


# ============================================================
# Main experiment settings
# ============================================================


def main() :
    # ---------------- Problem settings ----------------
    image_path = Path(__file__).resolve().with_name("cameraman.tif")
    size = 64 # Target side length; paper experiments use 64, 128, 256, 512.
    kernel_size = 9
    blur_sigma = 2.0
    noise_sigma = 0.5       
    seed = 256
    reg_lambda = 1.0e-4     # model: 0.5*||Bx-y||^2 + lambda*||x||^2
    admm_rho = 1.0          # ADMM penalty (not a regularization weight)
    admm_cg_rtol = 1.0e-12  # inner linear-solve relative tolerance
    admm_cg_maxiter = 1000  # inner linear-solve iteration cap

    # ---------------- Algorithm settings ----------------
    num_iterations = 40      # maximum number of outer iterations
    residual_tolerance = 1.0e-8
    step_factor = 0.9          # Fixed EG step = step_factor/L, with 0 < step_factor < 1.
    M = 5000.0

    eg_anderson_omega = 30.0
    eg_anderson_tau = 0.6

    anderson_omega = 400.0
    anderson_tau = 1.1

    aa_lam = 0.5
    aa_xi = 0.6

    show_figures = True
    output_dir = f"image_restoration_results_{size}x{size}_seed{seed}"

    problem, results = algorithm_comparison(
        image_path=image_path,
        size=size,
        kernel_size=kernel_size,
        blur_sigma=blur_sigma,
        noise_sigma=noise_sigma,
        seed=seed,
        num_iterations=num_iterations,
        residual_tolerance=residual_tolerance,
        step_factor=step_factor,
        M=M,
        anderson_omega=anderson_omega,
        anderson_tau=anderson_tau,
        eg_anderson_omega=eg_anderson_omega,
        eg_anderson_tau=eg_anderson_tau,
        aa_lam=aa_lam,
        aa_xi=aa_xi,
        reg_lambda=reg_lambda,
        admm_rho=admm_rho,
        admm_cg_rtol=admm_cg_rtol,
        admm_cg_maxiter=admm_cg_maxiter,
    )

    save_outputs(
        problem=problem,
        results=results,
        output_dir=output_dir,
        show=show_figures,
    )


if __name__ == "__main__":
    main()
