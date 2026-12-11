"""
Score-life programming (BDP paper, arXiv:2306.15029) -- vectorised re-implementation
of the algorithms in this repository:

  * life value -> action sequence     src/score_life_programming/exact_methods.py::_real_to_action_sequence_base
  * Faber-Schauder coefficients        exact_methods.py::compute_faber_schauder_coefficients  (paper Alg. 2, Eq. 21-23)
  * fractal evaluation / gradient      src/utils/fractal.py::Fractal.compute_fractal / _grad_fractal
  * gradient-descent optimum           src/utils/fractal.py::Fractal.compute_optima_gradient_descent (paper Alg. 3)
  * Hoelder fixed-point optimum        src/utils/fractal.py::Fractal.holder_minimize
  * approximate (quadratic) SLP        src/score_life_programming/approximate_methods.py (paper Alg. 4, Eq. 31)

Differences from the repo code (all deliberate, documented in the report):
  - Cost is minimised consistently (repo's approximate method mixes reward-sums with argmin).
  - Each dyadic point S(i/2^J) is evaluated ONCE (the repo re-evaluates shared end-points 3x).
  - Digits of l are extracted with exact integer arithmetic. A float64 l is a dyadic rational
    k/2^53, so this gives its exact base-M expansion; the repo's float loop silently yields
    garbage/zero digits after ~52 bits (matters for base 3, horizons > 33).
  - Everything is batched in numpy; tests check numerical equality with the repo's Fractal class.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .envs import rollout_costs

_PREC_BITS = 53


# ---------------------------------------------------------------------------
# life value  <->  action sequence
# ---------------------------------------------------------------------------


def life_values_to_actions(ls, N, M):
    """Base-M digits (first N) of each life value l in [0, 1]. l == 1 maps to all (M-1),
    matching the repo convention. Returns int array (len(ls), N)."""
    ls = np.atleast_1d(np.asarray(ls, dtype=float))
    out = np.empty((len(ls), N), dtype=np.int64)
    ones = ls >= 1.0
    ls_c = np.clip(ls, 0.0, 1.0)
    denom = np.int64(1) << _PREC_BITS
    k = np.round(ls_c * float(denom)).astype(np.int64)
    k = np.minimum(k, denom - 1)
    for t in range(N):
        k = k * M
        d = k >> _PREC_BITS
        out[:, t] = d
        k = k - (d << _PREC_BITS)
    out[ones] = M - 1
    return out


def dyadic_action_sequences(J, N, M):
    """Action sequences for l = i / 2^J, i = 0..2^J (exact integer arithmetic)."""
    n = 2**J + 1
    out = np.empty((n, N), dtype=np.int64)
    k = np.arange(n, dtype=np.int64)
    k[-1] = 0  # placeholder for l = 1
    for t in range(N):
        k = k * M
        d = k >> J
        out[:, t] = d
        k = k - (d << J)
    out[-1] = M - 1
    return out


def score_life(env, x, ls, N, gamma):
    """S(l, x) truncated at horizon N for an array of life values."""
    seqs = life_values_to_actions(ls, N, env.n_actions)
    return rollout_costs(env, x, seqs, gamma)


# ---------------------------------------------------------------------------
# Faber-Schauder representation (vectorised Fractal)
# ---------------------------------------------------------------------------


@dataclass
class FaberSchauder:
    """S(l) ~= a0 + a1 l + sum_{j<J} sum_i alpha_ij e_ij(l)   (paper Sec 4.1)"""

    a0: float
    a1: float
    alpha: np.ndarray  # flattened alpha_ij, ordered by (j, i)
    J: int
    node_values: np.ndarray  # S(i/2^J), i=0..2^J  (the evaluations used)

    def __post_init__(self):
        js, is_ = [], []
        for j in range(self.J):
            js.append(np.full(2**j, j))
            is_.append(np.arange(2**j))
        self._j = np.concatenate(js).astype(float) if js else np.zeros(0)
        self._i = np.concatenate(is_).astype(float) if is_ else np.zeros(0)
        self._p = 2.0**self._j
        self.n_f_evals = 0
        self.n_grad_evals = 0

    @classmethod
    def from_node_values(cls, vals, J):
        """Eq. (21)-(23) from S evaluated at the dyadic grid of level J."""
        vals = np.asarray(vals, dtype=float)
        a0 = vals[0]
        a1 = vals[-1] - vals[0]
        alpha = []
        n = 2**J
        for j in range(J):
            step = n // (2**j)
            left = vals[0:n:step]
            right = vals[step : n + 1 : step]
            mid = vals[step // 2 : n : step]
            alpha.append(mid - 0.5 * (left + right))
        alpha = np.concatenate(alpha) if alpha else np.zeros(0)
        return cls(a0, a1, alpha, J, vals)

    def __call__(self, l):
        """Fractal.compute_fractal, vectorised over l."""
        l = np.atleast_1d(np.asarray(l, dtype=float))
        self.n_f_evals += len(l)
        p, i = self._p[None, :], self._i[None, :]
        L = l[:, None]
        e = p * (np.abs(L - i / p) + np.abs(L - (i + 1) / p) - np.abs(2 * L - (2 * i + 1) / p))
        return self.a0 + self.a1 * l + e @ self.alpha

    def grad(self, l):
        """Fractal._grad_fractal (same kink convention: d|ax-b|/dx = -a at x = b/a)."""
        l = float(l)
        self.n_grad_evals += 1
        p, i = self._p, self._i

        def dmod(a, b):
            z = a * l - b
            return np.where(z == 0, -a, a * np.sign(z))

        d = p * (dmod(1.0, i / p) + dmod(1.0, (i + 1) / p) - dmod(2.0, (2 * i + 1) / p))
        return self.a1 + float(d @ self.alpha)

    # ---------------- optimisers -------------------------------------------

    def argmin_nodes(self):
        """Exact minimiser of the truncated expansion: it is the piecewise-linear
        interpolant of the node values, so the minimum is attained at a node."""
        k = int(np.argmin(self.node_values))
        return k / 2**self.J, float(self.node_values[k])

    def gd_repo(self, rng, max_iter=100, lr=0.01):
        """Fractal.compute_optima_gradient_descent (repo version of Alg. 3)."""
        l = rng.random()
        grad_prev = 0.0
        for it in range(max_iter):
            grad = self.grad(l)
            l = l - grad * lr
            lr = lr * (2 ** (-it))
            if grad * grad_prev < 0 and grad**2 < 0.01:
                break
            grad_prev = grad
            if l < 0:
                l = 0.0
                break
            if l > 1:
                l = 0.9999999
                break
        return l, float(self(l)[0])

    def gd_paper(self, rng, eta=0.001, delta=0.01, max_iter=10_000):
        """Alg. 3 as printed in the paper (fixed step eta, stop on gradient sign change)."""
        l = rng.random()
        g_prev = None
        for _ in range(max_iter):
            g = self.grad(l)
            if g * g < delta:
                break
            l = l - eta * g
            l = min(max(l, 0.0), 0.9999999)
            if g_prev is not None and g_prev * g < 0:
                break
            g_prev = g
        return l, float(self(l)[0])

    def gd_multistart(self, rng, restarts=20, **kw):
        best = (None, np.inf)
        for _ in range(restarts):
            l, v = self.gd_repo(rng, **kw)
            if v < best[1]:
                best = (l, v)
        return best

    def holder_minimize(self, epsilon=1e-6, max_sweeps=200):
        """Fractal.holder_minimize (repo), without prints."""
        f = lambda x: float(self(x)[0])
        x_min, c_min = 0.0, f(0.0)
        beta, step_tol, flag = 0.5, 1e-5, False
        while beta >= epsilon and not flag:
            x, prev_x, sweep = 0.0, -1.0, 0
            while x < 1.0 and sweep < max_sweeps:
                step = beta * (f(x) - c_min)
                if abs(step) < step_tol:
                    step = beta * 1e-3
                x_new = min(x + step, 1.0)
                v = f(x_new)
                if v < c_min:
                    c_min, x_min = v, x_new
                if abs(x_new - prev_x) < step_tol:
                    flag = True
                    break
                prev_x, x = x, x_new
                sweep += 1
            beta /= 2
        return x_min, c_min


def faber_schauder(env, x, J, N, gamma):
    """Paper Alg. 2: 2^J + 1 evaluations of S(., x) -> FaberSchauder object."""
    seqs = dyadic_action_sequences(J, N, env.n_actions)
    vals = rollout_costs(env, x, seqs, gamma)
    return FaberSchauder.from_node_values(vals, J)


def first_action(l, M):
    """pi(x) = kappa^{-1}(floor(M l*)) (Eq. 20)."""
    return int(min(max(int(np.floor(l * M)), 0), M - 1))


# ---------------------------------------------------------------------------
# Approximate (polynomial) SLP, paper Alg. 4 + Eq. (31)
# ---------------------------------------------------------------------------


def poly_min_01(coef):
    """Closed-form min of a polynomial (np.polyfit order) on [0,1]."""
    cands = [0.0, 1.0]
    if len(coef) > 2:
        r = np.roots(np.polyder(coef))
        cands += [float(z.real) for z in r if abs(z.imag) < 1e-12 and 0 <= z.real <= 1]
    vals = np.polyval(coef, cands)
    k = int(np.argmin(vals))
    return cands[k], float(vals[k])


def approx_cost_to_go(env, x, n, N, gamma, rng, degree=2):
    """min_l S_poly(l, x) with S_poly fitted to n uniform samples of S(., x)."""
    ls = rng.uniform(0, 1, n)
    y = score_life(env, x, ls, N, gamma)
    coef = np.polyfit(ls, y, degree)
    _, v = poly_min_01(coef)
    return v, float(y.min())


# ---------------------------------------------------------------------------
# Controllers (receding horizon): return action and #simulator steps used
# ---------------------------------------------------------------------------


class Controller:
    name = "base"

    def act(self, env, x, rng):
        raise NotImplementedError


class SLPExact(Controller):
    """Exact SLP: Faber-Schauder (Alg. 2) + optimiser, first digit of l* (Eq. 20)."""

    def __init__(self, J, N, gamma, optimizer="gd_repo"):
        self.J, self.N, self.gamma, self.optimizer = J, N, gamma, optimizer
        self.name = {
            "gd_repo": "SLP-exact (FS + Alg.3 GD)",
            "nodes": "SLP-exact (FS + exact min)",
            "gd_multistart": "SLP-exact (FS + 20x GD)",
            "holder": "SLP-exact (FS + Hoelder)",
        }[optimizer]

    def plan(self, env, x, rng):
        fs = faber_schauder(env, x, self.J, self.N, self.gamma)
        if self.optimizer == "nodes":
            l, v = fs.argmin_nodes()
        elif self.optimizer == "gd_repo":
            l, v = fs.gd_repo(rng)
        elif self.optimizer == "gd_multistart":
            l, v = fs.gd_multistart(rng)
        elif self.optimizer == "holder":
            l, v = fs.holder_minimize()
        return l, v, fs

    def act(self, env, x, rng):
        l, _, _ = self.plan(env, x, rng)
        return first_action(l, env.n_actions), (2**self.J + 1) * self.N


class SLPApprox(Controller):
    """Approximate SLP (Eq. 31): argmin_a g(x,a) + gamma * min_l S_poly(l, f(x,a))."""

    def __init__(self, n, N, gamma, degree=2, use_poly=True):
        self.n, self.N, self.gamma, self.degree, self.use_poly = n, N, gamma, degree, use_poly
        self.name = f"SLP-approx (poly deg {degree})" if use_poly else "SLP-approx (sample min, ablation)"

    def act(self, env, x, rng):
        M = env.n_actions
        Xb = np.full(M, x, dtype=np.int64) if env.tabular else np.repeat(np.asarray(x)[None], M, 0)
        Xn, c, d = env.step(Xb, np.arange(M))
        Q = np.empty(M)
        for a in range(M):
            if d[a]:
                Q[a] = c[a]
                continue
            v_poly, v_min = approx_cost_to_go(env, Xn[a], self.n, self.N, self.gamma, rng, self.degree)
            Q[a] = c[a] + self.gamma * (v_poly if self.use_poly else v_min)
        return int(np.argmin(Q)), M * (self.n * self.N + 1)


class RandomShooting(Controller):
    name = "Random shooting MPC"

    def __init__(self, budget, N, gamma):
        self.budget, self.N, self.gamma = budget, N, gamma

    def act(self, env, x, rng):
        seqs = rng.integers(0, env.n_actions, size=(self.budget, self.N))
        c = rollout_costs(env, x, seqs, self.gamma)
        return int(seqs[np.argmin(c), 0]), self.budget * self.N


class CEM(Controller):
    """Cross-entropy method over categorical action sequences (same budget)."""

    name = "CEM MPC"

    def __init__(self, budget, N, gamma, iters=4, elite_frac=0.1, alpha=0.8):
        self.budget, self.N, self.gamma = budget, N, gamma
        self.iters, self.elite_frac, self.alpha = iters, elite_frac, alpha

    def act(self, env, x, rng):
        M = env.n_actions
        pop = self.budget // self.iters
        n_el = max(2, int(self.elite_frac * pop))
        P = np.full((self.N, M), 1.0 / M)
        best_seq, best_c = None, np.inf
        for _ in range(self.iters):
            u = rng.random((pop, self.N, 1))
            seqs = (u > np.cumsum(P, axis=1)[None]).sum(-1).clip(0, M - 1)
            c = rollout_costs(env, x, seqs, self.gamma)
            k = np.argsort(c)[:n_el]
            if c[k[0]] < best_c:
                best_c, best_seq = c[k[0]], seqs[k[0]]
            freq = np.stack([(seqs[k] == a).mean(0) for a in range(M)], 1)
            P = self.alpha * freq + (1 - self.alpha) * P
        return int(best_seq[0]), pop * self.iters * self.N


class TablePolicy(Controller):
    def __init__(self, name, policy_fn, cost_per_step=0):
        self.name, self.policy_fn, self.cost_per_step = name, policy_fn, cost_per_step

    def act(self, env, x, rng):
        return int(self.policy_fn(x)), self.cost_per_step


class MeanRollout(Controller):
    """Ablation: argmin_a g(x,a) + gamma * MEAN_l S(l, f(x,a)) over uniform l, i.e. the classic
    Monte-Carlo random-rollout heuristic. Used to test what drives approximate SLP's performance."""

    name = "Mean random-rollout Q (ablation)"

    def __init__(self, n, N, gamma):
        self.n, self.N, self.gamma = n, N, gamma

    def act(self, env, x, rng):
        M = env.n_actions
        Xb = np.full(M, x, dtype=np.int64) if env.tabular else np.repeat(np.asarray(x)[None], M, 0)
        Xn, c, d = env.step(Xb, np.arange(M))
        Q = np.array([c[a] if d[a] else
                      c[a] + self.gamma * score_life(env, Xn[a], rng.uniform(0, 1, self.n), self.N, self.gamma).mean()
                      for a in range(M)])
        return int(np.argmin(Q)), M * (self.n * self.N + 1)
