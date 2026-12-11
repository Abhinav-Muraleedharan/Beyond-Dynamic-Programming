"""
Dynamic-programming / optimal-control baselines for deterministic environments.

  * value_iteration / policy_iteration  -- exact tabular DP (ground truth J*)
  * finite_horizon_dp                   -- exact J_N* (what a horizon-N S(l,x) can at best reach)
  * GridVI                              -- semi-Lagrangian value iteration on a state grid with
                                           multilinear interpolation (classic DP for continuous states)
  * dlqr                                -- discrete-time LQR (linear-quadratic optimal control)
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import scipy.linalg
import scipy.sparse as sp


# ---------------------------------------------------------------------------
# Tabular
# ---------------------------------------------------------------------------


def value_iteration(T, C, gamma, tol=1e-10, max_iter=100_000):
    """T: (S, M) next-state table, C: (S, M) stage cost. Returns V*, greedy policy, sweeps."""
    V = np.zeros(T.shape[0])
    for k in range(max_iter):
        Q = C + gamma * V[T]
        Vn = Q.min(1)
        if np.max(np.abs(Vn - V)) < tol:
            V = Vn
            break
        V = Vn
    Q = C + gamma * V[T]
    return V, Q.argmin(1), Q, k + 1


def policy_iteration(T, C, gamma, max_iter=1000):
    S, M = T.shape
    pi = np.zeros(S, dtype=np.int64)
    idx = np.arange(S)
    for k in range(max_iter):
        P = sp.csr_matrix((np.full(S, gamma), (idx, T[idx, pi])), shape=(S, S))
        V = sp.linalg.spsolve(sp.eye(S, format="csr") - P, C[idx, pi])
        Q = C + gamma * V[T]
        new = Q.argmin(1)
        # keep current action on ties to guarantee termination
        stay = np.isclose(Q[idx, pi], Q[idx, new])
        new[stay] = pi[stay]
        if np.array_equal(new, pi):
            break
        pi = new
    return V, pi, k + 1


def finite_horizon_dp(T, C, gamma, N):
    """J_N*(x) = min over length-N sequences of sum_{t<N} gamma^t g."""
    V = np.zeros(T.shape[0])
    for _ in range(N):
        V = (C + gamma * V[T]).min(1)
    return V


# ---------------------------------------------------------------------------
# Continuous: semi-Lagrangian grid value iteration
# ---------------------------------------------------------------------------


class GridVI:
    """V on a regular grid; V(f(x,a)) by multilinear interpolation. Terminal next-states
    get value 0 (absorbing, zero cost). Periodic dims (e.g. pendulum angle) wrap."""

    def __init__(self, env, lows, highs, n_per_dim, periodic=None, gamma=None):
        self.env = env
        self.gamma = env.gamma if gamma is None else gamma
        self.lows = np.asarray(lows, float)
        self.highs = np.asarray(highs, float)
        self.n = np.asarray(n_per_dim, int)
        self.d = len(self.n)
        self.periodic = np.zeros(self.d, bool) if periodic is None else np.asarray(periodic, bool)
        # periodic dims: grid over [low, high) with spacing (high-low)/n
        self.h = np.where(
            self.periodic, (self.highs - self.lows) / self.n, (self.highs - self.lows) / (self.n - 1)
        )
        axes = [self.lows[k] + self.h[k] * np.arange(self.n[k]) for k in range(self.d)]
        self.axes = axes
        mesh = np.meshgrid(*axes, indexing="ij")
        self.X = np.stack([m.ravel() for m in mesh], 1)
        self.S = len(self.X)
        self.strides = np.array([int(np.prod(self.n[k + 1 :])) for k in range(self.d)])

    def _interp_weights(self, Y):
        """Return (indices (B, 2^d), weights (B, 2^d)) for multilinear interpolation."""
        B = len(Y)
        u = (Y - self.lows) / self.h
        base = np.floor(u).astype(np.int64)
        frac = u - base
        for k in range(self.d):
            if not self.periodic[k]:
                base[:, k] = np.clip(base[:, k], 0, self.n[k] - 2)
                frac[:, k] = np.clip(u[:, k] - base[:, k], 0.0, 1.0)
        idx = np.zeros((B, 2**self.d), dtype=np.int64)
        w = np.ones((B, 2**self.d))
        for c, corner in enumerate(itertools.product([0, 1], repeat=self.d)):
            for k, bit in enumerate(corner):
                ik = base[:, k] + bit
                if self.periodic[k]:
                    ik = ik % self.n[k]
                idx[:, c] += ik * self.strides[k]
                w[:, c] *= frac[:, k] if bit else (1 - frac[:, k])
        return idx, w

    def solve(self, tol=1e-6, max_iter=5000):
        t0 = time.time()
        M = self.env.n_actions
        self.C = np.zeros((self.S, M))
        Ps = []
        for a in range(M):
            Y, c, done = self.env.step(self.X, np.full(self.S, a))
            self.C[:, a] = c
            idx, w = self._interp_weights(Y)
            w[done] = 0.0  # terminal: value 0
            rows = np.repeat(np.arange(self.S), idx.shape[1])
            Ps.append(sp.csr_matrix((w.ravel(), (rows, idx.ravel())), shape=(self.S, self.S)))
        term0 = self.env.is_terminal(self.X)
        self.C[term0] = 0.0
        for P in Ps:
            P.data[np.repeat(term0, np.diff(P.indptr))] = 0.0
        V = np.zeros(self.S)
        for k in range(max_iter):
            Q = np.stack([self.C[:, a] + self.gamma * (Ps[a] @ V) for a in range(M)], 1)
            Vn = Q.min(1)
            err = np.max(np.abs(Vn - V))
            V = Vn
            if err < tol:
                break
        self.V = V
        self.sweeps = k + 1
        self.solve_time = time.time() - t0
        return self

    def value(self, Y):
        idx, w = self._interp_weights(np.atleast_2d(Y))
        return (w * self.V[idx]).sum(1)

    def policy(self, x):
        M = self.env.n_actions
        Xb = np.repeat(np.asarray(x, float)[None], M, 0)
        Y, c, done = self.env.step(Xb, np.arange(M))
        v = np.where(done, 0.0, self.value(Y))
        return int(np.argmin(c + self.gamma * v))


# ---------------------------------------------------------------------------
# LQR
# ---------------------------------------------------------------------------


def dlqr(A, B, Q, R):
    P = scipy.linalg.solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K, P


def cartpole_linearisation(env):
    """Linearise gymnasium CartPole (Euler, tau) at the upright equilibrium, input = force."""
    mc, mp, l, g = env.masscart, env.masspole, env.length, env.gravity
    mt = mc + mp
    denom = l * (4.0 / 3.0 - mp / mt)
    a_th = g / denom  # dthetaacc/dtheta
    b_th = -1.0 / (mt * denom)  # dthetaacc/dF
    a_x = -mp * l * a_th / mt
    b_x = 1.0 / mt - mp * l * b_th / mt
    Ac = np.array([[0, 1, 0, 0], [0, 0, a_x, 0], [0, 0, 0, 1], [0, 0, a_th, 0]], float)
    Bc = np.array([[0], [b_x], [0], [b_th]], float)
    A = np.eye(4) + env.tau * Ac
    B = env.tau * Bc
    return A, B
