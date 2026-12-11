"""
Additional planning baselines for the final benchmark (all at a matched simulation budget):

* RandomShootingWarm / CEMWarm -- random shooting and CEM with the same Theorem-1-style warm start
  SLP+ gets (shifted previous best sequence as a candidate; CEM also shifts its distribution).
* MPPIDiscrete  -- information-theoretic MPC (Williams et al. 2017) for categorical actions:
  exponentially weighted update of per-step action probabilities, shifted between decisions.
* OPD           -- optimistic planning for deterministic systems (Hren & Munos 2008), written for
  costs: expand the leaves with the smallest lower bound  u(leaf) + gamma^d c_min / (1 - gamma);
  recommend the first action of the deepest expanded node (or of a provably optimal terminal leaf).
* UCT           -- Monte-Carlo tree search with UCB1 (Kocsis & Szepesvari 2006), uniformly random
  rollouts to the horizon, leaf-parallel batches with virtual visits; most-visited root action.
* ILQR          -- receding-horizon iterative LQR (Li & Todorov 2004) on the continuous-input
  relaxation (env.step_u), finite-difference derivatives, warm start; the first control is
  quantised to the nearest discrete action.  Only for envs with smooth costs.

Budgets are counted in simulated transitions (one env.step row = 1); the matched budget is
(2^J + 1) * N, the cost of the (2^J + 1) length-N rollouts used by every SLP variant.
"""

from __future__ import annotations

import math

import numpy as np

from .envs import rollout_costs
from .slp import Controller


def rollout_multi(env, X0, seqs, gamma, done0=None):
    """Discounted cost of seqs[i] started from X0[i] (absorbing zero-cost terminal states)."""
    B, N = seqs.shape
    X = X0.copy()
    done = np.asarray(env.is_terminal(X), dtype=bool).copy() if done0 is None else done0.copy()
    total = np.zeros(B)
    disc = 1.0
    for t in range(N):
        if done.all():
            break
        Xn, c, d = env.step(X, seqs[:, t])
        total += disc * np.where(done, 0.0, c)
        done = done | d
        X = Xn
        disc *= gamma
    return total


def _shift(seq):
    return np.append(seq[1:], seq[-1])


# ---------------------------------------------------------------------------
# warm-started sampling MPC
# ---------------------------------------------------------------------------


class RandomShootingWarm(Controller):
    name = "Random shooting + warm start"

    def __init__(self, budget, N, gamma):
        self.budget, self.N, self.gamma = budget, N, gamma
        self.prev = None

    def reset(self):
        self.prev = None

    def act(self, env, x, rng):
        seqs = rng.integers(0, env.n_actions, size=(self.budget, self.N))
        if self.prev is not None:
            seqs[0] = _shift(self.prev)
        c = rollout_costs(env, x, seqs, self.gamma)
        self.prev = seqs[int(np.argmin(c))]
        return int(self.prev[0]), self.budget * self.N


class CEMWarm(Controller):
    name = "CEM + warm start"

    def __init__(self, budget, N, gamma, iters=4, elite_frac=0.1, alpha=0.8, keep=0.7):
        self.budget, self.N, self.gamma = budget, N, gamma
        self.iters, self.elite_frac, self.alpha, self.keep = iters, elite_frac, alpha, keep
        self.prev = self.P = None

    def reset(self):
        self.prev = self.P = None

    def act(self, env, x, rng):
        M = env.n_actions
        pop = self.budget // self.iters
        n_el = max(2, int(self.elite_frac * pop))
        U = np.full((self.N, M), 1.0 / M)
        P = U if self.P is None else self.keep * np.vstack([self.P[1:], U[:1]]) + (1 - self.keep) * U
        best_seq, best_c = None, np.inf
        for it in range(self.iters):
            u = rng.random((pop, self.N, 1))
            seqs = (u > np.cumsum(P, axis=1)[None]).sum(-1).clip(0, M - 1)
            if it == 0 and self.prev is not None:
                seqs[0] = _shift(self.prev)
            c = rollout_costs(env, x, seqs, self.gamma)
            k = np.argsort(c)[:n_el]
            if c[k[0]] < best_c:
                best_c, best_seq = c[k[0]], seqs[k[0]].copy()
            freq = np.stack([(seqs[k] == a).mean(0) for a in range(M)], 1)
            P = self.alpha * freq + (1 - self.alpha) * P
        self.prev, self.P = best_seq, P
        return int(best_seq[0]), pop * self.iters * self.N


class MPPIDiscrete(Controller):
    """MPPI with a per-step categorical sampling distribution.  Temperature is set relative to the
    spread of the sampled costs: lambda = temp * (median(c) - min(c))."""

    name = "MPPI (categorical)"

    def __init__(self, budget, N, gamma, iters=2, temp=0.1, alpha=0.9, keep=0.7):
        self.budget, self.N, self.gamma = budget, N, gamma
        self.iters, self.temp, self.alpha, self.keep = iters, temp, alpha, keep
        self.P = None

    def reset(self):
        self.P = None

    def act(self, env, x, rng):
        M = env.n_actions
        pop = self.budget // self.iters
        U = np.full((self.N, M), 1.0 / M)
        P = U if self.P is None else self.keep * np.vstack([self.P[1:], U[:1]]) + (1 - self.keep) * U
        for _ in range(self.iters):
            u = rng.random((pop, self.N, 1))
            seqs = (u > np.cumsum(P, axis=1)[None]).sum(-1).clip(0, M - 1)
            c = rollout_costs(env, x, seqs, self.gamma)
            lam = self.temp * (np.median(c) - c.min()) + 1e-12
            w = np.exp(-(c - c.min()) / lam)
            w /= w.sum()
            onehot = np.stack([(seqs == a) for a in range(M)], -1)  # (pop, N, M)
            P = self.alpha * np.einsum("p,pnm->nm", w, onehot) + (1 - self.alpha) * P
        self.P = P
        return int(np.argmax(P[0])), pop * self.iters * self.N


# ---------------------------------------------------------------------------
# tree search baselines
# ---------------------------------------------------------------------------


class OPD(Controller):
    """Optimistic planning for deterministic systems, batched: each round expands the K open leaves
    with the smallest optimistic bound (K = expansions / rounds)."""

    name = "OPD (optimistic planning)"

    def __init__(self, budget_steps, gamma, rounds=40):
        self.budget_steps, self.gamma, self.rounds = budget_steps, gamma, rounds

    def act(self, env, x, rng):
        M, g = env.n_actions, self.gamma
        tab = env.tabular
        X = np.array([x], dtype=np.int64) if tab else np.asarray(x, float)[None]
        done = np.asarray(env.is_terminal(X), dtype=bool)
        if done[0]:
            return 0, 0
        u = np.zeros(1)
        d = np.zeros(1, dtype=np.int64)
        root = np.full(1, -1)
        tail = env.cost_min / (1 - g)
        n_exp_total = max(1, self.budget_steps // M)
        K = max(1, math.ceil(n_exp_total / self.rounds))
        used = 0
        deepest = (-1, np.inf, 0)  # (depth, u, root action) of the deepest expanded node
        while used + M <= self.budget_steps:
            b = np.where(done, u, u + g**d * tail)
            open_ = ~done
            if not open_.any():
                break
            best_done = u[done].min() if done.any() else np.inf
            if best_done <= b[open_].min():
                break  # a terminal leaf is provably optimal
            k = min(K, (self.budget_steps - used) // M, int(open_.sum()))
            cand = np.flatnonzero(open_)
            sel = cand[np.argsort(b[cand], kind="stable")[:k]]
            for i in sel:
                if d[i] > deepest[0] or (d[i] == deepest[0] and u[i] < deepest[1]):
                    deepest = (int(d[i]), float(u[i]), int(root[i]))
            Xs = np.repeat(X[sel], M, axis=0)
            A = np.tile(np.arange(M), len(sel))
            Xn, c, dn = env.step(Xs, A)
            used += len(A)
            un = np.repeat(u[sel], M) + np.repeat(g ** d[sel], M) * c
            dd = np.repeat(d[sel], M) + 1
            rt = np.where(np.repeat(d[sel], M) == 0, A, np.repeat(root[sel], M))
            keep = np.ones(len(u), dtype=bool)
            keep[sel] = False
            X = np.concatenate([X[keep], Xn])
            u = np.concatenate([u[keep], un])
            d = np.concatenate([d[keep], dd])
            root = np.concatenate([root[keep], rt])
            done = np.concatenate([done[keep], np.asarray(dn, dtype=bool)])
        if done.any() and (~done).any():
            b = np.where(done, u, u + g**d * tail)
            j = int(np.argmin(np.where(done, u, np.inf)))
            if u[j] <= b[~done].min():
                return int(root[j]), used
        elif done.all():
            return int(root[int(np.argmin(u))]), used
        a = deepest[2] if deepest[2] >= 0 else int(root[int(np.argmin(u))])
        return int(a), used


class UCT(Controller):
    """UCT with random rollouts to the planning horizon.  Q-values are normalised per node by the
    range of its children's estimates.  Leaf-parallel: `batch` selections per round, each adding a
    virtual visit along its path so that the batch spreads over the tree."""

    name = "MCTS (UCT)"

    def __init__(self, budget_steps, N, gamma, c_uct=1.0, batch=32):
        self.budget_steps, self.N, self.gamma, self.c, self.batch = budget_steps, N, gamma, c_uct, batch

    def act(self, env, x, rng):
        M, g, N = env.n_actions, self.gamma, self.N
        tab = env.tabular
        X0 = np.array([x], dtype=np.int64) if tab else np.asarray(x, float)[None]
        # node arrays (python lists for growth)
        states = [X0[0]]
        depth = [0]
        done = [bool(np.asarray(env.is_terminal(X0))[0])]
        children = [dict()]
        edge_c = [0.0]
        parent = [-1]
        n = [0]
        w = [0.0]  # sum of returns (discounted cost-to-go from the node)
        used = 0
        iters, max_iters = 0, max(1, self.budget_steps // N)  # = 2^J + 1 simulations

        def q_of(ch):
            return edge_c[ch] + g * (w[ch] / max(n[ch], 1))

        while used < self.budget_steps and iters < max_iters:
            paths, leaves_new = [], []
            nb = max(1, min(self.batch, math.ceil((self.budget_steps - used) / (N + 1)), max_iters - iters))
            iters += nb  # re-visiting solved terminal nodes costs no transitions but still counts
            for _ in range(nb):
                node = 0
                path = [0]
                while True:
                    if done[node] or depth[node] >= N:
                        break
                    if len(children[node]) < M:
                        break
                    chs = list(children[node].values())
                    q = np.array([q_of(c) for c in chs])
                    span = q.max() - q.min()
                    qn = (q - q.min()) / span if span > 0 else np.zeros_like(q)
                    nn = np.array([n[c] for c in chs], dtype=float)
                    score = qn - self.c * np.sqrt(np.log(max(n[node], 1)) / np.maximum(nn, 1e-9))
                    node = chs[int(np.argmin(score))]
                    path.append(node)
                # expansion of one untried action (if any)
                if not done[node] and depth[node] < N and len(children[node]) < M:
                    tried = set(children[node])
                    untried = [a for a in range(M) if a not in tried]
                    a = int(rng.choice(untried))
                    xs = np.asarray(states[node])[None]
                    xn, c, dn = env.step(xs, np.array([a]))
                    used += 1
                    states.append(xn[0])
                    depth.append(depth[node] + 1)
                    done.append(bool(dn[0]))
                    children.append(dict())
                    edge_c.append(float(c[0]))
                    parent.append(node)
                    n.append(0)
                    w.append(0.0)
                    children[node][a] = len(states) - 1
                    node = len(states) - 1
                    path.append(node)
                vadd = []
                for p_ in path:  # virtual visit (keeps the mean, shrinks the bonus)
                    vm = w[p_] / n[p_] if n[p_] > 0 else 0.0
                    n[p_] += 1
                    w[p_] += vm
                    vadd.append(vm)
                paths.append((path, vadd))
                leaves_new.append(node)
            # batched random rollouts from the leaves
            L = len(leaves_new)
            H = np.array([N - depth[i] for i in leaves_new])
            Hmax = int(H.max()) if L else 0
            Xs = np.asarray([states[i] for i in leaves_new])
            if tab:
                Xs = Xs.astype(np.int64)
            dn0 = np.array([done[i] for i in leaves_new])
            G = np.zeros(L)
            if Hmax > 0:
                seqs = rng.integers(0, M, size=(L, Hmax))
                # truncate each rollout at its own remaining horizon by marking it done afterwards
                Xc, dn_ = Xs.copy(), dn0.copy()
                disc = 1.0
                for t in range(Hmax):
                    live = (~dn_) & (t < H)
                    if not live.any():
                        break
                    Xn, c, d = env.step(Xc, seqs[:, t])
                    used += int(live.sum())
                    G += disc * np.where(live, c, 0.0)
                    dn_ = dn_ | (d & live) | (t + 1 >= H)
                    Xc = np.where(live[:, None], Xn, Xc) if not tab else np.where(live, Xn, Xc)
                    disc *= g
            # backup: replace each virtual visit by the real return
            for (path, vadd), G_leaf in zip(paths, G):
                ret = G_leaf
                for p_, vm in zip(reversed(path), reversed(vadd)):
                    w[p_] += ret - vm  # the virtual visit becomes a real one
                    ret = edge_c[p_] + g * ret
        chs = children[0]
        if not chs:
            return 0, used
        a = max(chs, key=lambda a_: (n[chs[a_]], -q_of(chs[a_])))
        return int(a), used


# ---------------------------------------------------------------------------
# iLQR (continuous relaxation, quantised execution)
# ---------------------------------------------------------------------------


class ILQR(Controller):
    """Receding-horizon iLQR on env.step_u with u in [min u_values, max u_values].
    Derivatives by central finite differences (batched over the horizon); angles in
    env.angle_dims are differenced modulo 2 pi.  Warm-started by shifting the previous controls."""

    name = "iLQR (continuous relaxation, quantised)"

    def __init__(self, N, gamma, iters_first=30, iters=5, eps=1e-4):
        self.N, self.gamma, self.iters_first, self.iters, self.eps = N, gamma, iters_first, iters, eps
        self.U = None

    def reset(self):
        self.U = None

    def _roll(self, env, x0, U):
        """Rollout of B control sequences U (B, N). Returns states (B, N+1, n), discounted cost (B,)."""
        B = U.shape[0]
        X = np.repeat(np.asarray(x0, float)[None], B, 0)
        Xs = [X]
        J = np.zeros(B)
        for t in range(self.N):
            X, c, _ = env.step_u(X, U[:, t])
            J += self.gamma**t * c
            Xs.append(X)
        self.sims += B * self.N
        return np.stack(Xs, 1), J

    def _wrapdiff(self, env, D):
        for k in getattr(env, "angle_dims", ()):
            D[..., k] = (D[..., k] + np.pi) % (2 * np.pi) - np.pi
        return D

    def _derivs(self, env, X, U):
        """Linearisation and quadratic cost model at (X[t], U[t]), t < N."""
        N, n = U.shape[0], X.shape[1]
        e = self.eps
        Z = np.concatenate([X, U[:, None]], 1)  # (N, n+1)
        m = n + 1
        E = np.eye(m) * e
        Zp = (Z[:, None, :] + E[None]).reshape(-1, m)
        Zm = (Z[:, None, :] - E[None]).reshape(-1, m)
        fp, cp, _ = env.step_u(Zp[:, :n], Zp[:, n])
        fm, cm, _ = env.step_u(Zm[:, :n], Zm[:, n])
        _, c0, _ = env.step_u(Z[:, :n], Z[:, n])
        self.sims += 2 * len(Zp) + N
        Fz = self._wrapdiff(env, (fp - fm).reshape(N, m, n)) / (2 * e)  # d f_j / d z_i -> (N, m, n)
        Fz = np.transpose(Fz, (0, 2, 1))  # (N, n, m)
        lz = (cp - cm).reshape(N, m) / (2 * e)
        lzz = (cp + cm - 2 * np.repeat(c0, m)).reshape(N, m) / e**2  # diagonal second derivatives
        # mixed second derivatives of the cost (cheap: m(m-1)/2 more evaluations per t)
        H = np.zeros((N, m, m))
        H[:, np.arange(m), np.arange(m)] = lzz
        pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
        if pairs:
            Zpp = np.concatenate([Z + E[i] + E[j] for i, j in pairs])
            Zpm = np.concatenate([Z + E[i] - E[j] for i, j in pairs])
            Zmp = np.concatenate([Z - E[i] + E[j] for i, j in pairs])
            Zmm = np.concatenate([Z - E[i] - E[j] for i, j in pairs])
            vals = [env.step_u(Q[:, :n], Q[:, n])[1].reshape(len(pairs), N) for Q in (Zpp, Zpm, Zmp, Zmm)]
            self.sims += 4 * len(pairs) * N
            hij = (vals[0] - vals[1] - vals[2] + vals[3]) / (4 * e * e)
            for k, (i, j) in enumerate(pairs):
                H[:, i, j] = H[:, j, i] = hij[k]
        return Fz[:, :, :n], Fz[:, :, n], lz, H

    def _optimise(self, env, x0, U, iters, lo, hi):
        g, N = self.gamma, self.N
        X, J = self._roll(env, x0, U[None])
        X, J = X[0], J[0]
        mu = 1e-3
        alphas = np.array([1.0, 0.5, 0.25, 0.1, 0.03])
        for _ in range(iters):
            A, Bm, lz, H = self._derivs(env, X[:-1], U)
            n = A.shape[1]
            Vx = np.zeros(n)
            Vxx = np.zeros((n, n))
            k = np.zeros(N)
            K = np.zeros((N, n))
            ok = True
            for t in range(N - 1, -1, -1):
                gt = g**t
                lx, lu = gt * lz[t, :n], gt * lz[t, n]
                lxx, luu, lux = gt * H[t, :n, :n], gt * H[t, n, n], gt * H[t, n, :n]
                b = Bm[t]
                Qx = lx + A[t].T @ Vx
                Qu = lu + b @ Vx
                Qxx = lxx + A[t].T @ Vxx @ A[t]
                Quu = luu + b @ Vxx @ b + mu
                Qux = lux + b @ Vxx @ A[t]
                if Quu <= 0:
                    ok = False
                    break
                k[t] = -Qu / Quu
                K[t] = -Qux / Quu
                Vx = Qx + K[t] * Quu * k[t] + K[t] * Qu + Qux * k[t]
                Vxx = Qxx + np.outer(K[t], K[t]) * Quu + np.outer(K[t], Qux) + np.outer(Qux, K[t])
                Vxx = 0.5 * (Vxx + Vxx.T)
            if not ok:
                mu *= 10
                continue
            # batched line search over alphas with the closed-loop feedback law
            B = len(alphas)
            Xn = np.repeat(X[:1], B, 0)
            Un = np.zeros((B, N))
            Jn = np.zeros(B)
            for t in range(N):
                dx = self._wrapdiff(env, Xn - X[t])
                Un[:, t] = np.clip(U[t] + alphas * k[t] + dx @ K[t], lo, hi)
                Xn, c, _ = env.step_u(Xn, Un[:, t])
                Jn += g**t * c
            self.sims += B * N
            j = int(np.argmin(Jn))
            if Jn[j] < J:
                U = Un[j]
                X, Jv = self._roll(env, x0, U[None])
                X, J = X[0], Jv[0]
                mu = max(mu / 3, 1e-6)
            else:
                mu *= 10
                if mu > 1e6:
                    break
        return U, J

    def act(self, env, x, rng):
        self.sims = 0
        lo, hi = float(np.min(env.u_values)), float(np.max(env.u_values))
        if self.U is None:
            U = np.zeros(self.N)
            iters = self.iters_first
        else:
            U = np.append(self.U[1:], self.U[-1])
            iters = self.iters
        U, _ = self._optimise(env, x, U, iters, lo, hi)
        self.U = U
        a = int(np.argmin(np.abs(np.asarray(env.u_values) - U[0])))
        return a, self.sims
