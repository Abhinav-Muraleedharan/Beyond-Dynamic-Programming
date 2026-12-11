"""
Improved Score-life programming ("SLP+").

Diagnosis (reports/deterministic_comparison.md) -> improvement:

1. Alg. 3 gradient descent cannot minimise the fractal S(., x).
   -> hierarchical global optimisation over l.  The l-interval I(p) = [k/M^d, (k+1)/M^d) is the set of
      action sequences sharing the d-digit prefix p.  Two such sequences agree on the first T_d steps,
      so  sup_{l,l' in I(p)} |S(l,x) - S(l',x)| <= gamma^T_d * Delta   (the Hoelder continuity of S).
      * "soo": Simultaneous Optimistic Optimisation (Munos 2011): in each sweep expand, at every
        depth, the best interval if it beats all shallower ones.  Adapts to the unknown Hoelder
        constant -- no Delta needed.  (default)
      * "bnb": Hoelder branch-and-bound with lower bound  S(rep) - Delta_hat gamma^T_d  and an
        online estimate of Delta (Piyavskii-style; collapses when S is flat -- kept as an ablation).
      * "grid": all prefixes of depth floor(log_M budget)  (= the repo's exact method, but with the
        new encoding below).
      SOO/B&B on this tree is the same principle as optimistic planning for deterministic systems
      (Hren & Munos 2008); here it falls out of the Hoelder structure of the score-life function.
2. Dyadic points force a fixed tail (action 0 forever / periodic patterns for M = 3).
   -> each interval is represented by its prefix + a *hold-last-action* tail (zero-order hold).
3. A digit = one time step means log_M(budget) digits only cover ~10 steps.
   -> multi-scale life value: digit t is held for r_t steps, r_t = ceil(beta^t) growing geometrically
      so that the digits a uniform grid could resolve span half the horizon.  Fine near-term,
      coarse long-term control.  ("geo"; "fixed" = constant r; "1" = original one step per digit)
4. No reuse between consecutive decisions.
   -> warm start from Theorem 1: the next state's optimal life value is the shifted l' = {M l};
      the shifted previous best sequence is evaluated as an extra candidate.
5. Approximate SLP works because it *averages* (E0) and its estimates are noisy.
   -> quantile score-life: cost-to-go = mean of the best q-fraction of S samples (q = 1: mean,
      q -> 0: min), with common random numbers (same life values) for every action.
"""

from __future__ import annotations

import math

import numpy as np

from .envs import rollout_costs
from .slp import Controller, life_values_to_actions


# ---------------------------------------------------------------------------
# multi-scale encoding
# ---------------------------------------------------------------------------


def duration_schedule(N, M, budget, mode="geo"):
    """Steps each digit is held for. Returns an int array whose cumulative sum covers >= N."""
    D = max(1.0, math.log(budget) / math.log(M))
    if mode == "1":
        return np.ones(N, dtype=np.int64)
    if mode == "fixed":
        r = max(1, int(round(N / (2 * D))))
        return np.full(math.ceil(N / r), r, dtype=np.int64)
    # geometric: sum_{t < D} beta^t = N / 2
    target = N / 2.0
    lo, hi = 1.0, 4.0
    for _ in range(60):
        b = 0.5 * (lo + hi)
        s = sum(b**t for t in range(int(math.ceil(D))))
        lo, hi = (b, hi) if s < target else (lo, b)
    beta = max(1.0, lo)
    out, tot, t = [], 0, 0
    while tot < N:
        r = int(math.ceil(beta**t - 1e-9))
        out.append(r)
        tot += r
        t += 1
    return np.asarray(out, dtype=np.int64)


def prefixes_to_sequences(prefixes, N, durations, tail="hold", rng=None):
    """Expand digit prefixes into length-N action sequences.

    tail: "hold" repeats the last prefix digit, "zero" pads with action 0 (the dyadic left end point
    of the interval), "random" draws the remaining digits uniformly -- i.e. the sequence of a
    uniformly random life value inside the interval I(prefix) (requires rng and M via `M` below).
    """
    out = np.zeros((len(prefixes), N), dtype=np.int64)
    cum = np.concatenate([[0], np.cumsum(durations)])
    for k, p in enumerate(prefixes):
        d = len(p)
        n = int(min(cum[d], N))
        if d:
            out[k, :n] = np.repeat(np.asarray(p, dtype=np.int64), durations[:d])[:n]
        if n < N:
            if tail == "hold" and d:
                out[k, n:] = p[-1]
            elif isinstance(tail, tuple) and tail[0] == "random":
                M = tail[1]
                nd = len(durations) - d
                digs = rng.integers(0, M, nd)
                out[k, n:] = np.repeat(digs, durations[d:])[: N - n]
            else:
                out[k, n:] = 0
    return out


# ---------------------------------------------------------------------------
# hierarchical optimisation of S(., x) over l
# ---------------------------------------------------------------------------


class TreeOptimizer:
    def __init__(self, env, x, N, gamma, durations, tail="hold", rng=None):
        self.env, self.x, self.N, self.g, self.tail = env, x, N, gamma, tail
        self.dur = durations
        self.cum = np.concatenate([[0], np.cumsum(durations)])
        self.max_depth = int(np.searchsorted(self.cum, N))  # prefixes deeper than this are complete
        self.M = env.n_actions
        self.rng = rng or np.random.default_rng(0)
        self.n_evals = 0
        self.P, self.V, self.D, self.S, self.expanded = [], [], [], [], []
        self._tail = ("random", self.M) if tail == "random" else tail

    def _reuse_digit(self, i):
        """Digit d of node i's representative sequence: the child that contains it inherits it."""
        t = int(self.cum[self.D[i]])
        return int(self.S[i][t]) if t < self.N else 0

    def _eval(self, prefixes):
        seqs = prefixes_to_sequences(prefixes, self.N, self.dur, self._tail, self.rng)
        self.n_evals += len(prefixes)
        return seqs, rollout_costs(self.env, self.x, seqs, self.g)

    def _add(self, p, v, seq):
        self.P.append(p)
        self.V.append(float(v))
        self.D.append(len(p))
        self.S.append(seq)
        self.expanded.append(False)

    def _expand(self, idx):
        """Expand leaves idx (one batch of rollouts). Returns parent index of each new child."""
        new_p, parents = [], []
        for i in idx:
            self.expanded[i] = True
            p = self.P[i]
            ru = self._reuse_digit(i)
            self._add(p + (ru,), self.V[i], self.S[i])  # same representative sequence: no rollout
            for a in range(self.M):
                if a != ru:
                    new_p.append(p + (a,))
                    parents.append(i)
        if new_p:
            seqs, vals = self._eval(new_p)
            for p, v, q in zip(new_p, vals, seqs):
                self._add(p, v, q)
        return parents, new_p

    def _init(self):
        roots = [(a,) for a in range(self.M)]
        seqs, vals = self._eval(roots)
        for p, v, q in zip(roots, vals, seqs):
            self._add(p, v, q)

    def _leaf_mask(self):
        D = np.asarray(self.D)
        return (~np.asarray(self.expanded)) & (D < self.max_depth)

    def soo(self, budget, k=None):
        """SOO. In each sweep, at every depth h (shallow to deep), expand the best k leaves of depth h
        provided they are no worse than the best leaf expanded at a shallower depth in this sweep.
        k = 1 is Munos' SOO; k > 1 batches expansions (fewer, larger rollout batches) -- by default
        k is chosen so that a decision takes ~25 sweeps."""
        self._init()
        if k is None:
            k = max(1, int(round(budget / (self.M - 1) / 200)))
        while self.n_evals + (self.M - 1) <= budget:
            mask = self._leaf_mask()
            if not mask.any():
                break
            V, D = np.asarray(self.V), np.asarray(self.D)
            tie = self.rng.random(len(V))
            chosen, v_best = [], np.inf
            room = (budget - self.n_evals) // (self.M - 1)
            for h in np.unique(D[mask]):
                cand = np.flatnonzero(mask & (D == h))
                order = cand[np.lexsort((tie[cand], V[cand]))[:k]]
                take = [j for j in order if V[j] <= v_best][: room - len(chosen)]
                if take:
                    chosen += take
                    v_best = V[take[0]]
                if len(chosen) >= room:
                    break
            if not chosen:
                break
            self._expand(chosen)

    def bnb(self, budget, rounds=32):
        self._init()
        V = np.asarray(self.V)
        delta = float(V.max() - V.min()) + 1e-12
        K = max(1, math.ceil(budget / (rounds * (self.M - 1))))
        while self.n_evals + (self.M - 1) <= budget:
            mask = self._leaf_mask()
            if not mask.any():
                break
            V, D = np.asarray(self.V), np.asarray(self.D)
            lb = V - delta * self.g ** self.cum[D]
            lb[~mask] = np.inf
            k = min(K, (budget - self.n_evals) // (self.M - 1))
            order = np.lexsort((self.rng.random(len(lb)), lb))[:k]
            order = order[np.isfinite(lb[order])]
            if len(order) == 0:
                break
            parents, _ = self._expand(order)
            Vn = np.asarray(self.V)
            for i in np.unique(parents):
                kids = [j for j in range(len(self.P) - 1, -1, -1) if len(self.P[j]) == self.D[i] + 1
                        and self.P[j][:-1] == self.P[i]]
                sib = Vn[kids]
                delta = max(delta, float(sib.max() - sib.min()) / self.g ** self.cum[self.D[i]])

    def grid(self, budget):
        d = max(1, int(math.floor(math.log(budget) / math.log(self.M) + 1e-9)))
        d = min(d, self.max_depth)
        idx = np.arange(self.M**d)
        prefixes = [tuple(int((i // self.M ** (d - 1 - t)) % self.M) for t in range(d)) for i in idx]
        seqs, vals = self._eval(prefixes)
        for p, v, q in zip(prefixes, vals, seqs):
            self._add(p, v, q)

    def best(self):
        j = int(np.argmin(self.V))
        return self.S[j], self.V[j]


class SLPPlus(Controller):
    """SLP+ : hierarchical (SOO) minimisation of S over l, hold tail, multi-scale digits,
    Theorem-1 warm start."""

    def __init__(self, budget, N, gamma, M, optimizer="soo", durations="geo", tail="hold",
                 warm=True, name=None, tail_fine=None, portfolio=None):
        """tail: interval representative ("hold", "zero" or "random"); tail_fine: representative used
        by the portfolio's one-step-per-digit tree (defaults to tail)."""
        self.budget, self.N, self.gamma, self.tail = budget, N, gamma, tail
        self.tail_fine = tail if tail_fine is None else tail_fine
        self.portfolio = portfolio
        self.optimizer, self.warm = optimizer, warm
        self.dur = duration_schedule(N, M, budget, durations)
        self.name = name or "SLP+ (SOO, multi-scale, hold, warm)"
        self.prev = None

    def reset(self):
        self.prev = None

    def plan(self, env, x, rng):
        extra = None
        if self.warm and self.prev is not None:
            extra = np.append(self.prev[1:], self.prev[-1])[None, :]  # l' = {M l}  (Theorem 1)
        b = self.budget - (0 if extra is None else 1)
        if self.optimizer == "portfolio":
            seq, v, n = self._portfolio(env, x, rng, b)
        else:
            opt = TreeOptimizer(env, x, self.N, self.gamma, self.dur, self.tail, rng)
            getattr(opt, self.optimizer)(b)
            seq, v = opt.best()
            n = opt.n_evals
        if extra is not None:
            ve = float(rollout_costs(env, x, extra, self.gamma)[0])
            n += 1
            if ve < v:
                seq, v = extra[0], ve
        return seq, v, n

    def _portfolio(self, env, x, rng, b):
        """Split the budget over several encodings of l and keep the lowest S.

        Default (portfolio=None): SOO on the multi-scale tree, SOO on the one-step-per-digit tree, and
        uniformly random life values.  `portfolio` may instead list (durations, tail) trees, e.g.
        (("geo", "hold"), ("1", "hold"), ("1", "random")); the budget is split equally and any
        remainder goes to the last tree."""
        M = env.n_actions
        cands = []
        n_tot = 0
        if self.portfolio is not None:
            trees = list(self.portfolio)
            for i, (dm, tail) in enumerate(trees):
                durs = self.dur if dm == "geo" else duration_schedule(self.N, M, b, dm)
                opt = TreeOptimizer(env, x, self.N, self.gamma, durs, tail, rng)
                share = (b - n_tot) if i == len(trees) - 1 else int(b / len(trees))
                opt.soo(share)
                s_, v_ = opt.best()
                cands.append((v_, s_))
                n_tot += opt.n_evals
            v, seq = min(cands, key=lambda t: t[0])
            return seq, v, n_tot
        for durs, tail, share in ((self.dur, self.tail, 1 / 3),
                                  (duration_schedule(self.N, M, b, "1"), self.tail_fine, 1 / 3)):
            opt = TreeOptimizer(env, x, self.N, self.gamma, durs, tail, rng)
            opt.soo(int(b * share))
            s_, v_ = opt.best()
            cands.append((v_, s_))
            n_tot += opt.n_evals
        k = max(1, b - n_tot)
        seqs = life_values_to_actions(rng.uniform(0, 1, k), self.N, M)
        c = rollout_costs(env, x, seqs, self.gamma)
        j = int(np.argmin(c))
        cands.append((float(c[j]), seqs[j]))
        v, seq = min(cands, key=lambda t: t[0])
        return seq, v, n_tot + k

    def act(self, env, x, rng):
        seq, _, n = self.plan(env, x, rng)
        self.prev = seq
        return int(seq[0]), n * self.N


class SLPApproxPlus(Controller):
    """Quantile score-life with common random numbers:
    Q(a) = g(x,a) + gamma * mean of the best ceil(q n) values of S(l_i, f(x,a)), same l_i for all a."""

    def __init__(self, n, N, gamma, q=0.25, crn=True, name=None):
        self.n, self.N, self.gamma, self.q, self.crn = n, N, gamma, q, crn
        self.name = name or f"SLP-approx+ (quantile q={q}, CRN)"

    def act(self, env, x, rng):
        M = env.n_actions
        Xb = np.full(M, x, dtype=np.int64) if env.tabular else np.repeat(np.asarray(x)[None], M, 0)
        Xn, c, d = env.step(Xb, np.arange(M))
        seqs = life_values_to_actions(rng.uniform(0, 1, self.n), self.N, M)
        k = max(1, int(math.ceil(self.q * self.n)))
        Q = np.empty(M)
        for a in range(M):
            if d[a]:
                Q[a] = c[a]
                continue
            if not self.crn:
                seqs = life_values_to_actions(rng.uniform(0, 1, self.n), self.N, M)
            s = np.sort(rollout_costs(env, Xn[a], seqs, self.gamma))
            Q[a] = c[a] + self.gamma * s[:k].mean()
        return int(np.argmin(Q)), M * (self.n * self.N + 1)
