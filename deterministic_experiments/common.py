"""Shared configuration and closed-loop evaluation."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

from . import envs as E
from .baselines import GridVI, cartpole_linearisation, dlqr, policy_iteration, value_iteration
from .slp import CEM, RandomShooting, SLPApprox, SLPExact, TablePolicy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "deterministic")
FIGS = os.path.join(RESULTS, "figures")
os.makedirs(FIGS, exist_ok=True)


@dataclass
class EnvConfig:
    N: int  # planning horizon used by S(l, x) and by MPC baselines
    T: int  # closed-loop episode length
    grid: dict = field(default_factory=dict)  # GridVI spec (continuous envs)


CONFIGS = {
    "GridWorld": EnvConfig(N=60, T=60),
    "BusEngine": EnvConfig(N=80, T=300),
    "DoubleIntegrator": EnvConfig(
        N=100, T=150, grid=dict(lows=[-3, -3], highs=[3, 3], n_per_dim=[121, 121])
    ),
    "Pendulum": EnvConfig(
        N=100, T=200,
        grid=dict(lows=[-np.pi, -8], highs=[np.pi, 8], n_per_dim=[181, 161], periodic=[True, False]),
    ),
    "MountainCar": EnvConfig(
        N=200, T=200, grid=dict(lows=[-1.2, -0.07], highs=[0.6, 0.07], n_per_dim=[181, 181])
    ),
    "CartPole": EnvConfig(
        N=100, T=500,
        grid=dict(lows=[-2.4, -3.0, -0.21, -3.5], highs=[2.4, 3.0, 0.21, 3.5], n_per_dim=[19, 19, 25, 25]),
    ),
    # harder 4-D tasks: the grid DP reference is necessarily coarse (~2e5 cells)
    "Acrobot": EnvConfig(
        N=120, T=300,
        grid=dict(lows=[-np.pi, -np.pi, -4 * np.pi, -9 * np.pi], highs=[np.pi, np.pi, 4 * np.pi, 9 * np.pi],
                  n_per_dim=[25, 25, 19, 19], periodic=[True, True, False, False]),
    ),
    "CartPoleSwingUp": EnvConfig(
        N=100, T=200,
        grid=dict(lows=[-2.4, -4.0, -np.pi, -10.0], highs=[2.4, 4.0, np.pi, 10.0],
                  n_per_dim=[15, 15, 31, 31], periodic=[False, False, True, False]),
    ),
}


def make_env(name):
    return E.ALL_ENVS[name]()


_DP_CACHE = {}


def dp_solution(env_name):
    """Returns a dict with the DP policy (and V*) for an env. Cached per process."""
    if env_name in _DP_CACHE:
        return _DP_CACHE[env_name]
    env = make_env(env_name)
    out = {}
    if env.tabular:
        t0 = time.time()
        V, pi, Q, sweeps = value_iteration(env.T, env.C, env.gamma)
        out.update(V=V, pi=pi, Q=Q, vi_sweeps=sweeps, vi_time=time.time() - t0)
        t0 = time.time()
        _, pi_pi, it = policy_iteration(env.T, env.C, env.gamma)
        out.update(pi_pi=pi_pi, pi_iters=it, pi_time=time.time() - t0)
    else:
        g = GridVI(env, **CONFIGS[env_name].grid).solve()
        out.update(grid=g, vi_sweeps=g.sweeps, vi_time=g.solve_time, n_grid=g.S)
    _DP_CACHE[env_name] = out
    return out


def lqr_policy(env):
    if isinstance(env, E.DoubleIntegrator):
        K, _ = dlqr(env.Ad, env.Bd, env.Q * env.dt, np.array([[env.R * env.dt]]))
        f = env.forces

        def pol(x):
            u = float(-(K @ x)[0])
            return int(np.argmin(np.abs(f - u)))

        return pol, K
    if isinstance(env, E.CartPole):
        A, B = cartpole_linearisation(env)
        K, _ = dlqr(A, B, np.diag([1.0, 1.0, 10.0, 1.0]), np.array([[0.1]]))

        def pol(x):
            return int(float(-(K @ x)[0]) > 0)  # bang-bang quantisation of LQR force

        return pol, K
    return None, None


def make_controllers(env_name, J=10, include=None, dp=True):
    """All controllers at a matched per-decision simulation budget of (2^J+1) sequences."""
    env = make_env(env_name)
    cfg = CONFIGS[env_name]
    g, N, M = env.gamma, cfg.N, env.n_actions
    budget = 2**J + 1
    n_approx = max(3, budget // M)
    ctrls = [
        SLPExact(J, N, g, "gd_repo"),
        SLPExact(J, N, g, "nodes"),
        SLPApprox(n_approx, N, g, degree=2),
        SLPApprox(n_approx, N, g, use_poly=False),
        RandomShooting(budget, N, g),
        CEM(budget, N, g),
    ]
    if dp:
        sol = dp_solution(env_name)
        if env.tabular:
            ctrls.append(TablePolicy("Value iteration (exact DP)", lambda x, p=sol["pi"]: p[x]))
            ctrls.append(TablePolicy("Policy iteration (exact DP)", lambda x, p=sol["pi_pi"]: p[x]))
        else:
            ctrls.append(TablePolicy(f"Grid value iteration ({sol['n_grid']} pts)", sol["grid"].policy))
    pol, _ = lqr_policy(env)
    if pol is not None:
        ctrls.append(TablePolicy("LQR (quantised)", pol))
    if include is not None:
        ctrls = [c for c in ctrls if any(s in c.name for s in include)]
    return env, ctrls


def run_episode(env, ctrl, x0, T, seed):
    rng = np.random.default_rng(seed)
    if hasattr(ctrl, "reset"):
        ctrl.reset()
    x = np.array([x0]) if env.tabular else np.asarray(x0, float)[None]
    done = np.asarray(env.is_terminal(x), bool)
    disc, total_disc, total = 1.0, 0.0, 0.0
    sims, t_plan, steps = 0, 0.0, 0
    for t in range(T):
        if done[0]:
            break
        t0 = time.perf_counter()
        a, n_sim = ctrl.act(env, x[0], rng)
        t_plan += time.perf_counter() - t0
        sims += n_sim
        x, c, d = env.step(x, np.array([a]))
        total_disc += disc * c[0]
        total += c[0]
        disc *= env.gamma
        done = done | d
        steps += 1
    return dict(
        disc_cost=float(total_disc),
        total_cost=float(total),
        steps=steps,
        success=bool(env.success(x, done)[0]),
        sim_steps_per_decision=sims / max(steps, 1),
        plan_time_per_decision=t_plan / max(steps, 1),
        final_state=np.asarray(x[0]).tolist(),
    )


def save_json(obj, name):
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return path
