"""
E2 / E3: closed-loop (receding-horizon) control on deterministic environments.

  E2  (--mode compare): all methods incl. DP / LQR at a matched budget of 2^J+1 sequences
  E3  (--mode budget):  SLP vs shooting/CEM across budgets J in {4,6,8,10,12}

Usage:
  PYTHONPATH=. python -m deterministic_experiments.exp_closed_loop --mode compare
  PYTHONPATH=. python -m deterministic_experiments.exp_closed_loop --mode budget
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time

import numpy as np

from .common import CONFIGS, dp_solution, make_controllers, make_env, run_episode, save_json

ENVS = ["GridWorld", "BusEngine", "DoubleIntegrator", "Pendulum", "MountainCar", "CartPole"]
BUDGET_METHODS = ["Alg.3 GD", "exact min", "poly deg 2", "Random shooting", "CEM"]


def _task(args):
    env_name, J, ctrl_name, ep, x0, use_dp = args
    env, ctrls = make_controllers(env_name, J=J, dp=use_dp)
    ctrl = next(c for c in ctrls if c.name == ctrl_name)
    r = run_episode(env, ctrl, x0, CONFIGS[env_name].T, seed=1000 * ep + 7)
    r.update(env=env_name, J=J, method=ctrl_name, episode=ep, x0=np.asarray(x0).tolist())
    if env.tabular:
        r["V_star_x0"] = float(dp_solution(env_name)["V"][x0])
    return r


def build_tasks(mode, envs, episodes, Js):
    tasks = []
    for env_name in envs:
        env = make_env(env_name)
        X0 = env.sample_initial_states(episodes, np.random.default_rng(12345))
        for J in Js:
            use_dp = mode == "compare"
            _, ctrls = make_controllers(env_name, J=J, dp=False)
            names = [c.name for c in ctrls]
            if mode == "budget":
                names = [n for n in names if any(s in n for s in BUDGET_METHODS)]
            else:
                # DP / LQR controllers are created inside the worker (need dp=True)
                env_, ctrls_dp = make_controllers(env_name, J=J, dp=True)
                names = [c.name for c in ctrls_dp]
            for name in names:
                for ep in range(episodes):
                    x0 = X0[ep] if not env.tabular else int(X0[ep])
                    tasks.append((env_name, J, name, ep, x0, use_dp))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["compare", "budget"], default="compare")
    ap.add_argument("--envs", nargs="*", default=ENVS)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--J", type=int, nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    args = ap.parse_args()
    Js = args.J or ([10] if args.mode == "compare" else [4, 6, 8, 10, 12])
    tasks = build_tasks(args.mode, args.envs, args.episodes, Js)
    # longest tasks first for better load balancing
    tasks.sort(key=lambda t: -(2 ** t[1]) * CONFIGS[t[0]].N * CONFIGS[t[0]].T)
    print(f"{len(tasks)} episodes on {args.workers} workers", flush=True)
    t0 = time.time()
    results = []
    with mp.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_task, tasks, chunksize=1)):
            results.append(r)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(tasks)}  ({time.time() - t0:.0f}s)", flush=True)
    tag = "_".join(args.envs) if args.envs != ENVS else "all"
    path = save_json(
        dict(mode=args.mode, Js=Js, episodes=args.episodes, wall_time=time.time() - t0, results=results),
        f"closed_loop_{args.mode}_{tag}.json",
    )
    print("saved", path, f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
