"""
I1 / I2: evaluation of the improved algorithms (slp_plus.py) with per-component ablations.

Same initial states, seeds, horizons and budget (2^J + 1 sequences / decision) as E2, so the
baseline rows of results/deterministic/closed_loop_compare_all.json can be compared directly.

  I1 (--mode ablation): J = 10, all variants, 20 initial states
  I2 (--mode budget):   J in {4, 6, 8, 10}, main variants, 10 initial states

Usage:  PYTHONPATH=. python -m deterministic_experiments.exp_improvements --mode ablation
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time

import numpy as np

from .common import CONFIGS, dp_solution, make_env, run_episode, save_json
from .slp_plus import SLPApproxPlus, SLPPlus

ENVS = ["GridWorld", "BusEngine", "DoubleIntegrator", "Pendulum", "MountainCar", "CartPole"]


def variants(env, J):
    N, g, M = CONFIGS[env.name].N, env.gamma, env.n_actions
    B = 2**J + 1
    n = max(3, B // M)
    return {
        "SLP+ portfolio (full)": lambda: SLPPlus(B, N, g, M, optimizer="portfolio"),
        "SLP+ SOO multi-scale": lambda: SLPPlus(B, N, g, M, optimizer="soo"),
        "  - one step per digit": lambda: SLPPlus(B, N, g, M, optimizer="soo", durations="1"),
        "  - uniform grid (no tree search)": lambda: SLPPlus(B, N, g, M, optimizer="grid"),
        "  - Hoelder B&B (estimated constant)": lambda: SLPPlus(B, N, g, M, optimizer="bnb"),
        "  - no warm start": lambda: SLPPlus(B, N, g, M, optimizer="soo", warm=False),
        "  - zero tail": lambda: SLPPlus(B, N, g, M, optimizer="soo", tail="zero"),
        "SLP-approx+ (q=0.25, CRN)": lambda: SLPApproxPlus(n, N, g, q=0.25),
        "  - no CRN": lambda: SLPApproxPlus(n, N, g, q=0.25, crn=False),
        "  - q=1 (mean)": lambda: SLPApproxPlus(n, N, g, q=1.0),
        "  - q=0.05": lambda: SLPApproxPlus(n, N, g, q=0.05),
    }


MAIN = ["SLP+ portfolio (full)", "SLP+ SOO multi-scale", "SLP-approx+ (q=0.25, CRN)"]


def _task(args):
    env_name, J, vname, ep, x0 = args
    env = make_env(env_name)
    ctrl = variants(env, J)[vname]()
    ctrl.name = vname
    r = run_episode(env, ctrl, x0, CONFIGS[env_name].T, seed=1000 * ep + 7)  # same seeds as E2
    r.update(env=env_name, J=J, method=vname, episode=ep, x0=np.asarray(x0).tolist())
    if env.tabular:
        r["V_star_x0"] = float(dp_solution(env_name)["V"][x0])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ablation", "budget"], default="ablation")
    ap.add_argument("--envs", nargs="*", default=ENVS)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    args = ap.parse_args()
    eps = args.episodes or (20 if args.mode == "ablation" else 10)
    Js = [10] if args.mode == "ablation" else [4, 6, 8, 10]
    tasks = []
    for e in args.envs:
        env = make_env(e)
        if env.tabular:
            dp_solution(e)  # cache before fork
        X0 = env.sample_initial_states(eps, np.random.default_rng(12345))  # same as E2/E3
        for J in Js:
            names = list(variants(env, J)) if args.mode == "ablation" else MAIN
            for v in names:
                for ep in range(eps):
                    tasks.append((e, J, v, ep, int(X0[ep]) if env.tabular else X0[ep]))
    tasks.sort(key=lambda t: -(2 ** t[1]) * CONFIGS[t[0]].N * CONFIGS[t[0]].T * (3 if "approx" not in t[2] else 1))
    print(f"{len(tasks)} episodes on {args.workers} workers", flush=True)
    t0, results = time.time(), []
    with mp.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_task, tasks, chunksize=1)):
            results.append(r)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(tasks)}  ({time.time() - t0:.0f}s)", flush=True)
    path = save_json(dict(mode=args.mode, Js=Js, episodes=eps, wall_time=time.time() - t0, results=results),
                     f"improvements_{args.mode}.json")
    print("saved", path, f"in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
