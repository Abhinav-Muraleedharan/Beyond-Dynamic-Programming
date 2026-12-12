"""
F1 / F2: final benchmark of the paper's SLP algorithms, the improved SLP+ and a broad set of
planning / control baselines on 8 deterministic environments, at a matched simulation budget.

  F1 (--mode main):   J = 10 (1025 rollouts of horizon N per decision), 50 initial states
  F2 (--mode budget): J in {4, 6, 8}, first 20 F1 initial states, main methods only
                      (the J = 10 point is taken from F1: same states, same seeds)
  posthoc:            J = 10, 50 states, the post-hoc sensitivity row only

Results are written per environment to results/deterministic/final/<mode>_<env>.json, so the
run can be resumed (existing files are skipped unless --force).

Usage:  PYTHONPATH=. python -m deterministic_experiments.exp_final --mode main [--envs ...]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from . import planners as P
from .common import CONFIGS, RESULTS, dp_solution, lqr_policy, make_env, run_episode
from .slp import CEM, RandomShooting, SLPApprox, SLPExact, TablePolicy
from .slp_plus import SLPApproxPlus, SLPPlus

OUT = os.path.join(RESULTS, "final")
os.makedirs(OUT, exist_ok=True)

ENVS = ["GridWorld", "BusEngine", "DoubleIntegrator", "Pendulum", "MountainCar", "CartPole",
        "Acrobot", "CartPoleSwingUp"]

# final SLP+ configuration (chosen from the I1 ablation and the GridWorld study; see report)
SLP_PLUS_KW = dict(optimizer="portfolio", durations="geo", tail="hold", tail_fine="random")

SLP_OURS = "SLP+ (ours)"
# post-hoc sensitivity row (added after the BusEngine F1 result; NOT used for any claim of the main row):
# the portfolio with the best worst-case regret in config_selection.md
POSTHOC = "SLP+ triple portfolio (ours, post-hoc)"
POSTHOC_KW = dict(optimizer="portfolio", portfolio=(("geo", "hold"), ("1", "hold"), ("1", "random")))
MAIN_BUDGET = [SLP_OURS, "SLP-approx+ (ours)", "SLP-exact, node min (paper)", "Random shooting",
               "CEM + warm start", "MPPI", "OPD", "MCTS (UCT)"]


def methods(env, J):
    cfg = CONFIGS[env.name]
    N, g, M = cfg.N, env.gamma, env.n_actions
    B = 2**J + 1
    n = max(3, B // M)
    m = {
        "SLP-exact, Alg.3 GD (paper)": lambda: SLPExact(J, N, g, "gd_repo"),
        "SLP-exact, node min (paper)": lambda: SLPExact(J, N, g, "nodes"),
        "SLP-approx, quadratic (paper)": lambda: SLPApprox(n, N, g, degree=2),
        SLP_OURS: lambda: SLPPlus(B, N, g, M, **SLP_PLUS_KW),
        POSTHOC: lambda: SLPPlus(B, N, g, M, **POSTHOC_KW),
        "SLP-approx+ (ours)": lambda: SLPApproxPlus(n, N, g, q=0.25),
        "Random shooting": lambda: RandomShooting(B, N, g),
        "Random shooting + warm start": lambda: P.RandomShootingWarm(B, N, g),
        "CEM": lambda: CEM(B, N, g),
        "CEM + warm start": lambda: P.CEMWarm(B, N, g),
        "MPPI": lambda: P.MPPIDiscrete(B, N, g),
        "OPD": lambda: P.OPD(B * N, g),
        "MCTS (UCT)": lambda: P.UCT(B * N, N, g),
    }
    if hasattr(env, "step_u"):
        m["iLQR (quantised)"] = lambda: P.ILQR(N, g)
    return m


def reference_methods(env):
    """Budget-free references: DP (exact or grid) and LQR where available."""
    out = {}
    sol = dp_solution(env.name)
    if env.tabular:
        out["DP (value iteration)"] = lambda: TablePolicy("DP", lambda x, p=sol["pi"]: p[x])
    else:
        out[f"DP (grid VI, {sol['n_grid']} cells)"] = lambda: TablePolicy("DP", sol["grid"].policy)
    pol, _ = lqr_policy(env)
    if pol is not None:
        out["LQR (quantised)"] = lambda: TablePolicy("LQR", pol)
    return out


def _task(args):
    env_name, J, mname, ep, x0 = args
    env = make_env(env_name)
    facs = {**methods(env, J), **reference_methods(env)}
    ctrl = facs[mname]()
    r = run_episode(env, ctrl, x0, CONFIGS[env_name].T, seed=1000 * ep + 7)
    r.update(env=env_name, J=J, method=mname, episode=ep, x0=np.asarray(x0).tolist())
    if env.tabular:
        r["V_star_x0"] = float(dp_solution(env_name)["V"][x0])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["main", "budget", "posthoc"], default="main")
    ap.add_argument("--envs", nargs="*", default=ENVS)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    eps = args.episodes or (20 if args.mode == "budget" else 50)
    # F2: J = 10 is not re-run -- it is identical to F1 on the first 20 states (same states and seeds)
    Js = [4, 6, 8] if args.mode == "budget" else [10]
    for e in args.envs:
        path = os.path.join(OUT, f"{args.mode}_{e}.json")
        if os.path.exists(path) and not args.force:
            print(f"skip {e} (exists)", flush=True)
            continue
        env = make_env(e)
        t0 = time.time()
        dp_solution(e)  # solve (and cache) before forking the workers
        print(f"{e}: DP reference solved in {time.time() - t0:.0f}s", flush=True)
        X0 = env.sample_initial_states(50, np.random.default_rng(12345))[:eps]  # F2 = first 20 F1 states
        tasks = []
        for J in Js:
            names = [n for n in methods(env, J) if n != POSTHOC]
            if args.mode == "budget":
                names = [n for n in names if n in MAIN_BUDGET]
            elif args.mode == "posthoc":
                names = [POSTHOC]
            elif J == Js[0]:
                names += list(reference_methods(env))
            if args.methods:
                names = [n for n in names if n in args.methods]
            for mname in names:
                for ep in range(eps):
                    tasks.append((e, J, mname, ep, int(X0[ep]) if env.tabular else X0[ep]))
        # resume: episodes already in the per-episode journal (survives container restarts) are skipped
        journal = os.path.join(OUT, f"{args.mode}_{e}.partial.jsonl")
        res = []
        if os.path.exists(journal):
            with open(journal) as f:
                for line in f:
                    try:
                        res.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # truncated last line from an interrupted write
            done = {(r["method"], r["J"], r["episode"]) for r in res}
            tasks = [t for t in tasks if (t[2], t[1], t[3]) not in done]
            print(f"{e}: resuming, {len(res)} episodes already done", flush=True)
        # longest tasks first for better load balance
        tasks.sort(key=lambda t: (t[2].startswith("DP") or t[2].startswith("LQR"), -t[1]))
        print(f"{e}: {len(tasks)} episodes on {args.workers} workers", flush=True)
        t0 = time.time()
        with mp.Pool(args.workers) as pool, open(journal, "a") as jf:
            for i, r in enumerate(pool.imap_unordered(_task, tasks, chunksize=1)):
                res.append(r)
                jf.write(json.dumps(r) + "\n")
                jf.flush()
                if (i + 1) % 100 == 0:
                    print(f"  {e} {i + 1}/{len(tasks)}  ({time.time() - t0:.0f}s)", flush=True)
        with open(path, "w") as f:
            json.dump(dict(mode=args.mode, env=e, Js=Js, episodes=eps, wall_time=time.time() - t0,
                           slp_plus_config=SLP_PLUS_KW, results=res), f)
        os.remove(journal)
        print(f"saved {path} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
