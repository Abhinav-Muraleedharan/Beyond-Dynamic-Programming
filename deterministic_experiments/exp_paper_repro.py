"""
E0: reproduce the paper's CartPole results (BDP Sec. 5.2) in its own setting (gamma = 0.8),
and add baselines at the same budget.
Paper: exact SLP (FS + Alg.3) stabilises for ~16 steps; quadratic approximate SLP balances 500 steps.
"""

import numpy as np

from .common import make_env, run_episode, save_json
from .slp import CEM, MeanRollout, RandomShooting, SLPApprox, SLPExact


def main(episodes=20, gamma=0.8, N=30, J=10):
    env = make_env("CartPole")
    X0 = env.sample_initial_states(episodes, np.random.default_rng(2024))
    budget = 2**J + 1
    ctrls = [
        SLPExact(J, N, gamma, "gd_repo"),
        SLPExact(J, N, gamma, "nodes"),
        SLPApprox(budget // 2, N, gamma, degree=2),
        SLPApprox(16, N, gamma, degree=2),  # small-sample variant
        RandomShooting(budget, N, gamma),
        CEM(budget, N, gamma),
        MeanRollout(budget // 2, N, gamma),
    ]
    ctrls[3].name = "SLP-approx (poly deg 2, n=16)"
    rows = []
    for c in ctrls:
        steps = [run_episode(env, c, x, 500, i)["steps"] for i, x in enumerate(X0)]
        rows.append(dict(method=c.name, steps=steps, mean=float(np.mean(steps)),
                         success=float(np.mean(np.array(steps) == 500))))
        print(f"{c.name:40s} mean steps {np.mean(steps):6.1f}  success {np.mean(np.array(steps) == 500):.0%}", flush=True)
    save_json(dict(gamma=gamma, N=N, J=J, episodes=episodes, rows=rows), "paper_repro_cartpole.json")


if __name__ == "__main__":
    main()
