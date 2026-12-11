"""
E1: accuracy of Score-life estimates of the optimal value J*(x) = min_l S(l, x)  (Eq. 19)
against exact dynamic programming on tabular deterministic environments.

For every state x and budget J (2^J + 1 evaluations of S):
  FS exact-min     min of the truncated Faber-Schauder expansion (= best dyadic node)
  FS + Alg.3 GD    repo gradient descent on the expansion; report model value AND the true
                   cost S(l*, x) of the action sequence encoded by l*
  FS + Hoelder     repo fixed-point (Hoelder) optimiser
  Poly (Alg. 4)    min_l of a quadratic fitted to 2^J+1 uniform samples of S
  Random / CEM     best of 2^J+1 random / CEM-optimised sequences (same budget)
References: J*(x) by value iteration, J_N*(x) by finite-horizon DP (best possible for horizon N).
"""

from __future__ import annotations

import numpy as np

from .baselines import finite_horizon_dp
from .common import CONFIGS, dp_solution, make_env, save_json
from .envs import rollout_costs
from .slp import approx_cost_to_go, faber_schauder, first_action, score_life

JS = [2, 4, 6, 8, 10, 12]
SEEDS = 3


def cem_best(env, x, budget, N, gamma, rng, iters=4, elite_frac=0.1, alpha=0.8):
    M = env.n_actions
    pop = budget // iters
    n_el = max(2, int(elite_frac * pop))
    P = np.full((N, M), 1.0 / M)
    best_c, best_a = np.inf, 0
    for _ in range(iters):
        u = rng.random((pop, N, 1))
        seqs = (u > np.cumsum(P, axis=1)[None]).sum(-1).clip(0, M - 1)
        c = rollout_costs(env, x, seqs, gamma)
        k = np.argsort(c)[:n_el]
        if c[k[0]] < best_c:
            best_c, best_a = float(c[k[0]]), int(seqs[k[0], 0])
        freq = np.stack([(seqs[k] == a).mean(0) for a in range(M)], 1)
        P = alpha * freq + (1 - alpha) * P
    return best_c, best_a


def run_env(env_name):
    env = make_env(env_name)
    N, g, M = CONFIGS[env_name].N, env.gamma, env.n_actions
    sol = dp_solution(env_name)
    V, Q = sol["V"], sol["Q"]
    VN = finite_horizon_dp(env.T, env.C, g, N)
    rows = []
    for x in env.valid_states:
        x = int(x)
        opt_actions = set(np.flatnonzero(Q[x] <= V[x] + 1e-9).tolist())
        for J in JS:
            budget = 2**J + 1
            fs = faber_schauder(env, x, J, N, g)
            l, v = fs.argmin_nodes()
            rec = dict(env=env_name, x=x, J=J, budget=budget, V_star=float(V[x]), V_N=float(VN[x]))
            rec["fs_min"] = v
            rec["fs_min_act_ok"] = first_action(l, M) in opt_actions
            vals = {k: [] for k in ["gd_model", "gd_true", "gd_ok", "hold_model", "hold_true", "hold_ok",
                                    "poly", "poly_samplemin", "rs", "rs_ok", "cem", "cem_ok"]}
            for s in range(SEEDS):
                rng = np.random.default_rng(1000 * x + 10 * J + s)
                l, vm = fs.gd_repo(rng)
                vals["gd_model"].append(vm)
                vals["gd_true"].append(float(score_life(env, x, [l], N, g)[0]))
                vals["gd_ok"].append(first_action(l, M) in opt_actions)
                vp, vmin = approx_cost_to_go(env, x, budget, N, g, rng)
                vals["poly"].append(vp)
                vals["poly_samplemin"].append(vmin)
                seqs = rng.integers(0, M, size=(budget, N))
                c = rollout_costs(env, x, seqs, g)
                vals["rs"].append(float(c.min()))
                vals["rs_ok"].append(int(seqs[np.argmin(c), 0]) in opt_actions)
                cb, ca = cem_best(env, x, budget, N, g, rng)
                vals["cem"].append(cb)
                vals["cem_ok"].append(ca in opt_actions)
            if J <= 10:  # Hoelder optimiser is deterministic and slow-ish
                l, vm = fs.holder_minimize()
                vals["hold_model"].append(vm)
                vals["hold_true"].append(float(score_life(env, x, [l], N, g)[0]))
                vals["hold_ok"].append(first_action(l, M) in opt_actions)
            for k, v in vals.items():
                rec[k] = float(np.mean(v)) if v else None
            rows.append(rec)
        print(env_name, "state", x, "done", flush=True)
    return rows


def main():
    rows = []
    for e in ["GridWorld", "BusEngine"]:
        rows += run_env(e)
    print("saved", save_json(dict(Js=JS, seeds=SEEDS, rows=rows), "value_accuracy.json"))


if __name__ == "__main__":
    main()
