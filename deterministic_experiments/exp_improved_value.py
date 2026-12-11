"""I3: value accuracy (as E1) of the improved optimisers on the tabular envs vs exact DP."""

import numpy as np

from .common import CONFIGS, dp_solution, make_env, save_json
from .slp_plus import SLPPlus, TreeOptimizer, duration_schedule

JS = [2, 4, 6, 8, 10, 12]


def main():
    rows = []
    for name in ["GridWorld", "BusEngine"]:
        env = make_env(name)
        N, g, M = CONFIGS[name].N, env.gamma, env.n_actions
        V, Q = dp_solution(name)["V"], dp_solution(name)["Q"]
        for x in env.valid_states:
            x = int(x)
            opt_a = set(np.flatnonzero(Q[x] <= V[x] + 1e-9).tolist())
            for J in JS:
                B = 2**J + 1
                rec = dict(env=name, x=x, J=J, V_star=float(V[x]))
                for key, mk in [
                    ("soo_1", lambda: ("soo", "1")),
                    ("soo_geo", lambda: ("soo", "geo")),
                    ("grid_geo", lambda: ("grid", "geo")),
                ]:
                    o, dmode = mk()
                    vals, oks = [], []
                    for s in range(3):
                        t = TreeOptimizer(env, x, N, g, duration_schedule(N, M, B, dmode), "hold",
                                          np.random.default_rng(1000 * x + 10 * J + s))
                        getattr(t, o)(B)
                        seq, v = t.best()
                        vals.append(v)
                        oks.append(int(seq[0]) in opt_a)
                    rec[key] = float(np.mean(vals))
                    rec[key + "_ok"] = float(np.mean(oks))
                vals, oks = [], []
                for s in range(3):
                    c = SLPPlus(B, N, g, M, optimizer="portfolio", warm=False)
                    seq, v, _ = c.plan(env, x, np.random.default_rng(1000 * x + 10 * J + s))
                    vals.append(v)
                    oks.append(int(seq[0]) in opt_a)
                rec["portfolio"], rec["portfolio_ok"] = float(np.mean(vals)), float(np.mean(oks))
                rows.append(rec)
        print(name, "done", flush=True)
    print("saved", save_json(dict(Js=JS, rows=rows), "improved_value_accuracy.json"))


if __name__ == "__main__":
    main()
