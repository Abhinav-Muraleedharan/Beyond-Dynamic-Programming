"""
E4: how well do the fractal-function optimisers of the repo find min_l of the
    Faber-Schauder expansion?  (Alg. 3 GD [repo / paper variants], multistart GD,
    Hoelder fixed-point, exact node minimum) -- and how much does refining the
    dyadic grid (J -> 16) improve on J = 10 (i.e. is the 'fractal' fine structure useful)?
E5: roughness of S(l, x) vs discount factor (paper Fig. 5: "oscillations increase with gamma"),
    measured by an empirical Hoelder exponent, and the resulting success rate of Alg. 3.
"""

from __future__ import annotations

import time

import numpy as np

from .common import CONFIGS, make_env, save_json
from .envs import CartPoleQuadratic
from .slp import faber_schauder

E4_ENVS = ["GridWorld", "BusEngine", "DoubleIntegrator", "Pendulum", "MountainCar", "CartPole"]
OPTS = ["gd_repo", "gd_paper", "gd_multistart", "holder", "nodes"]


def run_e4(n_states=30, J=10, J_fine=16):
    rows = []
    for env_name in E4_ENVS:
        env = make_env(env_name)
        N, g = CONFIGS[env_name].N, env.gamma
        X0 = env.sample_initial_states(n_states, np.random.default_rng(7))
        for k, x in enumerate(X0):
            x = int(x) if env.tabular else x
            fs = faber_schauder(env, x, J, N, g)
            fine = faber_schauder(env, x, J_fine, N, g).node_values
            lo, hi = fs.node_values.min(), fs.node_values.max()
            rng_ = max(hi - lo, 1e-12)
            rec = dict(env=env_name, state=k, node_min=float(lo), node_max=float(hi),
                       fine_min=float(fine.min()), fine_gain=float((lo - fine.min()) / rng_),
                       # fraction of the l-axis on which S is (numerically) constant
                       flat_frac=float(np.mean(np.isclose(np.diff(fine), 0.0))))
            for opt in OPTS:
                vs, ts, nf, ng = [], [], [], []
                for s in range(5 if opt != "holder" and opt != "nodes" else 1):
                    rng = np.random.default_rng(100 * k + s)
                    fs.n_f_evals = fs.n_grad_evals = 0
                    t0 = time.perf_counter()
                    if opt == "nodes":
                        l, v = fs.argmin_nodes()
                    elif opt == "holder":
                        l, v = fs.holder_minimize()
                    else:
                        l, v = getattr(fs, opt)(rng)
                    ts.append(time.perf_counter() - t0)
                    vs.append(v)
                    nf.append(fs.n_f_evals)
                    ng.append(fs.n_grad_evals)
                gaps = (np.array(vs) - lo) / rng_
                rec[f"{opt}_gap"] = float(np.mean(gaps))
                rec[f"{opt}_hit"] = float(np.mean(gaps < 1e-3))
                rec[f"{opt}_time"] = float(np.mean(ts))
                rec[f"{opt}_evals"] = float(np.mean(nf) + np.mean(ng))
            rows.append(rec)
        print("E4", env_name, "done", flush=True)
    return rows


def holder_exponent(vals):
    """Empirical Hoelder exponent from dyadic oscillations: osc(2^-k) ~ 2^{-alpha k}."""
    n = len(vals) - 1
    J = int(np.log2(n))
    ks, osc = [], []
    for k in range(2, J - 1):
        step = n // 2**k
        segs = np.stack([vals[i * step : (i + 1) * step + 1] for i in range(2**k)])
        o = (segs.max(1) - segs.min(1)).mean()
        if o > 0:
            ks.append(k)
            osc.append(o)
    if len(ks) < 3:
        return np.nan, ks, osc
    slope = np.polyfit(ks, np.log2(osc), 1)[0]
    return float(-slope), ks, osc


def run_e5(J=14, gd_trials=200):
    env = CartPoleQuadratic()
    x = np.array([0.5, 0.0, 0.0, 0.0])  # the state used in the repo's Monte-Carlo figures
    rows, curves = [], {}
    for gamma in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
        N = int(min(np.ceil(np.log(1e-4) / np.log(gamma)), 300))
        fs = faber_schauder(env, x, J, N, gamma)
        vals = fs.node_values
        alpha, ks, osc = holder_exponent(vals)
        fs10 = faber_schauder(env, x, 10, N, gamma)
        lo, hi = fs10.node_values.min(), fs10.node_values.max()
        rng = np.random.default_rng(0)
        gaps = np.array([(fs10.gd_repo(rng)[1] - lo) / (hi - lo) for _ in range(gd_trials)])
        # number of strict local minima on the level-10 grid
        v = fs10.node_values
        n_locmin = int(np.sum((v[1:-1] < v[:-2]) & (v[1:-1] < v[2:])))
        rows.append(dict(gamma=gamma, N=N, holder_alpha=alpha, gd_hit=float(np.mean(gaps < 1e-3)),
                         gd_gap=float(gaps.mean()), n_local_minima=n_locmin,
                         S_min=float(vals.min()), S_max=float(vals.max())))
        curves[str(gamma)] = vals[:: 2 ** (J - 12)].tolist()
        print("E5 gamma", gamma, rows[-1], flush=True)
    return rows, curves


def main():
    e5, curves = run_e5()
    e4 = run_e4()
    print("saved", save_json(dict(e4=e4, e5=e5, e5_curves=curves), "fractal_study.json"))


if __name__ == "__main__":
    main()
