# Deterministic benchmark: Score-life programming vs DP / optimal control

Experiments comparing Score-life programming (SLP, arXiv:2306.15029) with dynamic
programming and optimal-control baselines on **deterministic** environments.
The discussion of the results is in [`reports/deterministic_comparison.md`](../reports/deterministic_comparison.md),
and the auto-generated tables are in [`reports/deterministic_tables.md`](../reports/deterministic_tables.md).

## Layout

| File | Contents |
|---|---|
| `envs.py` | Batched deterministic envs (cost-minimisation convention): GridWorld, BusEngine (deterministic Rust bus engine), DoubleIntegrator, Pendulum, MountainCar, CartPole, CartPoleQuadratic. Dynamics match gymnasium exactly (tested). |
| `slp.py` | Vectorised port of the repo's SLP code: life value -> base-M action sequence, Faber–Schauder coefficients (Alg. 2), `Fractal` evaluation/gradient, Alg. 3 GD (repo and paper variants), Hölder fixed-point optimiser, quadratic approximate SLP (Alg. 4 / Eq. 31). Also random-shooting and CEM MPC. |
| `baselines.py` | Value iteration, policy iteration, finite-horizon DP, semi-Lagrangian grid value iteration, discrete LQR. |
| `common.py` | Per-env horizons, episode lengths and DP grids; controller factory at a matched budget; episode runner. |
| `exp_value_accuracy.py` | **E1**: how close min_l S(l,x) gets to J*(x), compared against exact DP on the tabular envs. |
| `exp_closed_loop.py` | **E2** (`--mode compare`): closed-loop comparison of all methods. **E3** (`--mode budget`): budget sweep. |
| `exp_fractal.py` | **E4**: how well the optimisers minimise the fractal (Faber–Schauder) expansion. **E5**: roughness of S vs γ. |
| `make_report.py` | Figures (`results/deterministic/figures`) and the markdown tables. |

## Reproduce

```bash
pip install numpy scipy matplotlib gymnasium pytest
export PYTHONPATH=.
python -m pytest tests/test_deterministic.py           # checks equivalence with the repo's Fractal class & gymnasium dynamics
python -m deterministic_experiments.exp_value_accuracy # E1  (~2 min)
python -m deterministic_experiments.exp_closed_loop --mode compare   # E2 (~20 min on 4 cores)
python -m deterministic_experiments.exp_closed_loop --mode budget    # E3 (~1 h on 4 cores)
python -m deterministic_experiments.exp_fractal        # E4 + E5 (~10 min)
python -m deterministic_experiments.make_report
```

Raw results (JSON) are written to `results/deterministic/`.

## Budget matching

Every planner gets the same number of simulated action sequences per decision,
`2^J + 1`, each of horizon N:
- exact SLP uses them to evaluate S at the dyadic points `i / 2^J`;
- approximate SLP evaluates `(2^J + 1) / M` uniform samples for each of the M successor states;
- random shooting and CEM evaluate the same number of sequences.
