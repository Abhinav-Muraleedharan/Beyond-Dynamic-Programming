# Deterministic benchmark: Score-life programming vs DP / optimal control

Experiments comparing Score-life programming (SLP, arXiv:2306.15029) with dynamic
programming and optimal-control baselines on **deterministic** environments.
The discussion of the results is in [`reports/deterministic_comparison.md`](../reports/deterministic_comparison.md),
and the auto-generated tables are in [`reports/deterministic_tables.md`](../reports/deterministic_tables.md).

## Layout

| File | Contents |
|---|---|
| `envs.py` | Batched deterministic envs (cost-minimisation convention): GridWorld, BusEngine (deterministic Rust bus engine), DoubleIntegrator, Pendulum, MountainCar, CartPole, CartPoleQuadratic, Acrobot, CartPoleSwingUp. Dynamics match gymnasium exactly (tested). |
| `slp.py` | Vectorised port of the repo's SLP code: life value -> base-M action sequence, Faber–Schauder coefficients (Alg. 2), `Fractal` evaluation/gradient, Alg. 3 GD (repo and paper variants), Hölder fixed-point optimiser, quadratic approximate SLP (Alg. 4 / Eq. 31). Also random-shooting and CEM MPC. |
| `baselines.py` | Value iteration, policy iteration, finite-horizon DP, semi-Lagrangian grid value iteration, discrete LQR. |
| `common.py` | Per-env horizons, episode lengths and DP grids; controller factory at a matched budget; episode runner. |
| `exp_value_accuracy.py` | **E1**: how close min_l S(l,x) gets to J*(x), compared against exact DP on the tabular envs. |
| `exp_closed_loop.py` | **E2** (`--mode compare`): closed-loop comparison of all methods. **E3** (`--mode budget`): budget sweep. |
| `exp_fractal.py` | **E4**: how well the optimisers minimise the fractal (Faber–Schauder) expansion. **E5**: roughness of S vs γ. |
| `exp_paper_repro.py` | **E0**: reproduction of the paper's CartPole experiment (γ = 0.8). |
| `slp_plus.py` | **Improved SLP (SLP+)**: SOO / Hölder branch-and-bound tree search over life-value intervals, multi-scale digit durations, hold-last-action tail, Theorem-1 warm start, encoding portfolio; SLP-approx+ (quantile score-life with common random numbers). Discussion: [`reports/slp_improvements.md`](../reports/slp_improvements.md). |
| `exp_improvements.py` | **I1** (`--mode ablation`): SLP+ variants and per-component ablations. **I2** (`--mode budget`): budget sweep of the main variants. |
| `exp_improved_value.py` | **I3**: open-loop value accuracy of the SLP+ optimisers against exact DP. |
| `planners.py` | Extra baselines for the final benchmark: warm-started random shooting and CEM, categorical MPPI, OPD (Hren & Munos 2008), batched UCT (MCTS), iLQR (continuous relaxation, quantised execution). |
| `exp_final.py` | **Final benchmark**: F1 (`--mode main`, J = 10, 50 states, 8 envs, including the held-out Acrobot and CartPoleSwingUp), the post-hoc row (`--mode posthoc`) and F2 (`--mode budget`, J = 4/6/8). Resumable through per-episode journals. |
| `make_final_report.py` | Bootstrap CIs, Holm-corrected paired Wilcoxon tests, mean ranks, and the F1/F2 figures. Writes [`reports/final_benchmark_tables.md`](../reports/final_benchmark_tables.md); the discussion is in [`reports/final_results.md`](../reports/final_results.md). |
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
python -m deterministic_experiments.exp_paper_repro    # E0
python -m deterministic_experiments.exp_improvements --mode ablation   # I1 (~95 min on 4 cores)
python -m deterministic_experiments.exp_improvements --mode budget     # I2
python -m deterministic_experiments.exp_improved_value                 # I3
python -m deterministic_experiments.make_report
python -m deterministic_experiments.exp_final --mode main      # F1 final benchmark (~6 h on 4 cores)
python -m deterministic_experiments.exp_final --mode posthoc   # post-hoc sensitivity row
python -m deterministic_experiments.exp_final --mode budget    # F2 budget sweep (~2 h)
python -m deterministic_experiments.make_final_report
```

Raw results (JSON) are written to `results/deterministic/`.

## Budget matching

Every planner gets the same number of simulated action sequences per decision,
`2^J + 1`, each of horizon N:
- exact SLP uses them to evaluate S at the dyadic points `i / 2^J`;
- approximate SLP evaluates `(2^J + 1) / M` uniform samples for each of the M successor states;
- random shooting and CEM evaluate the same number of sequences;
- SLP+ spends the same number of rollouts on tree expansions (plus the warm-start candidate, which is counted).
