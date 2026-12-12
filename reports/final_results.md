# SLP+ final benchmark: results for the paper

This is the definitive benchmark of Score-life programming (SLP) with the improvements from
`reports/slp_improvements.md` (SLP+), against dynamic-programming, sampling-MPC, tree-search and
gradient-based optimal-control baselines on 8 deterministic environments.

* Generated tables (every number below comes from them): [`final_benchmark_tables.md`](final_benchmark_tables.md)
* Figures: `results/deterministic/figures/f1_main.png` (F1) and `f2_budget.png` (F2)
* Raw results: `results/deterministic/final/*.json`, which hold one record per episode
* Code: `deterministic_experiments/exp_final.py` (runner), `planners.py` (new baselines),
  `slp_plus.py` (SLP+) and `make_final_report.py` (statistics and figures)

## 1. Protocol

**Environments.**
* GridWorld and BusEngine: tabular, with exact J* from value iteration.
* DoubleIntegrator: LQR-solvable.
* Pendulum, MountainCar and CartPole: gymnasium dynamics, tested equal to gymnasium.
* Acrobot: gymnasium "book" dynamics, RK4, sparse cost until the tip is above the bar.
* CartPoleSwingUp: start hanging down, cost 1 − cos θ + 0.05x² + 5·10⁻⁴u², walls at ±2.4.

**Held out.** Acrobot and CartPoleSwingUp were added *after* the SLP+ configuration was frozen. They
were never used for any design or tuning decision.

**Budget.** Every planner gets (2^J + 1)·N simulated transitions per decision, with J = 10 in F1.
Two methods spend fewer than that:
* MCTS stops at 2^J + 1 iterations, so on short-horizon tasks it uses fewer transitions. The
  "sims / decision" column shows this.
* iLQR converges in far fewer transitions.

The quantity reported is the closed-loop discounted cost over the episode, starting from each initial state.

**Statistics.**
* **Sample:** 50 initial states per environment, drawn from a fixed generator. Seeds are paired
  across methods.
* **Intervals:** mean with a 95% bootstrap CI (10k resamples).
* **Tests:** a paired Wilcoxon signed-rank test of SLP+ against each method, Holm-corrected within
  each environment, α = 0.05.
* **Ranking:** mean rank across environments, with ties averaged. CartPole has a 7-way tie at
  −50, a perfect balance for 500 steps.

**Configuration selection (pre-registered).** We compared four SLP+ portfolio variants on 6
development states of the 6 original environments
([`config_selection.md`](../results/deterministic/final/config_selection.md)). We chose "mixed",
which had the lowest mean regret (1.3%). The "triple" variant is reported as a clearly labelled
*post-hoc* sensitivity row. It was run after the main results were seen, because it fixes BusEngine.

**Overlap.** For GridWorld and BusEngine, the first 6 of the 50 final states are the development
states. For the continuous environments the two sets are disjoint.

**Methods.**

| Family | Methods |
|---|---|
| SLP+ (this work) | SLP+ (SOO over life-value intervals; multi-scale digits; interval representatives; Theorem-1 warm start; portfolio); SLP-approx+ (quantile score-life with common random numbers) |
| SLP (original paper) | Alg. 3 gradient descent; exact node minimum over 2^J dyadic points; quadratic approximate SLP (Alg. 4) |
| Sampling MPC | random shooting (with and without warm start); CEM (with and without warm start); MPPI (categorical) |
| Tree search | OPD (optimistic planning for deterministic systems, Hren & Munos 2008); MCTS (UCT, batched) |
| Gradient-based | iLQR (continuous relaxation, quantised execution), on the 3 envs where it applies |
| References | exact VI or semi-Lagrangian grid VI (DP); quantised LQR |

## 2. F1: matched budget (J = 10, 50 states)

![F1](../results/deterministic/figures/f1_main.png)

Mean discounted cost; lower is better. Bold marks the best planner, excluding the DP and LQR references.

| Env | SLP+ | best baseline | SLP+ vs that baseline | best paper SLP | DP |
|---|---|---|---|---|---|
| GridWorld | **9.84** (100% success) | RS+warm 9.91 | = | node-min 15.19 (24%) | 8.00 |
| BusEngine | 524.1 (+9.7% gap) | **OPD 478.3** (exact) | − | node-min 487.3 | 478.3 |
| DoubleIntegrator | 1.93 | **OPD 1.78**, iLQR 1.79 | − | node-min 1.90 | 1.78 |
| Pendulum | 119.0 | **SLP-approx+ 111.6**, iLQR 112.8 | − | quadratic 113.8 | 108.1 |
| MountainCar | **64.8** (100%) | every other planner 86.6 (0%) | + (p = 9.5e-9) | node-min 78.4 (44%) | 62.7 |
| CartPole | **−50** (500/500 steps) | RS, CEM, MPPI: −50 | = | node-min −47.8 (155 steps) | −50 |
| Acrobot (held out) | **87.8** | MPPI 90.0 | = (p = 1) | quadratic 93.8 | 56.5 |
| SwingUp (held out) | **37.8** | MPPI 39.2 | + (p = 0.005) | node-min 41.8 | 35.2 |

**Summary across the 8 environments** (from the generated tables):

| Method | Mean rank | SLP+ better / no diff. / worse |
|---|---|---|
| **SLP+ (ours)** | **3.31** | – |
| SLP+ triple (post-hoc) | 3.81 | 0 / 7 / 1 |
| CEM + warm start | 3.88 | 2 / 3 / 3 |
| MPPI | 3.88 | 2 / 4 / 2 |
| CEM | 6.12 | 2 / 5 / 1 |
| RS + warm start | 6.38 | 3 / 5 / 0 |
| SLP-exact node min (paper) | 7.06 | 5 / 2 / 1 |
| OPD | 7.12 | 5 / 1 / 2 |
| SLP-approx quadratic (paper) | 7.19 | 5 / 1 / 2 |
| MCTS (UCT) | 8.81 | 6 / 2 / 0 |
| SLP-exact Alg. 3 GD (paper) | 11.62 | 8 / 0 / 0 |

iLQR runs on only 3 of the 8 environments. Its mean rank is 5.33, and the SLP+ record against it is 1 / 0 / 2.

### What F1 supports

1. **SLP+ is a large improvement over the paper's SLP.**
   * It is never significantly worse than Alg. 3 GD and is better on all 8 environments.
   * It is better than the node-min and quadratic variants on 5 of 8.
   * On GridWorld the old SLP reaches the goal from 24% of states; SLP+ reaches it from 100%.
   * On CartPole, balancing goes from 155 steps to 500 out of 500.
   * MountainCar goes from 44% to 100% success.
2. **SLP+ has the best mean rank among all planners**, but the margin over warm-started CEM and MPPI is
   small (3.31 versus 3.88). Against those two baselines alone, SLP+ is significantly better on 2
   environments and significantly worse on 2–3. The paper should not claim uniform dominance.
3. **SLP+'s advantage is on sparse or long-horizon tasks.**
   * MountainCar is decisive: SLP+ is the only planner that solves it at this budget, and it comes within 3.4% of grid DP.
   * Every sampling method, OPD and MCTS fail on every MountainCar state. Their sequences never build up the momentum the car needs.
   * The mechanism is the multi-scale encoding. A coarse digit fixes an action for many steps, so the
     search reaches long-horizon behaviour within log_M(budget) digits.
4. **SLP+ generalises to the held-out environments.**
   * It has the lowest mean cost on both Acrobot and SwingUp.
   * On SwingUp it is significantly better than every other planner. On Acrobot the difference from MPPI, CEM and RS is not significant.
   * Caveat: success rates are lower than the best baselines'. Acrobot is 32% against 48% for MPPI. SwingUp is 90% against 98–100%.
   * SLP+ gets lower discounted cost, through faster early progress, without always finishing.
5. **SLP+ is weaker on smooth, low-dimensional control.**
   * On DoubleIntegrator and Pendulum, warm-started CEM, MPPI, iLQR and even SLP-approx+ are better.
   * Local or gradient-like refinement of a good sequence beats a global interval search there.
6. **BusEngine is a regression under the pre-registered configuration.**
   * The gap to J* is 9.7%, against 1.9% for the paper's node-min SLP and 0.0% for OPD.
   * The cause is the multi-scale tree: BusEngine's optimal policy switches action frequently.
   * The post-hoc "triple" portfolio (geo/hold, 1-step/hold, 1-step/random) reduces the gap to 2.0%.
     It is not significantly different on the other 7 environments, except a non-significant loss on Acrobot.
   * Report this as a sensitivity result, not as the headline method.

## 3. F2: budget sweep (J = 4, 6, 8, 10; first 20 of the F1 states)

![F2](../results/deterministic/figures/f2_budget.png)

1. **SLP+ needs more budget than CEM and MPPI.** At J = 4 (17 rollouts per decision) it is behind on
   most environments.

   | Env (J = 4) | SLP+ | best at J = 4 |
   |---|---|---|
   | BusEngine | 825 | OPD 484 |
   | DoubleIntegrator | 2.63 | OPD 1.43 |
   | Pendulum | 148 | CEM+warm 129 |
   | SwingUp | 57.5 | OPD 47.3 |

   From J = 4 to J = 10, SLP+ improves more than any other method on BusEngine, MountainCar and
   SwingUp. By J = 10 it catches up or overtakes, which is consistent with the SOO picture: a depth-limited interval tree
   only beats sampling once it is deep enough to resolve the relevant digits.
2. **MountainCar is the exception.** SLP+ is best at every J from 6 upwards: 67.3, 66.0, 64.8.
   * The paper's node-min SLP is stuck at 77.0 for every J.
   * Every other method stays at the 86.6 failure value.
   * At J = 4 SLP+ (77.8) roughly ties node-min.
3. **Acrobot only becomes solvable for SLP+ at J = 10.** At J ≤ 8 all SLP variants sit at the failure
   value. CEM + warm start is mildly better there: 92.1–92.7 against 95.1.
4. **Two methods are nearly flat in J.** OPD is flat on BusEngine, DoubleIntegrator and CartPole,
   where it is already exact or stuck by J = 4. The old node-min SLP is flat on MountainCar and
   GridWorld, where its zero-tail encoding limits it.
5. **MCTS (UCT) is the most budget-sensitive baseline.** At J = 4 it fails badly: CartPole −20.7, Pendulum 297.

## 4. Cost and caveats for the paper

* **Wall-clock time.** In milliseconds per decision at J = 10:

  | Method | ms / decision |
  |---|---|
  | SLP+ | 30–740 (Acrobot is the slowest) |
  | MCTS | 115–680 |
  | OPD | 24–170 |
  | CEM, MPPI | 5–95 |
  | RS | 2–55 |

  The SLP+ overhead is Python tree bookkeeping on top of the same number of simulated transitions.
  A compiled tree would remove most of it, but that has not been done. Report budgets in simulated
  transitions, and give wall-clock numbers separately.
* **MCTS budget.** MCTS is capped at 2^J + 1 iterations. On GridWorld, BusEngine and CartPole it therefore uses
  only 17–35% of the transition budget. A run with MCTS at the full transition budget has not been
  done, and a reviewer may ask for one. On the other environments MCTS uses 86–98% of the budget.
* **DP references.** The grid-VI references for continuous environments are approximate. Their
  grids are 15k–226k cells. On CartPole and Acrobot they are clearly near optimal (−50, and 100% success
  in 84 steps).
* **Tuning.** The baselines use standard settings, fixed before the final run. There was no
  per-environment tuning for any method. CEM and MPPI keep their default elites, temperatures and iterations.
* **Discrete actions only.** Every environment has 2–4 discrete actions. SLP's base-M encoding
  scales as M^depth, and large or continuous action spaces are untested.
* **Determinism.** All results are for deterministic dynamics. The stochastic score-life function is future work.

## 5. Suggested framing for the paper

> Score-life programming recast as optimistic search over life-value intervals: theory (Theorem 1,
> Hölder continuity) motivates a hierarchical global optimiser. SLP+ fixes the original algorithm's
> failure modes, ranks first on average across 8 deterministic control benchmarks at a matched
> simulation budget, solves the sparse long-horizon tasks that sampling MPC and OPD fail (MountainCar,
> plus the lowest cost on the held-out Acrobot and swing-up), and is competitive but not dominant on
> smooth control, where gradient and sampling methods remain strong.

Recommended figures and tables:
* F1 dot plot, or the summary table above.
* F2 budget curves: they make the "needs depth" honesty point.
* The I1 ablation from `slp_improvements.md`, which shows that each component matters.
* The config-selection table, in an appendix.

## 6. Reproduce

```bash
export PYTHONPATH=.
python -m deterministic_experiments.exp_final --mode main      # F1 (~6 h on 4 cores)
python -m deterministic_experiments.exp_final --mode posthoc   # F1 post-hoc row (~1 h)
python -m deterministic_experiments.exp_final --mode budget    # F2 (~2 h)
python -m deterministic_experiments.make_final_report          # tables + F1/F2 figures
python -m pytest tests/test_deterministic.py
```

Runs are resumable. Each episode is journalled to `results/deterministic/final/*.partial.jsonl`, and
finished environments are skipped unless `--force` is given.
