# Improving Score-life programming on deterministic control (SLP+)

> **Note.** This is the development report: the ablations that led to SLP+. The definitive
> 8-environment benchmark, with 50 states, significance tests and held-out environments, is in
> [`final_results.md`](final_results.md). Two points here are superseded by later work. The GridWorld
> weakness was fixed with random interval representatives (SLP+ now reaches the goal from 100% of
> states, tied with the best baselines). SOO expansions are now batched.

This report follows on from `reports/deterministic_comparison.md`, the E0–E5 study of the paper's algorithms against DP and MPC baselines. That study found specific failure modes. Each change below targets one of them. Every change is ablated on the same 20 initial states and seeds as experiment E2, at the same simulation budget (J = 10: 1025 sequences of horizon N per decision).

* Code: `deterministic_experiments/slp_plus.py` (SLP+ and SLP-approx+).
* Experiments: `exp_improvements.py` (I1 ablation, I2 budget sweep) and `exp_improved_value.py` (I3 value accuracy).
* Tables, auto-generated: `reports/slp_improvements_tables.md`.
* Tests: `tests/test_deterministic.py`, which now has 19 tests, including SLP+ encoding and convergence to J_N*.

## TL;DR

* **The main fix is to replace Alg. 3 gradient descent with a tree search over l.** The method is Simultaneous Optimistic Optimisation (SOO), with a multi-scale digit encoding, a hold-last-action tail and a Theorem-1 warm start. This turns exact SLP from the weakest planner into one that matches or beats CEM on 4 of 6 environments at the same budget:
  * **MountainCar:** 100% success, versus 50% for the old exact-min SLP and 0% for random shooting and CEM. The discounted cost is 63.7, against 62.7 for grid DP.
  * **CartPole:** 500/500 steps balanced, versus 156 for the old exact-min SLP and 22 for Alg. 3 GD.
  * **BusEngine:** 0.4–0.8% gap to J*, versus 1.8% for the old SLP and 2.1% for CEM.
  * **DoubleIntegrator:** cost 1.63, versus 1.72 for CEM and 1.58 for DP.
* **Every component matters somewhere, but no single setting wins everywhere.** Multi-scale digits are essential on MountainCar and CartPole but hurt on BusEngine (+30% gap), where one step per digit is optimal. A *portfolio* that splits the budget between the two encodings and random life values is the robust default. It is never the worst SLP+ variant, and it is within 2% of the best SLP+ variant on 4 of 6 environments.
* **The warm start (Theorem 1 shift) is the single most important cheap addition.** Removing it costs 3× on DoubleIntegrator (1.63 → 5.14), +33% on Pendulum, and drops CartPole from 500 to 363 steps.
* **For approximate SLP, a quantile instead of a mean, with common random numbers (SLP-approx+), helps on some environments.** It improves GridWorld (12.7 → 10.8) and CartPole (180 → 497 steps) and is cheaper than the quadratic fit. It is *worse* on BusEngine (gap 1.3% → 37%), so the quadratic smoothing was doing real work there. It is a mixed result.
* **Honest negatives.**
  * GridWorld is still unsolved by every SLP variant. With unit step cost, S is flat over almost all of [0, 1], and no tree search can find a signal that is not there.
  * SLP+ is roughly 8–20× slower per decision in wall-clock time than CEM (50–350 ms versus 1–30 ms) at the same number of simulated steps, because of Python tree bookkeeping.
  * Pendulum improves only to CEM's level (114 versus 112), not to DP's (106).

## 1. Diagnosis → fix

| # | Failure observed in E0–E5 | Fix in SLP+ | Ablation row |
|---|---|---|---|
| 1 | Alg. 3 GD finds the minimum of S on 0–9% of states (E4); S is Hölder with exponent → 0 as γ → 1 (E5), so gradients carry no information. | **Hierarchical global search over l.** The interval I(p) = [k/Mᵈ, (k+1)/Mᵈ) holds exactly the sequences with digit prefix p. Any two of them agree for T_d steps, so the variation of S over I(p) is ≤ γ^{T_d}·Δ. **SOO** (Munos 2011) expands the best interval at each depth. It adapts to the unknown Hölder constant. This is the principle of optimistic planning for deterministic systems (Hren & Munos 2008), and here it follows from the Hölder structure of S. | "uniform grid (no tree search)"; "Hoelder B&B (estimated constant)" |
| 2 | The dyadic node l = k/Mᵈ has trailing zero digits, so every candidate ends with "action 0 forever". This caused the MountainCar push-left artefact. | **Hold-last-action tail.** Each interval is evaluated with its prefix followed by its last action repeated. | "zero tail" |
| 3 | log_M(1025) ≈ 6–10 digits, so a 1-step-per-digit l only controls the first ~10 steps of an N = 100–200 horizon. | **Multi-scale life value.** Digit t is held for r_t = ⌈βᵗ⌉ steps. β is chosen so that the digits resolvable with the budget span N/2. This gives fine near-term control and coarse long-term control. | "one step per digit" |
| 4 | Each decision restarts from scratch. | **Theorem-1 warm start.** S(l, x) = g + γ S({Ml}, f(x, u₀)), so the optimal life value at the next state is the shifted previous one. The shifted previous best sequence is added as a candidate. | "no warm start" |
| 5 | E0: approximate SLP succeeds because it *averages* S, which is a smoothed cost-to-go. Its estimates are noisy across actions. | **Quantile score-life with CRN.** Q(x, u) = g + γ · (mean of the best q-fraction of S(l_i, f(x, u))). The same life values l_i are used for every action u. | "no CRN", "q=1", "q=0.05" |
| 6 | Fixes 1–4 interact differently per environment (see §2). | **Portfolio.** ⅓ of the budget goes to SOO with multi-scale digits, ⅓ to SOO with one step per digit, and the rest to random l. All share the warm start, and the lowest S wins. | "SLP+ portfolio (full)" |

All variants use exactly 2^J + 1 rollouts of length N per decision, which is the same budget as the old SLP and the MPC baselines.

## 2. I1: closed-loop ablation (J = 10, 20 initial states)

Discounted cost (mean over 20 states; lower is better). CartPole reports steps balanced, out of 500. The bold cell in each column is the best non-DP method.

| Method | GridWorld | BusEngine (gap to J*) | DoubleIntegrator | Pendulum | MountainCar (success) | CartPole (steps) |
|---|---|---|---|---|---|---|
| Old SLP, Alg. 3 GD | 18.17 | +115.8% | 18.45 | 283.1 | 86.6 (0%) | 22.5 |
| Old SLP, exact node min | 16.59 | +1.8% | 1.68 | 123.1 | 77.0 (50%) | 156.1 |
| Old SLP-approx, quadratic | 12.67 | +1.3% | 2.39 | 108.7 | 86.6 (0%) | 179.5 |
| **SLP+ portfolio** | 12.52 | +0.8% | 1.69 | 123.2 | 64.6 (100%) | **500** |
| **SLP+ SOO multi-scale** | 16.01 | +29.8% | **1.63** | 114.2 | **63.7 (100%)** | **500** |
| SLP+ SOO, one step per digit | 15.59 | **+0.4%** | 2.19 | 140.1 | 73.8 (50%) | 372.4 |
| **SLP-approx+ (q = 0.25, CRN)** | 10.78 | +36.7% | 2.08 | **108.2** | 86.6 (0%) | 497.4 |
| Random shooting | **10.53** | +24.7% | 1.98 | 137.9 | 86.6 (0%) | **500** |
| CEM | 10.60 | +2.1% | 1.72 | 112.2 | 86.6 (0%) | **500** |
| DP (VI / grid VI) | 8.23 | 0% | 1.58 | 106.0 | 62.7 (100%) | 500 |

![I1](../results/deterministic/figures/i1_improvements.png)

### Component ablations (SOO multi-scale as the base)

| Removed component | GridWorld | BusEngine | DoubleIntegrator | Pendulum | MountainCar | CartPole |
|---|---|---|---|---|---|---|
| none (SOO multi-scale) | 16.01 | 627.8 | 1.63 | 114.2 | 63.7 (100%) | 500 |
| tree search → uniform grid | 15.94 | 575.7 | 1.63 | 121.4 | 73.5 (50%) | 406.7 |
| SOO → Hölder B&B | 15.94 | 627.8 | 1.64 | 112.8 | 63.7 (100%) | 500 |
| multi-scale → 1 step/digit | 15.59 | **485.6** | 2.19 | 140.1 | 73.8 (50%) | 372.4 |
| warm start | 17.32 | 627.8 | **5.14** | **151.5** | 81.3 (80%) | **363.4** |
| hold tail → zero tail | 15.94 | 627.8 | 1.88 | 113.1 | 64.2 (100%) | 500 |

Reading the ablations:

* **Tree search vs grid.** At equal budget, SOO beats the uniform grid where good sequences are rare: MountainCar goes from 50% to 100% success, CartPole from 407 to 500 steps, and Pendulum from 121 to 114. SOO spends its budget deepening promising prefixes instead of enumerating every prefix of a fixed depth. Hölder B&B with an estimated constant is statistically indistinguishable from SOO on these runs. It is kept as an ablation because its Δ estimate collapses on flat S. SOO needs no constant at all.
* **Multi-scale encoding.** This is the largest effect, and it is environment-specific.
  * On MountainCar, Pendulum and CartPole the good plan is a long bang-bang pattern that 10 one-step digits cannot express.
  * On BusEngine the decision that matters, *when* to replace the engine, is a single action at a specific time. Coarse digits blur that timing, and the gap rises from 0.4% to 30%.
  * This is the reason the portfolio exists.
* **Warm start.** It is nearly free (one extra rollout) and it is the largest single contributor on DoubleIntegrator, Pendulum and CartPole. It turns the receding-horizon loop into a consistent plan, as Theorem 1 predicts.
* **Hold tail.** It matters mostly on DoubleIntegrator (1.88 → 1.63). Elsewhere, SOO's deeper prefixes already cover most of the horizon.

### Approximate SLP

| Variant | GridWorld | BusEngine | DoubleIntegrator | Pendulum | CartPole |
|---|---|---|---|---|---|
| Old: quadratic fit, mean | 12.67 | 489.8 | 2.39 | 108.7 | 179.5 |
| Old: sample min | 11.46 | 610.4 | 2.01 | 135.5 | 452.6 |
| **q = 0.25, CRN** | 10.78 | 661.1 | 2.08 | 108.2 | 497.4 |
| q = 0.25, no CRN | 12.57 | 616.6 | 2.05 | 108.1 | 500 |
| q = 1 (mean), CRN | 10.78 | 765.2 | 2.40 | 108.2 | 500 |
| q = 0.05, CRN | 10.78 | 587.9 | 1.81 | 108.4 | 500 |

CRN is worth it on GridWorld, where all quantiles coincide once CRN is on. Elsewhere it matters little. The quantile level matters only on BusEngine and DoubleIntegrator, and smaller q (closer to "min") is better there. None of the sample-based variants reproduces the quadratic fit's 1.3% BusEngine gap. That fit acts as a regulariser over the action index, and the quantile does not replace it. The quadratic fit is therefore kept as an option. It is not superseded.

## 3. I2: budget sweep

The I2 sweep was superseded by the final benchmark's **F2** budget sweep. F2 uses the frozen SLP+
configuration, all 8 environments and the full baseline set. See
[`final_results.md`](final_results.md) §3. In short, SLP+ needs more budget than CEM and MPPI and is
behind at J = 4, but it catches up or overtakes by J = 10. On MountainCar it is the only method
that solves the task, at every J from 6 upwards.

## 4. I3: open-loop value accuracy

This is the paper's Eq. 19 claim, J*(x) ≈ min_l S(l, x), measured against exact DP on the tabular environments. Full table: `reports/slp_improvements_tables.md`.

* **BusEngine.** SOO with one step per digit reaches a +17.1% value error and a 98% optimal first action at J = 12. This is the best estimator of all, ahead of CEM (+18.3%, 92%) and the old exact-min SLP (+35.4%, 97%).
* **GridWorld.** The portfolio improves the old SLP from +85% to +57% at J = 12, but CEM (+37%) and random shooting (+40%) are still better. Their random sequences reach the goal more often than any prefix tree of depth ≤ 12 with M = 4 can.

The truncated score-life minimum is a decent estimate of J* only when the optimal sequence is compressible into the first log_M(budget) digits. That structural limit remains, because the encoding cannot be improved past it without prior knowledge.

## 5. Cost and limitations

* **Wall-clock time.** SLP+ uses the same number of simulated steps as the baselines, but it costs 50–350 ms per decision versus 1–30 ms for random shooting and CEM. The overhead is the Python bookkeeping of the interval tree and the many small rollout batches (one per SOO sweep). Batching all expansions of a sweep, or a compiled tree, would remove most of it. That work is not done here.
* **GridWorld** remains the weak spot. Every SLP variant is far from DP (≥ 26% gap), and plain random shooting does better. The cost is constant until the goal is reached, so S carries no gradient *and* no ordering signal at shallow depths. This is a property of the problem as encoded, not of the optimizer.
* **No single configuration dominates.** The portfolio is a hedge, not a free lunch. On MountainCar and DoubleIntegrator it is slightly worse than the best specialist because it spends only a third of its budget on that encoding.
* The paper's theoretical properties are unchanged: S, Theorem 1 and the Faber–Schauder view. SLP+ changes only *how* min_l S is searched and *which* sequences an l value denotes.
* `src/` was not modified. SLP+ lives alongside the reproduction code.

## 6. Reproduce

```bash
PYTHONPATH=. python -m deterministic_experiments.exp_improvements --mode ablation   # I1 (~95 min, 4 workers)
PYTHONPATH=. python -m deterministic_experiments.exp_improvements --mode budget     # I2
PYTHONPATH=. python -m deterministic_experiments.exp_improved_value                 # I3
PYTHONPATH=. python -m deterministic_experiments.make_report                        # tables + figures
PYTHONPATH=. pytest tests/test_deterministic.py
```
