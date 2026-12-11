# Score-life programming vs dynamic programming and optimal control on deterministic environments

*Branch `claude/clever-davinci-tn2sm3`. Code: [`deterministic_experiments/`](../deterministic_experiments/README.md).
Full tables: [`reports/deterministic_tables.md`](deterministic_tables.md). Raw data: `results/deterministic/*.json`.*

## TL;DR

1. **The paper's CartPole results reproduce in its own setting (γ = 0.8).** Exact SLP (Faber–Schauder expansion + Alg. 3) balances the pole for 17.9 steps on average; the paper reports about 16. Quadratic approximate SLP balances it for 500/500 steps.
2. **The approximate method's success is explained by averaging, not by the score-life minimisation.** A plain "mean of random rollouts" Q-function, with no polynomial and no minimisation over l, also balances 500/500 at the same budget. Random shooting and CEM, which *minimise* over the same rollouts, reach only about 250 steps.
3. **Against DP and optimal control, at a matched simulation budget, SLP never beats DP or LQR,** and it is usually beaten by plain random shooting or CEM MPC:
   - GridWorld: exact-min SLP reaches the goal in 15% of episodes; DP, random shooting and CEM in 100%.
   - CartPole (γ = 0.98): DP, LQR, random shooting and CEM balance 500/500 steps. Exact-min SLP balances 156 and quadratic SLP 180.
   - Pendulum: quadratic SLP's cost is 2.6% above grid DP; CEM's is 5.9% above.
   - BusEngine: quadratic SLP is 1.3% above J\*, exact-min SLP 1.8%, CEM 2.1%.
4. **Alg. 3 (gradient descent on the fractal) is the dominant failure mode.** On non-flat score-life functions it finds the global minimum of the truncated expansion in 0–9% of states. The repo's Hölder fixed-point optimiser does better (3–20%). Simply taking the best evaluated node is exact and free, because a truncated Faber–Schauder series is a piecewise-linear interpolant of its nodes.
5. **The score-life function gets rougher as γ → 1.** The empirical Hölder exponent falls from 0.93 at γ = 0.5 to 0.20 at γ = 0.99 (CartPole, x = [0.5, 0, 0, 0]), and Alg. 3 hits the minimum 5% of the time at γ = 0.5 and 0% from γ = 0.6 up. This is quantitative confirmation of the paper's qualitative Fig. 5 remark.
6. **On simulator calls, DP is far cheaper.** Grid value iteration needs S·M one-step simulations *in total*, for example 87k for Pendulum and 451k for CartPole. SLP uses about 100k simulator steps for *each* decision.

## 1. Setup

### Environments
All are deterministic, with stage cost g(x, u) minimised, matching the paper's convention. The gymnasium dynamics are reproduced exactly, and `tests/test_deterministic.py` checks this.

| Env | State | M | γ | SLP horizon N | Episode T | Ground truth / reference |
|---|---|---|---|---|---|---|
| GridWorld (10×10 maze) | tabular, 100 cells | 4 | 0.95 | 60 | 60 | exact VI / PI |
| BusEngine (deterministic Rust bus engine; repo env with deterministic mileage) | tabular, 60 | 2 | 0.95 | 80 | 300 | exact VI / PI |
| DoubleIntegrator, cost xᵀQx + ru² | ℝ² | 3 | 0.98 | 100 | 150 | grid VI (121²), LQR |
| Pendulum-v1 swing-up, torques {−2, 0, 2} | ℝ² | 3 | 0.98 | 100 | 200 | grid VI (181×161) |
| MountainCar-v0, cost 1 per step to goal | ℝ² | 3 | 0.99 | 200 | 200 | grid VI (181²) |
| CartPole-v1, cost = −reward (paper App. C.3) | ℝ⁴ | 2 | 0.98 | 100 | 500 | grid VI (19·19·25·25), LQR |

### Methods
SLP is a vectorised port of the repo's code, kept numerically identical: the tests compare it against `src/utils/fractal.py` and the coefficient formula in `exact_methods.py`.

| Name | What it is |
|---|---|
| SLP exact, Alg. 3 GD | Faber–Schauder coefficients from S at the dyadic points i/2^J (Alg. 2, Eq. 21–23). Minimised with the repo's `compute_optima_gradient_descent`; the action is the first base-M digit of l\* (Eq. 20). |
| SLP exact, exact min | Same expansion, minimised exactly, which here means taking the best node. |
| SLP approx (quadratic) | Alg. 4 + Eq. 31: Q(a) = g + γ·min_l S_poly(l, f(x, a)), with a quadratic fit to (2^J+1)/M uniform samples per successor state. |
| SLP approx, sample-min (ablation) | Same, but uses the minimum of the samples instead of the polynomial. |
| Random shooting / CEM MPC | Same number of length-N sequences per decision. |
| Value iteration / policy iteration | Exact DP on the tabular environments. |
| Grid value iteration | Semi-Lagrangian DP with multilinear interpolation on the continuous environments. |
| LQR (quantised) | Discrete LQR; the force is quantised to the action set. |

**Matched budget:** each planner gets 2^J + 1 simulated sequences of length N per decision. J = 10 in E2, and J ∈ {4, …, 12} in E3.

## 2. Results

### E0. The paper's own setting: CartPole, γ = 0.8, N = 30, J = 10, 20 initial states

| Method | Mean steps balanced (of 500) | Success |
|---|---|---|
| SLP exact, Alg. 3 GD | 17.9 | 0% |
| SLP exact, exact min | 120.7 | 0% |
| **SLP approx (quadratic, n = 512)** | **500.0** | **100%** |
| SLP approx (quadratic, n = 16) | 161.7 | 0% |
| Random shooting MPC | 245.9 | 5% |
| CEM MPC | 253.1 | 5% |
| **Mean random-rollout Q (ablation)** | **500.0** | **100%** |

Both paper claims reproduce. The ablation explains the approximate method's success: a quadratic fit to many noisy S samples mostly tracks how good a successor state is *on average* under random continuations. That is the classic Monte-Carlo rollout heuristic, which is very robust for CartPole. Methods that minimise over sequences (random shooting, CEM, exact-min SLP) instead commit to a single optimistic open-loop plan. Within a 30-step horizon that plan cannot see a failure that comes later.

### E1. How close does min_l S(l, x) get to J\*(x)? (tabular, all states)

![E1](../results/deterministic/figures/e1_value_accuracy.png)

- No estimator gets within 18% of J\* at any budget up to 4097 sequences, while DP is exact in under 1 ms.
- The finite-horizon optimum J_N\* is essentially exact (rel. err. 0 on GridWorld, −1.7% on BusEngine). So the error comes from *searching* the 4^60 or 2^80 sequence space, not from truncating the horizon.
- **The dyadic points are a structured, biased subset of sequences.** For M = 2 or 4, the point i/2^J encodes a free prefix of J / log₂M actions followed by an all-zero tail. For M = 3 the tails are periodic patterns, because dyadic rationals have repeating base-3 expansions.
  - GridWorld: action 0 = "up" forever is a poor tail, so exact-min SLP's first action is optimal in only 22–33% of states. Random shooting manages 39–62%, and uniform random choice would give 25%.
  - BusEngine: the tail is "keep" forever, and good sequences tend to start with "keep" anyway, so exact-min SLP picks an optimal first action in 87–98% of states.
- The quadratic fit's error *grows* with the number of samples, from 49% at J = 2 to 121–127% for J ≥ 4 on GridWorld. The quadratic converges to a smooth trend through a rough function, whose minimum is not the minimum of S.

### E2. Closed-loop control at a matched budget (J = 10, 20 initial states)

![E2](../results/deterministic/figures/e2_closed_loop.png)

| Env | SLP exact (Alg. 3) | SLP exact (exact min) | SLP approx (quadratic) | Random shooting | CEM | DP | LQR |
|---|---|---|---|---|---|---|---|
| GridWorld: gap to J\* / success | +155% / 5% | +95% / 15% | +79% / 85% | +24% / 100% | +25% / 100% | **0** / 100% | – |
| BusEngine: gap to J\* | +116% | +1.8% | +1.3% | +24.7% | +2.1% | **0** | – |
| DoubleIntegrator: disc. cost | 18.45 | 1.68 | 2.39 | 1.98 | 1.72 | **1.58** | 1.59 |
| Pendulum: disc. cost / success | 283 / 0% | 123 / 100% | 109 / 100% | 138 / 100% | 112 / 100% | **106** / 100% | – |
| MountainCar: success | 0% | 50%\* | 0% | 0% | 0% | **100%** | – |
| CartPole: steps (of 500) | 22.5 | 156 | 180 | **500** | **500** | **500** | **500** |

\* **MountainCar is a tie-breaking artefact, not a planning success.** From the start states none of the 1025 dyadic sequences reaches the goal within N = 200 steps, so S is constant on the grid and `argmin` returns l = 0. That decodes to "push left", which happens to be the right energy-pumping move. Once the car is high on the left slope, the l = 1 sequence (push right forever) reaches the goal. Random shooting and CEM break the tie randomly and never succeed. In 10⁵ random 200-step sequences from x = (−0.5, 0), none reaches the goal.

Planning time per decision is 1–30 ms for all MPC-style methods, including SLP. DP and LQR need at most 0.4 ms per decision after offline solving (§3).

### E3. Budget sweep (J = 4 … 12, 10 initial states)

![E3](../results/deterministic/figures/e3_budget.png)

- SLP with Alg. 3 does not improve with budget on any environment: the optimiser, not the expansion, is the bottleneck.
- Exact-min SLP is the most sample-efficient method at *small* budgets on BusEngine, Pendulum and DoubleIntegrator. At J = 4 its Pendulum cost is 131 against CEM's 197. The structured dyadic sequences (long constant tails) are good guesses for these problems. From J = 8, CEM and quadratic SLP overtake it on Pendulum: about 117–120 at J = 8 and 108 at J ≥ 10, against 124–130.
- Exact-min SLP is not monotone in budget on CartPole: it succeeds in 100% of episodes at J = 8 and 0% at J = 10 and 12. A better open-loop minimum is not a better closed-loop policy, because the long all-zero tails make the plans myopic.
- Random shooting and CEM converge to DP on GridWorld, BusEngine, DoubleIntegrator and CartPole. Nothing sampling-based solves MountainCar, while DP does (98 steps, 100% success).

### E4. How well can the fractal expansion be optimised? (J = 10, 30 states per environment)

| Env | Alg. 3 (repo) | Alg. 3 (paper, η = 1e-3) | GD × 20 restarts | Hölder fixed point (repo) | Exact node min |
|---|---|---|---|---|---|
| BusEngine | 0% hit | 0% | 0% | 13% | 100% |
| DoubleIntegrator | 0% | 0% | 0% | 3% | 100% |
| Pendulum | 9% | 9% | 20% | 20% | 100% |
| CartPole | 0% | 0% | 0% | 10% | 100% |
| GridWorld / MountainCar | 89–100%\*\* | | | | 100% |

\*\* S is 99–100% flat on these environments (every sampled sequence has the same cost), so every optimiser "hits" trivially.

**Why Alg. 3 fails:**
1. The expansion's gradient is a sum of terms of size 2^j·α_ij, often 10²–10⁴. A single step of lr = 0.01 therefore throws l to a boundary, where the repo's code stops.
2. The repo shrinks the step as lr ← lr·2^(−i), so the total distance l can move is bounded by about 2·lr·|g|. In practice it takes 1–2 steps.
3. The function is nowhere differentiable in the limit, so local gradient information says little about the global minimum.

The repo's Hölder optimiser is better, but needs about 650 function evaluations and still misses most minima.

Refining the grid from J = 10 to J = 16 lowers the minimum found by 17% (Pendulum) and 20% (CartPole) of the function's range. The fine structure does contain better sequences, but reaching them costs 64× more simulations.

### E5. Roughness vs γ (CartPole, quadratic cost, the paper's Fig. 5 setting)

![E5](../results/deterministic/figures/e5_gamma_roughness.png)

| γ | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 0.95 | 0.99 |
|---|---|---|---|---|---|---|---|
| Empirical Hölder exponent | 0.93 | 0.66 | 0.48 | 0.35 | 0.25 | 0.23 | 0.20 |
| Strict local minima (1025 nodes) | 72 | 249 | 257 | 312 | 261 | 358 | 364 |
| Alg. 3 hit rate | 5% | 0% | 0% | 0% | 0% | 0% | 0% |

For γ ≤ 0.8 the measured exponent (0.93, 0.66, 0.48, 0.35) is close to log(1/γ)/log 2 (1.00, 0.74, 0.51, 0.32), the classical value for a self-affine function under a binary shift with contraction γ. Above that it levels off near 0.2 because of the finite horizon and grid resolution. Either way, S becomes very rough exactly in the long-horizon regime where control is interesting.

## 3. Cost comparison

| Env | DP states | One-step sims to build the DP model | VI wall time | SLP sim steps **per decision** (J = 10) |
|---|---|---|---|---|
| GridWorld | 100 | 400 | < 1 ms | 61,500 |
| BusEngine | 60 | 120 | < 1 ms | 82,000 |
| DoubleIntegrator | 14,641 | 43,923 | 0.25 s | 102,500 |
| Pendulum | 29,141 | 87,423 | 0.76 s | 102,500 |
| MountainCar | 32,761 | 98,283 | 0.78 s | 205,000 |
| CartPole (4-D) | 225,625 | 451,250 | 11.3 s | 102,500 |

In these low-dimensional deterministic problems, DP is cheaper by orders of magnitude over a full episode. SLP's possible advantage is that it does not grow with state dimension. That would only show up in higher-dimensional systems, where gridding is impossible (see §5).

## 4. Implementation notes and issues found in the repo code

- `src/score_life_programming/approximate_methods.py::compute_Q` sums *rewards* in `S` but forms `Q = −reward + γ·J` and takes `argmin`, mixing signs. The `evaluate_quadratic_score_life_function` / `optimize_quadratic` path then minimises a reward. The port here uses cost consistently.
- `compute_Q` calls `env.step(a)` in sequence on the *live* environment without restoring the state, so actions 1..M−1 are evaluated from the wrong state.
- `_real_to_action_sequence_base` loses precision after about 52 bits. For M = 3 and N > 33, the later digits are zeros or garbage rather than the true expansion. The port uses exact integer arithmetic, and the tests check that it matches the repo for N ≤ 25.
- Every Faber–Schauder coefficient re-evaluates both interval end-points, giving 3·(2^J − 1) + 3 rollouts instead of the 2^J + 1 that are needed. This is a 3× saving.
- `exact_methods._grad_fractal` ignores `j_shift`, while `_e_i_j` uses it. That is harmless at j_shift = 0 but wrong for the one-step-shifted fractal in `ScoreLifeProgramming.compute_score_function_one_step`.
- `exact_methods.compute_optimal_l` clamps l instead of stopping (unlike `Fractal`), and uses the same 2^(−i) learning-rate collapse.
- `Fractal.holder_minimize` prints inside its loop. The port is otherwise identical.
- The existing `tests/test_score_life_programming.py` imports `gym` (not gymnasium) and fails to collect in a fresh environment.

## 5. Limitations and suggested next experiments

- The **Theorem 2 / Eq. 39 transfer** of one state's coefficients to other states via (φ_N, ψ_N, N) was not evaluated. It is the paper's route to amortising the per-state cost and is the main remaining claim to test.
- Only low-dimensional systems were used, because they have DP ground truth. The interesting regime for SLP is higher-dimensional deterministic control (Acrobot, a 6-D quadrotor, n-link chains), compared against iLQR/DDP and CEM. That is where DP cannot grid and SLP's cost does not scale with dimension.
- The open-loop decoding of l always ends in a fixed tail (zeros, or a periodic pattern for M = 3). A different κ (action ordering), or a non-dyadic set of sample points, may change the results substantially and deserves an ablation.
- The evidence that averaging beats minimisation (E0) suggests one more experiment: approximate SLP with polynomial degree > 2, or a fit to the min-envelope, to check whether any part of its performance comes from the score-life structure.
