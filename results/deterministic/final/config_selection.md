# SLP+ configuration selection (development run, before the final benchmark)

Portfolio variants differ only in the interval representative of each tree. Runs used J = 10, the first 6 E2
initial states of the six original environments, and the E2 seeds. Mean discounted cost; regret is relative to
the best variant in each environment. Acrobot and CartPoleSwingUp were not used for selection: they are held out.

| Variant | trees (budget split equally) | GridWorld | BusEngine | DoubleIntegrator | Pendulum | MountainCar | CartPole | mean regret | worst regret |
|---|---|---|---|---|---|---|---|---|---|
| hold | geo/hold, 1-step/hold, random l | 11.58 | 484.12 | 1.15 | 115.28 | 64.90 | -50.00 | 7.6% | 30% |
| **mixed (chosen)** | geo/hold, 1-step/random, random l | 8.88 | 513.31 | 1.13 | 101.94 | 65.46 | -50.00 | **1.3%** | 6% |
| random | geo/random, 1-step/random, random l | 9.94 | 531.35 | 1.16 | 100.79 | 65.00 | -50.00 | 4.1% | 12% |
| triple | geo/hold, 1-step/hold, 1-step/random | 9.49 | 492.98 | 1.19 | 101.78 | 65.57 | -50.00 | 2.6% | 5% |

Choice: "mixed" (lowest mean regret; it was also the configuration fixed in exp_final.py before this run).
The final benchmark draws 50 initial states. For the continuous environments these are a fresh draw, disjoint from
the development states. For GridWorld and BusEngine, the first 6 of the 50 final states are exactly the 6 development
states (same generator), so 44 of the 50 states are unseen.
