"""
Deterministic, batched (vectorised) environments for the Score-life programming
comparison experiments.

Convention (as in the BDP paper, Sec. 2): every environment exposes a *stage cost*
g(x, u) that is MINIMISED, and deterministic dynamics x' = f(x, u) over a finite
action set U = {0, ..., M-1}.

All envs implement

    step(X, A) -> (X_next, cost, done_next)

where X has shape (B, state_dim) (or (B,) for tabular envs), A has shape (B,).
Terminal states are absorbing with zero cost (``done`` flags must be carried by the
caller; see ``rollout_costs``).

The continuous-state dynamics reproduce the gymnasium classic-control equations
(CartPole-v1, MountainCar-v0, Pendulum-v1) exactly, so results are comparable to
the gym versions used elsewhere in this repo -- see tests/test_deterministic.py.
"""

from __future__ import annotations

import numpy as np


class DeterministicEnv:
    name: str = "base"
    n_actions: int = 2
    tabular: bool = False
    gamma: float = 0.99

    def step(self, X, A):  # pragma: no cover - interface
        raise NotImplementedError

    def is_terminal(self, X):
        return np.zeros(len(X), dtype=bool)

    def sample_initial_states(self, n, rng):  # pragma: no cover - interface
        raise NotImplementedError

    # native "success" metric for closed-loop evaluation
    def success(self, X, done):
        return done


# ---------------------------------------------------------------------------
# Tabular environments (exact DP ground truth available)
# ---------------------------------------------------------------------------


class GridWorld(DeterministicEnv):
    """Deterministic maze. Cost 1 per step until the goal (absorbing, cost 0).

    Actions: 0=up, 1=right, 2=down, 3=left. Moving into a wall leaves the agent in place.
    """

    name = "GridWorld"
    n_actions = 4
    tabular = True
    gamma = 0.95
    cost_min = 0.0

    LAYOUT = [
        "..........",
        ".####.###.",
        ".#......#.",
        ".#.####.#.",
        "...#..#...",
        ".#.#G.#.#.",
        ".#.##.#.#.",
        ".#......#.",
        ".########.",
        "..........",
    ]

    def __init__(self):
        grid = np.array([list(r) for r in self.LAYOUT])
        self.H, self.W = grid.shape
        self.free = grid != "#"
        gr, gc = np.argwhere(grid == "G")[0]
        self.goal = gr * self.W + gc
        self.n_states = self.H * self.W
        moves = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])
        T = np.zeros((self.n_states, 4), dtype=np.int64)
        for s in range(self.n_states):
            r, c = divmod(s, self.W)
            for a, (dr, dc) in enumerate(moves):
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.H and 0 <= nc < self.W and self.free[nr, nc]:
                    T[s, a] = nr * self.W + nc
                else:
                    T[s, a] = s
        T[self.goal, :] = self.goal
        self.T = T
        C = np.ones((self.n_states, 4))
        C[self.goal, :] = 0.0
        self.C = C
        self.valid_states = np.array(
            [s for s in range(self.n_states) if self.free.flat[s] and s != self.goal]
        )

    def step(self, X, A):
        X = np.asarray(X, dtype=np.int64)
        A = np.asarray(A, dtype=np.int64)
        return self.T[X, A], self.C[X, A], self.T[X, A] == self.goal

    def is_terminal(self, X):
        return np.asarray(X) == self.goal

    def sample_initial_states(self, n, rng):
        return rng.choice(self.valid_states, size=n)


class BusEngine(DeterministicEnv):
    """Deterministic version of the repo's Rust bus-engine replacement problem
    (src/environments/bus_engine.py). Mileage bucket s in {0..S-1}.

    a=0 (keep):    s' = min(s+1, S-1),  cost = theta * s        (maintenance)
    a=1 (replace): s' = 0,              cost = RC               (replacement)
    """

    name = "BusEngine"
    n_actions = 2
    cost_min = 0.0
    tabular = True
    gamma = 0.95

    def __init__(self, n_states=60, theta=2.0, RC=150.0):
        self.n_states = n_states
        s = np.arange(n_states)
        self.T = np.stack([np.minimum(s + 1, n_states - 1), np.zeros_like(s)], axis=1)
        self.C = np.stack([theta * s.astype(float), np.full(n_states, RC)], axis=1)
        self.valid_states = s

    def step(self, X, A):
        X = np.asarray(X, dtype=np.int64)
        A = np.asarray(A, dtype=np.int64)
        return self.T[X, A], self.C[X, A], np.zeros(len(X), dtype=bool)

    def sample_initial_states(self, n, rng):
        return rng.integers(0, self.n_states, size=n)


# ---------------------------------------------------------------------------
# Continuous-state environments (discrete actions)
# ---------------------------------------------------------------------------


class DoubleIntegrator(DeterministicEnv):
    """x = [position, velocity]; u in {-1, 0, +1}; Euler dt = 0.1.
    Quadratic cost x^T Q x + r u^2 -> LQR gives a (continuous-action) lower bound."""

    name = "DoubleIntegrator"
    n_actions = 3
    gamma = 0.98
    dt = 0.1
    forces = np.array([-1.0, 0.0, 1.0])
    Q = np.diag([1.0, 0.1])
    R = 0.01
    bounds = np.array([[-3.0, 3.0], [-3.0, 3.0]])

    def __init__(self):
        self.Ad = np.array([[1.0, self.dt], [0.0, 1.0]])
        self.Bd = np.array([[0.0], [self.dt]])

    cost_min = 0.0
    u_values = forces

    def step(self, X, A):
        return self.step_u(X, self.forces[np.asarray(A, dtype=np.int64)])

    def step_u(self, X, u):
        """Continuous-input dynamics (used by the iLQR baseline)."""
        cost = (X @ self.Q * X).sum(1) + self.R * u**2
        Xn = X @ self.Ad.T + u[:, None] * self.Bd[:, 0]
        Xn = np.clip(Xn, self.bounds[:, 0], self.bounds[:, 1])
        return Xn, cost * self.dt, np.zeros(len(X), dtype=bool)

    def sample_initial_states(self, n, rng):
        return np.column_stack([rng.uniform(-2, 2, n), rng.uniform(-1, 1, n)])

    def success(self, X, done):
        return np.linalg.norm(X, axis=1) < 0.1


class Pendulum(DeterministicEnv):
    """gymnasium Pendulum-v1 dynamics with torques discretised to {-2, 0, +2}.
    Swing-up task; cost = angle_normalize(th)^2 + 0.1 thdot^2 + 0.001 u^2."""

    name = "Pendulum"
    n_actions = 3
    gamma = 0.98
    torques = np.array([-2.0, 0.0, 2.0])
    g, m, l, dt, max_speed = 10.0, 1.0, 1.0, 0.05, 8.0

    cost_min = 0.0
    u_values = torques
    angle_dims = (0,)

    def step(self, X, A):
        return self.step_u(X, self.torques[np.asarray(A, dtype=np.int64)])

    def step_u(self, X, u):
        th, thdot = X[:, 0], X[:, 1]
        thn = ((th + np.pi) % (2 * np.pi)) - np.pi
        cost = thn**2 + 0.1 * thdot**2 + 0.001 * u**2
        newthdot = thdot + (3 * self.g / (2 * self.l) * np.sin(th) + 3.0 / (self.m * self.l**2) * u) * self.dt
        newthdot = np.clip(newthdot, -self.max_speed, self.max_speed)
        newth = th + newthdot * self.dt
        newth = ((newth + np.pi) % (2 * np.pi)) - np.pi  # keep state wrapped
        return np.column_stack([newth, newthdot]), cost, np.zeros(len(X), dtype=bool)

    def sample_initial_states(self, n, rng):
        return np.column_stack([rng.uniform(-np.pi, np.pi, n), rng.uniform(-1, 1, n)])

    def success(self, X, done):
        # upright and slow at the end of the episode
        return (np.abs(X[:, 0]) < 0.3) & (np.abs(X[:, 1]) < 1.0)


class MountainCar(DeterministicEnv):
    """gymnasium MountainCar-v0 dynamics. Cost 1 per step until the goal (absorbing)."""

    name = "MountainCar"
    n_actions = 3
    gamma = 0.99
    min_position, max_position, max_speed = -1.2, 0.6, 0.07
    goal_position, force, gravity = 0.5, 0.001, 0.0025
    cost_min = 0.0

    def step(self, X, A):
        pos, vel = X[:, 0].copy(), X[:, 1].copy()
        A = np.asarray(A, dtype=np.int64)
        vel = vel + (A - 1) * self.force + np.cos(3 * pos) * (-self.gravity)
        vel = np.clip(vel, -self.max_speed, self.max_speed)
        pos = pos + vel
        pos = np.clip(pos, self.min_position, self.max_position)
        vel = np.where((pos == self.min_position) & (vel < 0), 0.0, vel)
        done = pos >= self.goal_position
        return np.column_stack([pos, vel]), np.ones(len(X)), done

    def is_terminal(self, X):
        return X[:, 0] >= self.goal_position

    def sample_initial_states(self, n, rng):
        return np.column_stack([rng.uniform(-0.6, -0.4, n), np.zeros(n)])


class CartPole(DeterministicEnv):
    """gymnasium CartPole-v1 dynamics (euler). Cost = -1 per step while alive
    (i.e. the negative of the gym reward, as in BDP App. C.3); falling is absorbing."""

    name = "CartPole"
    n_actions = 2
    gamma = 0.98
    gravity, masscart, masspole, length = 9.8, 1.0, 0.1, 0.5
    force_mag, tau = 10.0, 0.02
    theta_threshold, x_threshold = 12 * 2 * np.pi / 360, 2.4
    cost_min = -1.0

    def step(self, X, A):
        x, x_dot, theta, theta_dot = X.T
        force = np.where(np.asarray(A) == 1, self.force_mag, -self.force_mag)
        total_mass = self.masspole + self.masscart
        polemass_length = self.masspole * self.length
        costheta, sintheta = np.cos(theta), np.sin(theta)
        temp = (force + polemass_length * theta_dot**2 * sintheta) / total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * costheta**2 / total_mass)
        )
        xacc = temp - polemass_length * thetaacc * costheta / total_mass
        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * xacc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * thetaacc
        Xn = np.column_stack([x, x_dot, theta, theta_dot])
        done = self.is_terminal(Xn)
        # gym gives reward 1 on the step that terminates as well
        return Xn, -np.ones(len(X)), done

    def is_terminal(self, X):
        return (
            (X[:, 0] < -self.x_threshold)
            | (X[:, 0] > self.x_threshold)
            | (X[:, 2] < -self.theta_threshold)
            | (X[:, 2] > self.theta_threshold)
        )

    def sample_initial_states(self, n, rng):
        return rng.uniform(-0.05, 0.05, size=(n, 4))

    def success(self, X, done):
        return ~done


class CartPoleQuadratic(CartPole):
    """CartPole dynamics without termination and stage cost x^T Q x, Q = diag(2,1,8,1):
    the setting of the paper's Monte-Carlo study (BDP Fig. 1 / Fig. 5, App. C.1)."""

    name = "CartPoleQuadratic"
    Qdiag = np.array([2.0, 1.0, 8.0, 1.0])
    cost_min = 0.0

    def step(self, X, A):
        cost = (X**2 * self.Qdiag).sum(1)
        Xn, _, _ = super().step(X, A)
        return Xn, cost, np.zeros(len(X), dtype=bool)

    def is_terminal(self, X):
        return np.zeros(len(X), dtype=bool)


# ---------------------------------------------------------------------------
# Harder (4-D, strongly nonlinear) environments: grid DP is coarse here
# ---------------------------------------------------------------------------


class Acrobot(DeterministicEnv):
    """gymnasium Acrobot-v1 dynamics ("book" equations, one RK4 step of dt = 0.2, torques {-1, 0, 1}).
    State [theta1, theta2, dtheta1, dtheta2]. Cost 1 per step until the tip height
    -cos(theta1) - cos(theta1 + theta2) exceeds 1 (absorbing goal, cost 0), i.e. minus the gym reward."""

    name = "Acrobot"
    n_actions = 3
    gamma = 0.99
    cost_min = 0.0
    dt = 0.2
    torques = np.array([-1.0, 0.0, 1.0])
    m1 = m2 = l1 = 1.0
    lc1 = lc2 = 0.5
    I1 = I2 = 1.0
    g = 9.8
    MAX_VEL_1, MAX_VEL_2 = 4 * np.pi, 9 * np.pi

    def _dsdt(self, S, a):
        th1, th2, dth1, dth2 = S.T
        m1, m2, l1, lc1, lc2, I1, I2, g = self.m1, self.m2, self.l1, self.lc1, self.lc2, self.I1, self.I2, self.g
        d1 = m1 * lc1**2 + m2 * (l1**2 + lc2**2 + 2 * l1 * lc2 * np.cos(th2)) + I1 + I2
        d2 = m2 * (lc2**2 + l1 * lc2 * np.cos(th2)) + I2
        phi2 = m2 * lc2 * g * np.cos(th1 + th2 - np.pi / 2.0)
        phi1 = (-m2 * l1 * lc2 * dth2**2 * np.sin(th2) - 2 * m2 * l1 * lc2 * dth2 * dth1 * np.sin(th2)
                + (m1 * lc1 + m2 * l1) * g * np.cos(th1 - np.pi / 2) + phi2)
        ddth2 = (a + d2 / d1 * phi1 - m2 * l1 * lc2 * dth1**2 * np.sin(th2) - phi2) / (
            m2 * lc2**2 + I2 - d2**2 / d1)
        ddth1 = -(d2 * ddth2 + phi1) / d1
        return np.column_stack([dth1, dth2, ddth1, ddth2])

    def step(self, X, A):
        a = self.torques[np.asarray(A, dtype=np.int64)]
        X = np.asarray(X, dtype=float)
        h = self.dt
        k1 = self._dsdt(X, a)
        k2 = self._dsdt(X + h / 2 * k1, a)
        k3 = self._dsdt(X + h / 2 * k2, a)
        k4 = self._dsdt(X + h * k3, a)
        Xn = X + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        Xn[:, 0] = ((Xn[:, 0] + np.pi) % (2 * np.pi)) - np.pi
        Xn[:, 1] = ((Xn[:, 1] + np.pi) % (2 * np.pi)) - np.pi
        Xn[:, 2] = np.clip(Xn[:, 2], -self.MAX_VEL_1, self.MAX_VEL_1)
        Xn[:, 3] = np.clip(Xn[:, 3], -self.MAX_VEL_2, self.MAX_VEL_2)
        return Xn, np.ones(len(X)), self.is_terminal(Xn)

    def is_terminal(self, X):
        X = np.asarray(X)
        return -np.cos(X[:, 0]) - np.cos(X[:, 1] + X[:, 0]) > 1.0

    def sample_initial_states(self, n, rng):
        return rng.uniform(-0.1, 0.1, size=(n, 4))


class CartPoleSwingUp(DeterministicEnv):
    """Cart-pole swing-up: gym CartPole physics (masses, lengths), pole starts hanging down,
    forces {-10, 0, +10} N, semi-implicit Euler with tau = 0.05, inelastic walls at |x| = 2.4,
    no termination.  theta = 0 is upright.  Smooth cost (1 - cos theta) + 0.05 x^2 + 5e-4 u^2."""

    name = "CartPoleSwingUp"
    n_actions = 3
    gamma = 0.98
    cost_min = 0.0
    gravity, masscart, masspole, length = 9.8, 1.0, 0.1, 0.5
    tau, x_limit = 0.05, 2.4
    forces = np.array([-10.0, 0.0, 10.0])
    u_values = forces
    angle_dims = (2,)

    def step(self, X, A):
        return self.step_u(X, self.forces[np.asarray(A, dtype=np.int64)])

    def step_u(self, X, u):
        x, x_dot, theta, theta_dot = np.asarray(X, dtype=float).T
        cost = (1.0 - np.cos(theta)) + 0.05 * x**2 + 5e-4 * u**2
        total_mass = self.masspole + self.masscart
        pml = self.masspole * self.length
        ct, st = np.cos(theta), np.sin(theta)
        temp = (u + pml * theta_dot**2 * st) / total_mass
        thetaacc = (self.gravity * st - ct * temp) / (self.length * (4.0 / 3.0 - self.masspole * ct**2 / total_mass))
        xacc = temp - pml * thetaacc * ct / total_mass
        x_dot = x_dot + self.tau * xacc
        theta_dot = theta_dot + self.tau * thetaacc
        x = x + self.tau * x_dot
        theta = theta + self.tau * theta_dot
        hit = np.abs(x) > self.x_limit
        x = np.clip(x, -self.x_limit, self.x_limit)
        x_dot = np.where(hit, 0.0, x_dot)
        theta = ((theta + np.pi) % (2 * np.pi)) - np.pi
        return np.column_stack([x, x_dot, theta, theta_dot]), cost, np.zeros(len(x), dtype=bool)

    def sample_initial_states(self, n, rng):
        return np.column_stack([rng.uniform(-0.5, 0.5, n), rng.uniform(-0.1, 0.1, n),
                                np.pi + rng.uniform(-0.2, 0.2, n), rng.uniform(-0.1, 0.1, n)])

    def success(self, X, done):
        return (np.abs(X[:, 2]) < 0.3) & (np.abs(X[:, 3]) < 2.0)


ALL_ENVS = {
    "GridWorld": GridWorld,
    "BusEngine": BusEngine,
    "DoubleIntegrator": DoubleIntegrator,
    "Pendulum": Pendulum,
    "MountainCar": MountainCar,
    "CartPole": CartPole,
    "Acrobot": Acrobot,
    "CartPoleSwingUp": CartPoleSwingUp,
}


def rollout_costs(env, x0, action_seqs, gamma, return_counts=False):
    """Discounted cost of open-loop action sequences from a single state x0.

    action_seqs: int array (B, N). Terminal states are absorbing with zero cost.
    This is S(l, x0) of the BDP paper truncated at horizon N (Eq. 18).
    """
    B, N = action_seqs.shape
    if env.tabular:
        X = np.full(B, x0, dtype=np.int64)
    else:
        X = np.repeat(np.asarray(x0, dtype=float)[None, :], B, axis=0)
    done = np.asarray(env.is_terminal(X), dtype=bool).copy()
    total = np.zeros(B)
    disc = 1.0
    for t in range(N):
        Xn, c, d = env.step(X, action_seqs[:, t])
        total += disc * np.where(done, 0.0, c)
        done = done | d
        X = Xn
        disc *= gamma
        if done.all():
            break
    if return_counts:
        return total, B * N
    return total
