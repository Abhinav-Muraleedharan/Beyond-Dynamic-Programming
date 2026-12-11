"""Checks that the vectorised experiment code reproduces the repo algorithms and gym dynamics."""

import numpy as np
import pytest

from deterministic_experiments import envs as E
from deterministic_experiments import slp
from deterministic_experiments.baselines import finite_horizon_dp, policy_iteration, value_iteration
from src.utils.fractal import Fractal


def _repo_digits(real_number, num_bits, base):
    # copy of src/score_life_programming/exact_methods.py::_real_to_action_sequence_base
    # (importing that module needs gym-era deps; logic is identical)
    if real_number == 0:
        return "." + "0" * num_bits
    elif real_number == 1:
        return "." + str(base - 1) * num_bits
    result, cur = ".", real_number
    for _ in range(num_bits):
        cur *= base
        d = int(cur)
        result += str(d)
        cur -= d
    return result


@pytest.mark.parametrize("M", [2, 3, 4])
def test_digits_match_repo(M):
    rng = np.random.default_rng(0)
    ls = np.concatenate([[0.0, 1.0, 0.5, 0.25], rng.random(200)])
    N = 25  # within float precision for all bases
    ours = slp.life_values_to_actions(ls, N, M)
    for l, row in zip(ls, ours):
        ref = [int(c) for c in _repo_digits(float(l), N, M)[1:]]
        assert list(row) == ref


@pytest.mark.parametrize("M", [2, 3, 4])
def test_dyadic_sequences(M):
    J, N = 6, 30
    a = slp.dyadic_action_sequences(J, N, M)
    b = slp.life_values_to_actions(np.arange(2**J + 1) / 2**J, N, M)
    assert np.array_equal(a, b)


def test_fractal_matches_repo_class():
    rng = np.random.default_rng(1)
    J = 7
    vals = rng.normal(size=2**J + 1).cumsum()
    fs = slp.FaberSchauder.from_node_values(vals, J)
    coeffs = []
    k = 0
    for j in range(J):
        coeffs.append(list(fs.alpha[k : k + 2**j]))
        k += 2**j
    ref = Fractal(fs.a0, fs.a1, coeffs, 0)
    ls = rng.random(50)
    assert np.allclose(fs(ls), [ref.compute_fractal(l) for l in ls])
    for l in ls[:20]:
        assert np.isclose(fs.grad(l), ref._grad_fractal(l))
    # truncated expansion interpolates the nodes
    nodes = np.arange(2**J + 1) / 2**J
    assert np.allclose(fs(nodes), vals)


def test_faber_schauder_coefficients_match_repo_formula():
    env = E.CartPole()
    x = np.array([0.01, 0.0, 0.02, 0.0])
    J, N, g = 4, 40, 0.9
    fs = slp.faber_schauder(env, x, J, N, g)
    S = lambda l: slp.score_life(env, x, [l], N, g)[0]
    assert np.isclose(fs.a0, S(0.0))
    assert np.isclose(fs.a1, S(1.0) - S(0.0))
    k = 0
    for j in range(J):
        for i in range(2**j):
            ref = S((2 * i + 1) / 2 ** (j + 1)) - 0.5 * (S(i / 2**j) + S((i + 1) / 2**j))
            assert np.isclose(fs.alpha[k], ref)
            k += 1


@pytest.mark.parametrize(
    "gym_id,ours",
    [("CartPole-v1", E.CartPole), ("MountainCar-v0", E.MountainCar)],
)
def test_dynamics_match_gymnasium(gym_id, ours):
    gym = pytest.importorskip("gymnasium")
    env = gym.make(gym_id).unwrapped
    o = ours()
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=0)
    x = np.array(env.state, dtype=float)
    for _ in range(60):
        a = int(rng.integers(o.n_actions))
        obs, r, term, _, _ = env.step(a)
        x, c, d = o.step(x[None], np.array([a]))
        x = x[0]
        assert np.allclose(x, np.array(env.state, dtype=float), atol=1e-6)
        assert bool(d[0]) == bool(term)
        assert np.isclose(c[0], -r if gym_id == "CartPole-v1" else 1.0)
        if term:
            break


def test_pendulum_matches_gymnasium():
    gym = pytest.importorskip("gymnasium")
    env = gym.make("Pendulum-v1").unwrapped
    o = E.Pendulum()
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(50):
        a = int(rng.integers(3))
        th0 = env.state.copy()
        _, r, _, _, _ = env.step(np.array([o.torques[a]], dtype=np.float32))
        x, c, _ = o.step(th0[None].astype(float), np.array([a]))
        assert np.isclose(c[0], -r, atol=1e-4)
        dth = (x[0, 0] - env.state[0] + np.pi) % (2 * np.pi) - np.pi
        assert abs(dth) < 1e-4 and np.isclose(x[0, 1], env.state[1], atol=1e-4)


def test_tabular_dp_consistency():
    for env in (E.GridWorld(), E.BusEngine()):
        V, pi, _, _ = value_iteration(env.T, env.C, env.gamma)
        V2, pi2, _ = policy_iteration(env.T, env.C, env.gamma)
        assert np.allclose(V, V2, atol=1e-6)
        VN = finite_horizon_dp(env.T, env.C, env.gamma, 400)
        assert np.allclose(V, VN, atol=1e-4)
        # S(l, x) >= J*(x) for any l (Eq. 19)
        for x in env.valid_states[:10]:
            s = slp.score_life(env, x, np.random.default_rng(0).random(100), 300, env.gamma)
            assert (s >= V[x] - 1e-6).all()
