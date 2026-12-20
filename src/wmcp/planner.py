import numpy as np

from .protocol import DTYPES


def plan(client, state, goal, rng, *, horizon=8, population=128, iterations=5):
    """CEM plan for one batched latent/goal pair; returns [H, *A]."""
    contract = client.contract
    action = contract.spaces["action"]
    if action.low is None or action.high is None:
        raise ValueError("the CEM reference planner requires bounded actions")
    batch, horizon = min(population, contract.max_batch), min(horizon, contract.max_horizon)
    if min(batch, horizon, iterations) < 1:
        raise ValueError("CEM sizes and iteration count must be positive")
    dtype = DTYPES[action.dtype]
    low, high = action.low, action.high
    shape = (horizon, *action.shape)
    mean = np.full(shape, 0.5 * low + 0.5 * high)
    scale = 0.5 * high - 0.5 * low
    deviation = np.full(shape, scale)
    states = np.repeat(state, batch, axis=0)
    goals = np.repeat(goal, batch, axis=0)
    best, best_cost = None, float("inf")
    for _ in range(iterations):
        actions = np.clip(rng.normal(mean, deviation, size=(batch, *shape)), low, high).astype(dtype)
        if batch > 1:
            actions[0] = mean
        end = client.predict(states, actions)[:, -1]
        cost = client.score(end, goals)
        rank = np.argsort(cost)
        if cost[rank[0]] < best_cost:
            best, best_cost = actions[rank[0]].copy(), cost[rank[0]]
        elite = actions[rank[:max(1, batch // 8)]].astype("float64")
        mean = np.clip(elite.mean(axis=0), low, high)
        deviation = np.maximum(elite.std(axis=0), 0.05 * scale)
    return best
