from types import SimpleNamespace

import numpy as np

from wmcp.models import PointModel
from wmcp.planner import plan


def test_search_with_one_candidate_per_batch():
    model = PointModel()
    client = SimpleNamespace(
        contract=SimpleNamespace(spaces=model.spaces, max_batch=1, max_horizon=1),
        predict=model.predict,
        score=model.score,
    )
    start = np.zeros((1, 2), dtype="float32")
    goal = np.full((1, 2), 0.25, dtype="float32")
    actions = plan(client, start, goal, np.random.default_rng(1))
    end = client.predict(start, actions[None, :])[:, -1]
    assert client.score(end, goal)[0] < client.score(start, goal)[0]
