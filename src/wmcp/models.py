import numpy as np

from .protocol import Space
from .server import WorldModel


class PointModel(WorldModel):
    name = "point"
    spaces = {"observation": Space((2,)), "action": Space((2,), low=-1, high=1),
              "latent": Space((2,))}

    def encode(self, observation):
        return observation

    def predict(self, latent, actions):
        return latent[:, None] + 0.25 * np.cumsum(actions, axis=1)

    def score(self, latent, goal):
        delta = latent.astype("float64") - goal
        return np.sum(delta * delta, axis=1)

    def decode(self, latent):
        return latent

    def reset(self):
        return np.zeros((1, 2), dtype="float32")

    def sample_actions(self, batch, horizon):
        return np.random.default_rng().uniform(-1, 1, (batch, horizon, 2))


class InertialModel(PointModel):
    name = "inertial"
    spaces = {**PointModel.spaces, "latent": Space((4,))}

    def encode(self, observation):
        return np.concatenate((observation, np.zeros_like(observation)), axis=1)

    def predict(self, latent, actions):
        position, velocity = latent[:, :2], latent[:, 2:]
        states = []
        for action in actions.swapaxes(0, 1):
            velocity = 0.65 * velocity + 0.15 * action
            position = position + velocity
            states.append(np.concatenate((position, velocity), axis=1))
        return np.stack(states, axis=1)

    def score(self, latent, goal):
        delta = latent.astype("float64") - goal
        return np.sum(delta[:, :2] ** 2, axis=1) + 0.2 * np.sum(delta[:, 2:] ** 2, axis=1)

    def decode(self, latent):
        return latent[:, :2]
