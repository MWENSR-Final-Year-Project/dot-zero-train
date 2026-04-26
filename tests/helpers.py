import os

import numpy as np
import tensorflow as tf


class TinyModel(tf.keras.Model):
    def __init__(self, board_size: int = 4):
        super().__init__()
        self.board_size = board_size
        self.action_size = 2 * board_size * (board_size + 1)
        self._body = tf.keras.layers.Dense(16, activation="relu")
        self._policy_head = tf.keras.layers.Dense(self.action_size)
        self._value_head = tf.keras.layers.Dense(1, activation="tanh")

    def call(self, x, training=False):
        flat = tf.reshape(x, [tf.shape(x)[0], -1])
        h = self._body(flat)
        return self._policy_head(h), self._value_head(h)

def make_positions(n: int, board_size: int = 4) -> list:
    action_size = 2 * board_size * (board_size + 1)
    state_shape = (4, board_size + 1, board_size + 1)
    rng = np.random.default_rng(0)
    positions = []
    for _ in range(n):
        state = rng.random(state_shape).astype(np.float32)
        policy_raw = rng.random(action_size).astype(np.float32)
        policy = policy_raw / policy_raw.sum()
        value = float(rng.uniform(-1, 1))
        positions.append((state, policy, value))
    return positions


def write_npz(path: str, positions: list) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    states = np.stack([s for s, _, _ in positions])
    policies = np.stack([p for _, p, _ in positions])
    values = np.array([v for _, _, v in positions], dtype=np.float32)
    np.savez(path, states=states, policies=policies, values=values)
