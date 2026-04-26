import random
from collections import deque

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int = 100_000) -> None:
        self._buf: deque = deque(maxlen=capacity)

    def push(self, state: np.ndarray, policy: np.ndarray, value: float) -> None:
        self._buf.append((
            np.asarray(state, dtype=np.float32),
            np.asarray(policy, dtype=np.float32),
            float(value),
        ))

    def extend(self, data_list) -> None:
        for s, p, v in data_list:
            self.push(s, p, v)

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        batch = random.sample(self._buf, batch_size)
        states, policies, values = zip(*batch)
        return (
            np.stack(states).astype(np.float32),
            np.stack(policies).astype(np.float32),
            np.array(values, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self._buf)
