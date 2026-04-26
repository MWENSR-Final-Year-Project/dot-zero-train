import logging
import os
import time

import numpy as np

from train.replay_buffer import ReplayBuffer

log = logging.getLogger(__name__)


class LocalCollector:
    def __init__(
        self,
        replay_buffer: ReplayBuffer,
        local_dir: str,
        run_id: str,
        poll_interval: float = 2.0,
        timeout: float = 600.0,
    ) -> None:
        self._buf = replay_buffer
        self._games_dir = os.path.join(local_dir, "games", run_id)
        self._poll_interval = poll_interval
        self._timeout = timeout

    def _scan_npz(self) -> list[str]:
        if not os.path.isdir(self._games_dir):
            return []
        paths: list[str] = []
        for dirpath, _, filenames in os.walk(self._games_dir):
            for fname in filenames:
                if fname.endswith(".npz"):
                    paths.append(os.path.join(dirpath, fname))
        return paths

    def collect(self) -> int:
        paths = self._scan_npz()
        loaded = 0
        for path in paths:
            try:
                arr = np.load(path)
                states = arr["states"]
                policies = arr["policies"]
                values = arr["values"]
                self._buf.extend(zip(states, policies, values.tolist()))
                loaded += 1
                log.debug("Loaded %s (%d positions)", path, len(states))
            except Exception as exc:
                log.warning("Failed to load %s: %s", path, exc)
                continue
            os.remove(path)
        return loaded

    def wait_and_collect(self, min_positions: int) -> int:
        start = time.time()
        total = 0
        while len(self._buf) < min_positions:
            new = self.collect()
            total += new
            if new:
                log.info(
                    "Collected %d games | Buffer: %d / %d",
                    new,
                    len(self._buf),
                    min_positions,
                )
            if len(self._buf) >= min_positions:
                break
            if time.time() - start > self._timeout:
                raise TimeoutError(
                    f"Timed out waiting for {min_positions} positions in "
                    f"{self._games_dir} "
                    f"(have {len(self._buf)} after {self._timeout}s)"
                )
            log.debug(
                "Buffer %d / %d — waiting %.0fs",
                len(self._buf),
                min_positions,
                self._poll_interval,
            )
            time.sleep(self._poll_interval)
        return total
