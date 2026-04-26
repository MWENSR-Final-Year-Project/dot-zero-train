import logging
import struct
import time
from typing import Tuple

import numpy as np
from google.cloud import bigtable

from train.replay_buffer import ReplayBuffer

log = logging.getLogger(__name__)


class BigtableCollector:
    def __init__(
        self,
        replay_buffer: ReplayBuffer,
        project: str,
        instance_id: str,
        run_id: str,
        state_shape: Tuple[int, ...],
        action_size: int,
        poll_interval: float = 5.0,
        timeout: float = 600.0,
    ) -> None:
        self._buf = replay_buffer
        self._project = project
        self._instance_id = instance_id
        self._run_id = run_id
        self._state_shape = state_shape
        self._action_size = action_size
        self._poll_interval = poll_interval
        self._timeout = timeout

        self._client = None
        self._table = None
        self._last_row_key: bytes = f"{run_id}#".encode()

    def _get_table(self):
        if self._table is None:
            self._client = bigtable.Client(project=self._project, admin=False)
            self._table = self._client.instance(self._instance_id).table("game_queue")
        return self._table

    def collect(self) -> int:

        table = self._get_table()
        end_key = f"{self._run_id}$".encode()
        loaded = 0
        new_last_key: bytes | None = None

        for row in table.read_rows(
            start_key=self._last_row_key,
            end_key=end_key,
            end_inclusive=False,
        ):
            try:
                state_bytes = row.cells["game"][b"state"][0].value
                policy_bytes = row.cells["game"][b"policy"][0].value
                value_bytes = row.cells["game"][b"value"][0].value

                state = np.frombuffer(state_bytes, dtype=np.float32).reshape(self._state_shape)
                policy = np.frombuffer(policy_bytes, dtype=np.float32).reshape(self._action_size)
                value = struct.unpack(">f", value_bytes)[0]

                self._buf.extend([(state, policy, value)])
                loaded += 1
                new_last_key = row.row_key
            except Exception as exc:
                log.warning("Failed to parse row %s: %s", row.row_key, exc)

        if new_last_key is not None:
            self._last_row_key = new_last_key + b"\x00"

        log.debug("Bigtable scan: %d new positions", loaded)
        return loaded

    def wait_and_collect(self, min_positions: int) -> int:
        start = time.time()
        total = 0
        while len(self._buf) < min_positions:
            new = self.collect()
            total += new
            if new:
                log.info(
                    "Collected %d positions | Buffer: %d / %d",
                    new,
                    len(self._buf),
                    min_positions,
                )
            if len(self._buf) >= min_positions:
                break
            if time.time() - start > self._timeout:
                raise TimeoutError(
                    f"Timed out waiting for {min_positions} positions in Bigtable "
                    f"(have {len(self._buf)} after {self._timeout}s)"
                )
            log.debug(
                "Buffer %d / %d — polling in %.0fs",
                len(self._buf),
                min_positions,
                self._poll_interval,
            )
            time.sleep(self._poll_interval)
        return total
