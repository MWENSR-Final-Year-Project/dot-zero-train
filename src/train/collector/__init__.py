from typing import Protocol

from config.config import TrainerConfig
from train.collector.bigtable import BigtableCollector
from train.collector.local import LocalCollector
from train.replay_buffer import ReplayBuffer


class GameCollector(Protocol):
    def collect(self) -> int:
        ...

    def wait_and_collect(self, min_positions: int) -> int:
        ...


def get_collector(cfg: TrainerConfig, replay_buffer: ReplayBuffer) -> GameCollector:
    if cfg.local_dev:
        return LocalCollector(replay_buffer, cfg.local_dir, cfg.run_id)

    board_size = cfg.board_size
    state_shape = (board_size + 1, board_size + 1, 4)
    action_size = 2 * board_size * (board_size + 1)
    return BigtableCollector(
        replay_buffer=replay_buffer,
        project=cfg.bigtable_project,
        instance_id=cfg.bigtable_instance,
        run_id=cfg.run_id,
        state_shape=state_shape,
        action_size=action_size,
    )
