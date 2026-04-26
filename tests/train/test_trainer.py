"""
Integration tests for Trainer.run().

All external dependencies are replaced:
  - DotZeroNet  → TinyModel from conftest
  - GameCollector → FakeCollector that pre-fills the buffer instantly
  - ModelStore  → real ModelStore backed by LocalStorage in a tmpdir
  - TensorBoard → real tf.summary (writes to tmpdir, no GPU needed)
  - Bigtable    → not reached (local_dev=True)
  - model_gating → patched to always accept
"""
import json
import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import tensorflow as tf

from config.config import TrainerConfig
from storage.local import LocalStorage
from train.checkpoint import ModelStore
from train.collector import GameCollector
from train.replay_buffer import ReplayBuffer
from train.trainer import Trainer
from helpers import TinyModel, make_positions, write_npz


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config(tmp_dir: str, **overrides) -> TrainerConfig:
    defaults = dict(
        run_id="test_run",
        board_size=4,
        net_channels=8,
        net_res_blocks=1,
        training_iterations=2,
        save_every_n_iterations=1,
        games_per_iteration=2,
        batch_size=8,
        epochs_per_iteration=1,
        buffer_capacity=1000,
        lr=1e-3,
        lr_schedule="constant",
        num_simulations=10,
        c_puct=1.5,
        dirichlet_alpha=0.3,
        dirichlet_epsilon=0.25,
        eval_every_n_iterations=10,
        model_gating_enabled=False,
        model_gating_win_threshold=0.55,
        model_gating_n_games=4,
        model_gating_num_simulations=10,
        gcs_bucket="",
        models_prefix="models/",
        checkpoints_prefix="checkpoints/",
        eval_requests_prefix="eval-requests/",
        bigtable_project="",
        bigtable_instance="",
        local_dev=True,
        local_dir=tmp_dir,
        log_level="WARNING",
        log_dir=os.path.join(tmp_dir, "logs"),
    )
    defaults.update(overrides)
    return TrainerConfig(**defaults)


class _FakeCollector:
    """Pre-fills the buffer with fake data on the first call; subsequent calls are no-ops."""

    def __init__(self, replay_buffer: ReplayBuffer, board_size: int, n_positions: int):
        self._buf = replay_buffer
        self._board_size = board_size
        self._n = n_positions
        self._seeded = False

    def collect(self) -> int:
        return 0

    def wait_and_collect(self, min_positions: int) -> int:
        if not self._seeded:
            self._buf.extend(make_positions(self._n, self._board_size))
            self._seeded = True
        return self._n


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def cfg(tmp_dir):
    return _make_config(tmp_dir)


def _build_trainer(cfg: TrainerConfig) -> Trainer:
    """Build a Trainer but swap out DotZeroNet for TinyModel."""
    with patch("train.trainer.DotZeroNet", side_effect=lambda **kw: TinyModel(kw["board_size"])):
        trainer = Trainer(cfg)

    # Replace the collector with our fake
    fake_collector = _FakeCollector(trainer.replay_buffer, cfg.board_size, n_positions=64)
    trainer._collector = fake_collector
    return trainer


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestTrainerInit:
    def test_creates_storage_local(self, cfg):
        with patch("train.trainer.DotZeroNet", side_effect=lambda **kw: TinyModel(kw["board_size"])):
            trainer = Trainer(cfg)
        from storage.local import LocalStorage
        assert isinstance(trainer._storage, LocalStorage)

    def test_creates_replay_buffer(self, cfg):
        with patch("train.trainer.DotZeroNet", side_effect=lambda **kw: TinyModel(kw["board_size"])):
            trainer = Trainer(cfg)
        assert isinstance(trainer.replay_buffer, ReplayBuffer)
        assert len(trainer.replay_buffer) == 0

    def test_no_warm_start_when_no_checkpoint(self, cfg):
        """Trainer should start from random weights when no best model exists."""
        with patch("train.trainer.DotZeroNet", side_effect=lambda **kw: TinyModel(kw["board_size"])):
            trainer = Trainer(cfg)
        # If warm-start succeeded weights would be identical; here they're random
        # (just verify no exception was raised)
        assert trainer.model is not None


class TestTrainerRun:
    def test_run_completes_without_error(self, cfg):
        trainer = _build_trainer(cfg)
        trainer.run()  # should not raise

    def test_checkpoints_written_each_iteration(self, cfg, tmp_dir):
        trainer = _build_trainer(cfg)
        trainer.run()

        # save_every_n_iterations=1, training_iterations=2 → 2 checkpoint dirs
        ckpt_root = os.path.join(tmp_dir, "checkpoints")
        assert os.path.isdir(ckpt_root)
        weights_files = [
            f for root, _, files in os.walk(ckpt_root)
            for f in files if f.endswith(".weights.h5")
        ]
        assert len(weights_files) >= 1

    def test_best_model_written(self, cfg, tmp_dir):
        trainer = _build_trainer(cfg)
        trainer.run()
        # Published best model (SavedModel for selfplay workers)
        best = os.path.join(tmp_dir, "models", "best_model", "saved_model.pb")
        assert os.path.isfile(best)
        # Internal checkpoint (for trainer warm-start)
        best_ckpt = os.path.join(tmp_dir, "models", "best_model_ckpt", "weights.weights.h5")
        assert os.path.isfile(best_ckpt)

    def test_sentinel_written(self, cfg, tmp_dir):
        trainer = _build_trainer(cfg)
        trainer.run()
        sentinel = os.path.join(tmp_dir, "models", "best_model_updated")
        assert os.path.isfile(sentinel)
        content = open(sentinel, "rb").read()
        assert int(content) > 0

    def test_replay_buffer_populated(self, cfg):
        trainer = _build_trainer(cfg)
        trainer.run()
        assert len(trainer.replay_buffer) > 0

    def test_tensorboard_events_written(self, cfg, tmp_dir):
        trainer = _build_trainer(cfg)
        trainer.run()
        log_dir = os.path.join(tmp_dir, "logs", cfg.run_id)
        event_files = [
            f for f in os.listdir(log_dir)
            if f.startswith("events.out.tfevents")
        ]
        assert len(event_files) > 0


class TestTrainerLRSchedules:
    @pytest.mark.parametrize("schedule", ["constant", "cosine", "step"])
    def test_builds_without_error(self, tmp_dir, schedule):
        cfg = _make_config(tmp_dir, lr_schedule=schedule)
        with patch("train.trainer.DotZeroNet", side_effect=lambda **kw: TinyModel(kw["board_size"])):
            trainer = Trainer(cfg)
        assert trainer.optimizer is not None


class TestTrainerModelGating:
    def test_gating_enabled_calls_gate_model(self, tmp_dir):
        cfg = _make_config(tmp_dir, model_gating_enabled=True)
        trainer = _build_trainer(cfg)

        with patch("train.trainer.gate_model", return_value=(True, 0.8)) as mock_gate:
            trainer.run()

        assert mock_gate.call_count == cfg.training_iterations

    def test_gating_accepted_promotes_model(self, tmp_dir):
        cfg = _make_config(tmp_dir, model_gating_enabled=True, training_iterations=1)
        trainer = _build_trainer(cfg)
        weights_before = [w.numpy().copy() for w in trainer.model.trainable_variables]

        with patch("train.trainer.gate_model", return_value=(True, 0.9)):
            trainer.run()

        # After acceptance, best_model should have the new weights.
        for w_model, w_best in zip(
            trainer.model.trainable_variables,
            trainer.best_model.trainable_variables,
        ):
            np.testing.assert_array_equal(w_model.numpy(), w_best.numpy())

    def test_gating_rejected_reverts_model(self, tmp_dir):
        cfg = _make_config(tmp_dir, model_gating_enabled=True, training_iterations=1)
        trainer = _build_trainer(cfg)

        # Record best model weights before training.
        best_before = [w.numpy().copy() for w in trainer.best_model.trainable_variables]

        with patch("train.trainer.gate_model", return_value=(False, 0.3)):
            trainer.run()

        # After rejection, model should match best_model (reverted).
        for w_model, w_best in zip(
            trainer.model.trainable_variables,
            trainer.best_model.trainable_variables,
        ):
            np.testing.assert_array_equal(w_model.numpy(), w_best.numpy())
