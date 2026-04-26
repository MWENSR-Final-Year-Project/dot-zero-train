import math
import numpy as np
import pytest
import tensorflow as tf

from train.network_trainer import train_step
from train.replay_buffer import ReplayBuffer
from helpers import make_positions, TinyModel

EXPECTED_METRICS = {
    "policy_loss",
    "value_loss",
    "total_loss",
    "policy_entropy",
    "grad_norm",
    "weight_norm",
    "policy_max_prob",
    "value_pred_mean",
    "value_pred_std",
}


@pytest.fixture()
def populated_buffer(board_size):
    buf = ReplayBuffer(capacity=1000)
    buf.extend(make_positions(200, board_size))
    return buf


@pytest.fixture()
def optimizer():
    return tf.keras.optimizers.Adam(learning_rate=1e-3)


class TestTrainStepReturnValue:
    def test_returns_all_metric_keys(self, tiny_model, populated_buffer, optimizer, board_size):
        metrics = train_step(tiny_model, populated_buffer, optimizer, batch_size=32)
        assert metrics is not None
        assert EXPECTED_METRICS.issubset(metrics.keys())

    def test_all_values_are_finite(self, tiny_model, populated_buffer, optimizer):
        metrics = train_step(tiny_model, populated_buffer, optimizer, batch_size=32)
        for k, v in metrics.items():
            assert math.isfinite(v), f"{k}={v} is not finite"

    def test_total_loss_equals_sum(self, tiny_model, populated_buffer, optimizer):
        metrics = train_step(tiny_model, populated_buffer, optimizer, batch_size=32)
        assert metrics["total_loss"] == pytest.approx(
            metrics["policy_loss"] + metrics["value_loss"], abs=1e-5
        )

    def test_returns_none_when_buffer_too_small(self, tiny_model, optimizer, board_size):
        buf = ReplayBuffer(capacity=100)
        buf.extend(make_positions(10, board_size))
        result = train_step(tiny_model, buf, optimizer, batch_size=64)
        assert result is None


class TestTrainStepUpdatesWeights:
    def test_weights_change_after_step(self, tiny_model, populated_buffer, optimizer):
        before = [w.numpy().copy() for w in tiny_model.trainable_variables]
        train_step(tiny_model, populated_buffer, optimizer, batch_size=32)
        after = [w.numpy() for w in tiny_model.trainable_variables]
        changed = any(not np.array_equal(b, a) for b, a in zip(before, after))
        assert changed, "No weights changed after a training step"

    def test_loss_decreases_over_steps(self, tiny_model, populated_buffer, optimizer):
        """Loss should trend downward over many steps on the same data."""
        losses = []
        for _ in range(20):
            m = train_step(tiny_model, populated_buffer, optimizer, batch_size=64)
            losses.append(m["total_loss"])
        assert losses[-1] < losses[0], "Loss did not decrease after 20 steps"
