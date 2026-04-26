import os
import numpy as np
import pytest
import tensorflow as tf

from storage.local import LocalStorage
from train.checkpoint import ModelStore
from helpers import TinyModel


@pytest.fixture()
def store(tmp_dir):
    storage = LocalStorage(tmp_dir)
    return ModelStore(storage, bucket="", local_dev=True, local_dir=tmp_dir)


def _built_model(board_size: int) -> TinyModel:
    m = TinyModel(board_size)
    m(tf.zeros([1, 4, board_size + 1, board_size + 1]))
    return m


@pytest.fixture()
def model_a(board_size):
    return _built_model(board_size)


@pytest.fixture()
def model_b(board_size):
    return _built_model(board_size)

class TestSave:
    def test_save_creates_weights_file(self, store, model_a, tmp_dir):
        store.save(model_a, "checkpoints/ckpt_000001/")
        weights = os.path.join(tmp_dir, "checkpoints", "ckpt_000001", "weights.weights.h5")
        assert os.path.isfile(weights)

    def test_save_overwrites_previous(self, store, model_a, tmp_dir):
        store.save(model_a, "checkpoints/ckpt/")
        store.save(model_a, "checkpoints/ckpt/")
        weights = os.path.join(tmp_dir, "checkpoints", "ckpt", "weights.weights.h5")
        assert os.path.isfile(weights)


class TestLoad:
    def test_load_returns_false_when_missing(self, store, model_b):
        result = store.load(model_b, "checkpoints/nonexistent/")
        assert result is False

    def test_load_returns_true_on_success(self, store, model_a, model_b):
        store.save(model_a, "checkpoints/best/")
        result = store.load(model_b, "checkpoints/best/")
        assert result is True

    def test_loaded_weights_match_saved(self, store, model_a, model_b):
        store.save(model_a, "checkpoints/best/")
        store.load(model_b, "checkpoints/best/")
        for w_a, w_b in zip(model_a.get_weights(), model_b.get_weights()):
            np.testing.assert_array_equal(w_a, w_b)

    def test_roundtrip_preserves_outputs(self, store, model_a, model_b, board_size):
        dummy = tf.zeros([2, 4, board_size + 1, board_size + 1])
        policy_before, value_before = model_a(dummy)

        store.save(model_a, "checkpoints/ckpt/")
        store.load(model_b, "checkpoints/ckpt/")
        policy_after, value_after = model_b(dummy)

        np.testing.assert_allclose(
            policy_before.numpy(), policy_after.numpy(), atol=1e-5
        )
        np.testing.assert_allclose(
            value_before.numpy(), value_after.numpy(), atol=1e-5
        )

class TestPublish:
    def test_publish_creates_savedmodel_pb(self, store, model_a, tmp_dir):
        store.publish(model_a, "models/best_model/")
        saved_model_pb = os.path.join(tmp_dir, "models", "best_model", "saved_model.pb")
        assert os.path.isfile(saved_model_pb)

    def test_publish_does_not_raise(self, store, model_a):
        store.publish(model_a, "models/best_model/")
