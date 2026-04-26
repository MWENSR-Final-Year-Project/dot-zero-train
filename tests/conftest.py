import pytest

from helpers import TinyModel


@pytest.fixture()
def board_size() -> int:
    return 4


@pytest.fixture()
def action_size(board_size) -> int:
    return 2 * board_size * (board_size + 1)


@pytest.fixture()
def state_shape(board_size) -> tuple:
    return (4, board_size + 1, board_size + 1)


@pytest.fixture()
def tiny_model(board_size):
    import tensorflow as tf
    m = TinyModel(board_size)
    m(tf.zeros([1, 4, board_size + 1, board_size + 1]))
    return m


@pytest.fixture()
def tmp_dir(tmp_path):
    return str(tmp_path)
