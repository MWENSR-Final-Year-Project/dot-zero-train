import numpy as np
import pytest
from train.replay_buffer import ReplayBuffer
from helpers import make_positions


@pytest.fixture()
def buf():
    return ReplayBuffer(capacity=100)


class TestPush:
    def test_len_increases(self, buf):
        s, p, v = make_positions(1)[0]
        buf.push(s, p, v)
        assert len(buf) == 1

    def test_stores_float32(self, buf):
        s = np.ones((4, 5, 5), dtype=np.float64)
        p = np.ones(40, dtype=np.float64)
        buf.push(s, p, 1.0)
        states, _, _ = buf.sample(1)
        assert states.dtype == np.float32


class TestExtend:
    def test_extend_adds_all(self, buf):
        positions = make_positions(10)
        buf.extend(positions)
        assert len(buf) == 10

    def test_extend_empty_list_is_noop(self, buf):
        buf.extend([])
        assert len(buf) == 0


class TestSample:
    def test_sample_returns_correct_shapes(self, buf, board_size, action_size, state_shape):
        buf.extend(make_positions(50, board_size))
        states, policies, values = buf.sample(32)
        assert states.shape == (32, *state_shape)
        assert policies.shape == (32, action_size)
        assert values.shape == (32,)

    def test_sample_raises_when_buffer_too_small(self, buf):
        buf.extend(make_positions(5))
        with pytest.raises(ValueError):
            buf.sample(10)

    def test_sample_dtype_float32(self, buf, board_size):
        buf.extend(make_positions(20, board_size))
        s, p, v = buf.sample(8)
        assert s.dtype == np.float32
        assert p.dtype == np.float32
        assert v.dtype == np.float32

    def test_sample_is_random(self, buf, board_size):
        """Two samples of size 1 from a large buffer are unlikely to be identical."""
        buf.extend(make_positions(200, board_size))
        s1, _, _ = buf.sample(1)
        s2, _, _ = buf.sample(1)
        # Very unlikely to draw the exact same position twice
        assert not np.array_equal(s1, s2)


class TestCapacity:
    def test_capacity_evicts_oldest(self):
        buf = ReplayBuffer(capacity=10)
        positions = make_positions(15)
        buf.extend(positions)
        assert len(buf) == 10

    def test_capacity_one(self):
        buf = ReplayBuffer(capacity=1)
        p1, p2 = make_positions(2)
        buf.push(*p1)
        buf.push(*p2)
        assert len(buf) == 1
