import os

import pytest

from helpers import make_positions, write_npz
from train.collector.local import LocalCollector
from train.replay_buffer import ReplayBuffer

RUN_ID = "test_run"


@pytest.fixture()
def buf():
    return ReplayBuffer(capacity=10_000)


@pytest.fixture()
def collector(buf, tmp_dir):
    return LocalCollector(buf, tmp_dir, RUN_ID, poll_interval=0.05, timeout=5.0)


def games_dir(tmp_dir: str) -> str:
    return os.path.join(tmp_dir, "games", RUN_ID)


class TestCollect:
    def test_empty_directory_returns_zero(self, collector, buf):
        assert collector.collect() == 0
        assert len(buf) == 0

    def test_missing_directory_returns_zero(self, collector, buf):
        assert collector.collect() == 0

    def test_loads_single_npz(self, collector, buf, tmp_dir):
        positions = make_positions(10)
        write_npz(os.path.join(games_dir(tmp_dir), "w0", "game0.npz"), positions)
        loaded = collector.collect()
        assert loaded == 1
        assert len(buf) == 10

    def test_loads_multiple_npz_files(self, collector, buf, tmp_dir):
        for i in range(3):
            write_npz(
                os.path.join(games_dir(tmp_dir), "w0", f"game{i}.npz"),
                make_positions(5),
            )
        loaded = collector.collect()
        assert loaded == 3
        assert len(buf) == 15

    def test_deletes_files_after_loading(self, collector, tmp_dir):
        path = os.path.join(games_dir(tmp_dir), "w0", "game.npz")
        write_npz(path, make_positions(5))
        collector.collect()
        assert not os.path.exists(path)

    def test_loads_from_multiple_worker_subdirs(self, collector, buf, tmp_dir):
        for worker in ("w0", "w1", "w2"):
            write_npz(
                os.path.join(games_dir(tmp_dir), worker, "game.npz"),
                make_positions(4),
            )
        collector.collect()
        assert len(buf) == 12

    def test_corrupt_file_is_skipped(self, collector, buf, tmp_dir):
        bad = os.path.join(games_dir(tmp_dir), "w0", "bad.npz")
        os.makedirs(os.path.dirname(bad), exist_ok=True)
        with open(bad, "wb") as f:
            f.write(b"not a valid npz")
        good = os.path.join(games_dir(tmp_dir), "w0", "good.npz")
        write_npz(good, make_positions(5))
        collector.collect()
        assert len(buf) == 5
        assert not os.path.exists(good)

    def test_second_collect_loads_only_new_files(self, collector, buf, tmp_dir):
        write_npz(os.path.join(games_dir(tmp_dir), "w0", "game0.npz"), make_positions(5))
        collector.collect()
        write_npz(os.path.join(games_dir(tmp_dir), "w0", "game1.npz"), make_positions(3))
        collector.collect()
        assert len(buf) == 8


class TestWaitAndCollect:
    def test_returns_immediately_when_buffer_already_full(self, buf, tmp_dir):
        positions = make_positions(20)
        write_npz(os.path.join(games_dir(tmp_dir), "w0", "game.npz"), positions)
        collector = LocalCollector(buf, tmp_dir, RUN_ID, poll_interval=0.05, timeout=5.0)
        collector.collect()  # pre-fill
        total = collector.wait_and_collect(min_positions=10)
        # Nothing new to load, already satisfied
        assert len(buf) >= 10

    def test_times_out_when_no_data(self, buf, tmp_dir):
        collector = LocalCollector(buf, tmp_dir, RUN_ID, poll_interval=0.05, timeout=0.2)
        with pytest.raises(TimeoutError):
            collector.wait_and_collect(min_positions=100)

    def test_collects_until_threshold_met(self, buf, tmp_dir):
        collector = LocalCollector(buf, tmp_dir, RUN_ID, poll_interval=0.05, timeout=5.0)

        # Write files in a background thread to simulate arriving data.
        import threading

        def produce():
            import time
            time.sleep(0.1)
            for i in range(4):
                write_npz(
                    os.path.join(games_dir(tmp_dir), "w0", f"game{i}.npz"),
                    make_positions(10),
                )
                time.sleep(0.05)

        t = threading.Thread(target=produce, daemon=True)
        t.start()
        collector.wait_and_collect(min_positions=30)
        t.join(timeout=5)
        assert len(buf) >= 30
