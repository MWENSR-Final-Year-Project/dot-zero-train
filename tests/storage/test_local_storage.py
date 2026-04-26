import os
import time
import pytest
from storage.local import LocalStorage


@pytest.fixture()
def store(tmp_dir):
    return LocalStorage(tmp_dir)


BUCKET = ""


class TestUploadDownload:
    def test_roundtrip(self, store):
        store.upload(BUCKET, "a/b/c.bin", b"hello")
        assert store.download(BUCKET, "a/b/c.bin") == b"hello"

    def test_upload_creates_intermediate_dirs(self, store, tmp_dir):
        store.upload(BUCKET, "deep/nested/file.txt", b"data")
        assert os.path.isfile(os.path.join(tmp_dir, "deep", "nested", "file.txt"))

    def test_download_missing_raises(self, store):
        with pytest.raises(FileNotFoundError):
            store.download(BUCKET, "does/not/exist.bin")

    def test_overwrite(self, store):
        store.upload(BUCKET, "x.bin", b"v1")
        store.upload(BUCKET, "x.bin", b"v2")
        assert store.download(BUCKET, "x.bin") == b"v2"


class TestListPrefix:
    def test_lists_blobs_under_prefix(self, store):
        store.upload(BUCKET, "models/best/saved_model.pb", b"pb")
        store.upload(BUCKET, "models/best/variables/var.index", b"idx")
        store.upload(BUCKET, "other/file.txt", b"x")
        blobs = store.list_prefix(BUCKET, "models/")
        assert any("saved_model.pb" in b for b in blobs)
        assert any("var.index" in b for b in blobs)
        assert not any("other" in b for b in blobs)

    def test_missing_prefix_returns_empty(self, store):
        assert store.list_prefix(BUCKET, "nonexistent/") == []

    def test_empty_store_returns_empty(self, store):
        assert store.list_prefix(BUCKET, "anything/") == []


class TestDelete:
    def test_delete_removes_file(self, store, tmp_dir):
        store.upload(BUCKET, "todelete.bin", b"x")
        store.delete(BUCKET, "todelete.bin")
        assert not os.path.exists(os.path.join(tmp_dir, "todelete.bin"))

    def test_delete_nonexistent_is_noop(self, store):
        store.delete(BUCKET, "ghost.bin")  # should not raise


class TestGetUpdatedTime:
    def test_returns_none_for_missing(self, store):
        assert store.get_updated_time(BUCKET, "missing.bin") is None

    def test_returns_datetime_for_existing(self, store):
        from datetime import datetime
        store.upload(BUCKET, "ts.bin", b"x")
        ts = store.get_updated_time(BUCKET, "ts.bin")
        assert ts is not None
        assert isinstance(ts, datetime)
        assert ts.tzinfo is not None  # timezone-aware

    def test_timestamp_updated_after_overwrite(self, store):
        store.upload(BUCKET, "ts.bin", b"v1")
        t1 = store.get_updated_time(BUCKET, "ts.bin")
        time.sleep(0.05)
        store.upload(BUCKET, "ts.bin", b"v2")
        t2 = store.get_updated_time(BUCKET, "ts.bin")
        assert t2 >= t1
