import os
from datetime import datetime, timezone
from typing import List


class LocalStorage:
    def __init__(self, root_dir: str) -> None:
        self._root = root_dir

    def _path(self, blob_path: str) -> str:
        return os.path.join(self._root, blob_path)

    def upload(self, bucket: str, blob_path: str, data: bytes) -> None:
        dest = self._path(blob_path)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(data)

    def download(self, bucket: str, blob_path: str) -> bytes:
        with open(self._path(blob_path), "rb") as f:
            return f.read()

    def list_prefix(self, bucket: str, prefix: str) -> List[str]:
        base = self._path(prefix)
        if not os.path.exists(base if os.path.isdir(base) else os.path.dirname(base)):
            return []
        results: List[str] = []
        root_dir = self._root
        for dirpath, _, filenames in os.walk(self._root):
            for fname in filenames:
                full = os.path.join(dirpath, fname)
                rel = os.path.relpath(full, root_dir)
                if rel.startswith(prefix):
                    results.append(rel)
        return results

    def delete(self, bucket: str, blob_path: str) -> None:
        path = self._path(blob_path)
        if os.path.exists(path):
            os.remove(path)

    def get_updated_time(self, bucket: str, blob_path: str) -> datetime | None:
        path = self._path(blob_path)
        if not os.path.exists(path):
            return None
        mtime = os.path.getmtime(path)
        return datetime.fromtimestamp(mtime, tz=timezone.utc)
