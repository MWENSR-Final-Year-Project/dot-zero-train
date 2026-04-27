import logging
import os
import shutil
import tempfile

import tensorflow as tf

from storage.contracts import StorageBackend

log = logging.getLogger(__name__)

_WEIGHTS_FILE = "weights.weights.h5"


class ModelStore:
    def __init__(
        self,
        storage: StorageBackend,
        bucket: str,
        *,
        local_dev: bool = False,
        local_dir: str = "",
    ) -> None:
        self._storage = storage
        self._bucket = bucket
        self._local_dev = local_dev
        self._local_dir = local_dir
        self._tmpdir = tempfile.mkdtemp(prefix="dotzero-ckpt-")

    def _local_path(self, prefix: str) -> str:
        return os.path.join(self._local_dir, prefix) if self._local_dev else os.path.join(self._tmpdir, prefix)

    def _upload_dir(self, local_dir: str, prefix: str) -> None:
        for root, _, files in os.walk(local_dir):
            for fname in files:
                local_path = os.path.join(root, fname)
                blob_path = prefix + os.path.relpath(local_path, local_dir)
                with open(local_path, "rb") as f:
                    self._storage.upload(self._bucket, blob_path, f.read())

    def _download_dir(self, prefix: str, local_dir: str) -> bool:
        blobs = self._storage.list_prefix(self._bucket, prefix)
        if not blobs:
            return False
        os.makedirs(local_dir, exist_ok=True)
        for blob_path in blobs:
            rel = os.path.relpath(blob_path, prefix)
            dest = os.path.join(local_dir, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            data = self._storage.download(self._bucket, blob_path)
            with open(dest, "wb") as f:
                f.write(data)
        return True

    def save(self, model: tf.keras.Model, prefix: str) -> None:
        if self._local_dev:
            dest_dir = self._local_path(prefix)
            os.makedirs(dest_dir, exist_ok=True)
            model.save_weights(os.path.join(dest_dir, _WEIGHTS_FILE))
            log.debug("Checkpoint saved locally → %s", dest_dir)
        else:
            tmp = os.path.join(self._tmpdir, "save_tmp")
            os.makedirs(tmp, exist_ok=True)
            model.save_weights(os.path.join(tmp, _WEIGHTS_FILE))
            self._upload_dir(tmp, prefix)
            shutil.rmtree(tmp)
            log.debug("Checkpoint uploaded → gs://%s/%s", self._bucket, prefix)

    def load(self, model: tf.keras.Model, prefix: str) -> bool:
        try:
            if self._local_dev:
                ckpt_dir = self._local_path(prefix)
                weights_file = os.path.join(ckpt_dir, _WEIGHTS_FILE)
                if not os.path.isfile(weights_file):
                    return False
                model.load_weights(weights_file)
            else:
                tmp = os.path.join(self._tmpdir, "load_tmp")
                shutil.rmtree(tmp, ignore_errors=True)
                if not self._download_dir(prefix, tmp):
                    return False
                model.load_weights(os.path.join(tmp, _WEIGHTS_FILE))

            log.debug("Checkpoint loaded from %s", prefix)
            return True
        except Exception as exc:
            log.warning("Could not load checkpoint from %s: %s", prefix, exc)
            return False

    def publish(self, model: tf.keras.Model, prefix: str) -> None:
        if self._local_dev:
            dest = self._local_path(prefix)
            os.makedirs(dest, exist_ok=True)
            model.save_weights(os.path.join(dest, _WEIGHTS_FILE))
            log.debug("Model published locally → %s", dest)
        else:
            tmp = os.path.join(self._tmpdir, "publish_tmp")
            os.makedirs(tmp, exist_ok=True)
            model.save_weights(os.path.join(tmp, _WEIGHTS_FILE))
            self._upload_dir(tmp, prefix)
            shutil.rmtree(tmp)
            log.debug("Model published → gs://%s/%s", self._bucket, prefix)
