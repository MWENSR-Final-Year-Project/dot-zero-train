import os
import pytest
from config.config import load_config, TrainerConfig


REQUIRED = {
    "RUN_ID": "test_run",
    "BOARD_SIZE": "4",
}

_OPTIONAL_VARS = [
    "GCS_BUCKET", "BIGTABLE_PROJECT", "BIGTABLE_INSTANCE",
    "NET_CHANNELS", "NET_RES_BLOCKS",
    "MODELS_PREFIX", "CHECKPOINTS_PREFIX", "EVAL_REQUESTS_PREFIX",
    "TRAINING_ITERATIONS", "SAVE_EVERY_N_ITERATIONS", "GAMES_PER_ITERATION",
    "BATCH_SIZE", "EPOCHS_PER_ITERATION", "BUFFER_CAPACITY",
    "LR", "LR_SCHEDULE",
    "NUM_SIMULATIONS", "C_PUCT", "DIRICHLET_ALPHA", "DIRICHLET_EPSILON",
    "EVAL_EVERY_N_ITERATIONS",
    "MODEL_GATING_ENABLED", "MODEL_GATING_WIN_THRESHOLD",
    "MODEL_GATING_N_GAMES", "MODEL_GATING_NUM_SIMULATIONS",
    "LOCAL_DEV", "LOCAL_DIR", "LOG_LEVEL", "LOG_DIR",
]


def _set_env(monkeypatch, extra: dict | None = None):
    provided = set(REQUIRED) | set(extra or {})
    for var in _OPTIONAL_VARS:
        if var not in provided:
            monkeypatch.delenv(var, raising=False)
    for k, v in REQUIRED.items():
        monkeypatch.setenv(k, v)
    for k, v in (extra or {}).items():
        monkeypatch.setenv(k, v)


class TestLoadConfigDefaults:
    def test_required_fields_parsed(self, monkeypatch):
        _set_env(monkeypatch, {"LOCAL_DEV": "true"})
        cfg = load_config()
        assert cfg.run_id == "test_run"
        assert cfg.board_size == 4

    def test_defaults_applied(self, monkeypatch):
        _set_env(monkeypatch, {"LOCAL_DEV": "true"})
        cfg = load_config()
        assert cfg.net_channels == 64
        assert cfg.net_res_blocks == 6
        assert cfg.training_iterations == 100
        assert cfg.batch_size == 256
        assert cfg.epochs_per_iteration == 5
        assert cfg.lr_schedule == "constant"
        assert cfg.model_gating_enabled is True
        assert cfg.models_prefix == "models/"
        assert cfg.local_dev is True
        assert cfg.local_dir == ".local"
        assert cfg.log_level == "INFO"

    def test_local_dev_skips_gcp_required(self, monkeypatch):
        _set_env(monkeypatch, {"LOCAL_DEV": "true"})
        cfg = load_config()
        assert cfg.gcs_bucket == ""
        assert cfg.bigtable_project == ""
        assert cfg.bigtable_instance == ""

    def test_gcp_mode_requires_gcs_bucket(self, monkeypatch):
        _set_env(monkeypatch)
        monkeypatch.delenv("LOCAL_DEV", raising=False)
        monkeypatch.setenv("BIGTABLE_PROJECT", "proj")
        monkeypatch.setenv("BIGTABLE_INSTANCE", "inst")
        with pytest.raises(RuntimeError, match="GCS_BUCKET"):
            load_config()

    def test_gcp_mode_requires_bigtable_project(self, monkeypatch):
        _set_env(monkeypatch)
        monkeypatch.delenv("LOCAL_DEV", raising=False)
        monkeypatch.setenv("GCS_BUCKET", "bucket")
        monkeypatch.setenv("BIGTABLE_INSTANCE", "inst")
        with pytest.raises(RuntimeError, match="BIGTABLE_PROJECT"):
            load_config()

    def test_missing_run_id_raises(self, monkeypatch):
        monkeypatch.setenv("BOARD_SIZE", "4")
        monkeypatch.setenv("LOCAL_DEV", "true")
        monkeypatch.delenv("RUN_ID", raising=False)
        with pytest.raises(RuntimeError, match="RUN_ID"):
            load_config()

    def test_missing_board_size_raises(self, monkeypatch):
        monkeypatch.setenv("RUN_ID", "r")
        monkeypatch.setenv("LOCAL_DEV", "true")
        monkeypatch.delenv("BOARD_SIZE", raising=False)
        with pytest.raises(RuntimeError, match="BOARD_SIZE"):
            load_config()


class TestLoadConfigOverrides:
    def test_numeric_overrides(self, monkeypatch):
        _set_env(monkeypatch, {
            "LOCAL_DEV": "true",
            "NET_CHANNELS": "128",
            "NET_RES_BLOCKS": "10",
            "BATCH_SIZE": "512",
            "TRAINING_ITERATIONS": "50",
            "LR": "0.01",
        })
        cfg = load_config()
        assert cfg.net_channels == 128
        assert cfg.net_res_blocks == 10
        assert cfg.batch_size == 512
        assert cfg.training_iterations == 50
        assert cfg.lr == pytest.approx(0.01)

    def test_lr_schedule_override(self, monkeypatch):
        _set_env(monkeypatch, {"LOCAL_DEV": "true", "LR_SCHEDULE": "cosine"})
        cfg = load_config()
        assert cfg.lr_schedule == "cosine"

    def test_model_gating_disabled(self, monkeypatch):
        _set_env(monkeypatch, {"LOCAL_DEV": "true", "MODEL_GATING_ENABLED": "false"})
        cfg = load_config()
        assert cfg.model_gating_enabled is False

    def test_truthy_local_dev_variants(self, monkeypatch):
        for val in ("1", "true", "True", "TRUE", "yes"):
            _set_env(monkeypatch, {"LOCAL_DEV": val})
            cfg = load_config()
            assert cfg.local_dev is True

    def test_result_is_frozen(self, monkeypatch):
        _set_env(monkeypatch, {"LOCAL_DEV": "true"})
        cfg = load_config()
        with pytest.raises(Exception):
            cfg.run_id = "other"
