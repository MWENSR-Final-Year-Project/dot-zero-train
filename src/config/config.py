import os
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainerConfig:
    # Experiment
    run_id: str

    # Board
    board_size: int

    # Model architecture — must match selfplay workers
    net_channels: int
    net_res_blocks: int

    # Training hyperparameters
    training_iterations: int
    save_every_n_iterations: int
    games_per_iteration: int
    batch_size: int
    epochs_per_iteration: int
    buffer_capacity: int
    lr: float
    lr_schedule: str  # "constant" | "cosine" | "step"

    # PUCT (used during model gating)
    num_simulations: int
    c_puct: float
    dirichlet_alpha: float
    dirichlet_epsilon: float

    # Evaluation
    eval_every_n_iterations: int
    model_gating_enabled: bool
    model_gating_win_threshold: float
    model_gating_n_games: int
    model_gating_num_simulations: int

    # Storage (GCS)
    gcs_bucket: str
    models_prefix: str
    checkpoints_prefix: str
    eval_requests_prefix: str

    # Game store (Bigtable)
    bigtable_project: str
    bigtable_instance: str

    # Local dev
    local_dev: bool
    local_dir: str

    # Logging
    log_level: str
    log_dir: str


def load_config() -> TrainerConfig:
    def _require(name: str) -> str:
        value = os.environ.get(name, "").strip()
        if not value:
            raise RuntimeError(f"Required environment variable {name!r} is not set")
        return value

    local_dev = os.environ.get("LOCAL_DEV", "").lower() in ("1", "true", "yes")

    return TrainerConfig(
        run_id=_require("RUN_ID"),
        board_size=int(_require("BOARD_SIZE")),
        net_channels=int(os.environ.get("NET_CHANNELS", "64")),
        net_res_blocks=int(os.environ.get("NET_RES_BLOCKS", "6")),
        training_iterations=int(os.environ.get("TRAINING_ITERATIONS", "100")),
        save_every_n_iterations=int(os.environ.get("SAVE_EVERY_N_ITERATIONS", "5")),
        games_per_iteration=int(os.environ.get("GAMES_PER_ITERATION", "16")),
        batch_size=int(os.environ.get("BATCH_SIZE", "256")),
        epochs_per_iteration=int(os.environ.get("EPOCHS_PER_ITERATION", "5")),
        buffer_capacity=int(os.environ.get("BUFFER_CAPACITY", "100000")),
        lr=float(os.environ.get("LR", "1e-3")),
        lr_schedule=os.environ.get("LR_SCHEDULE", "constant"),
        num_simulations=int(os.environ.get("NUM_SIMULATIONS", "200")),
        c_puct=float(os.environ.get("C_PUCT", "1.5")),
        dirichlet_alpha=float(os.environ.get("DIRICHLET_ALPHA", "0.3")),
        dirichlet_epsilon=float(os.environ.get("DIRICHLET_EPSILON", "0.25")),
        eval_every_n_iterations=int(os.environ.get("EVAL_EVERY_N_ITERATIONS", "10")),
        model_gating_enabled=os.environ.get("MODEL_GATING_ENABLED", "true").lower() in ("1", "true", "yes"),
        model_gating_win_threshold=float(os.environ.get("MODEL_GATING_WIN_THRESHOLD", "0.55")),
        model_gating_n_games=int(os.environ.get("MODEL_GATING_N_GAMES", "20")),
        model_gating_num_simulations=int(os.environ.get("MODEL_GATING_NUM_SIMULATIONS", "100")),
        gcs_bucket="" if local_dev else _require("GCS_BUCKET"),
        models_prefix=os.environ.get("MODELS_PREFIX", "models/"),
        checkpoints_prefix=os.environ.get("CHECKPOINTS_PREFIX", "checkpoints/"),
        eval_requests_prefix=os.environ.get("EVAL_REQUESTS_PREFIX", "eval-requests/"),
        bigtable_project="" if local_dev else _require("BIGTABLE_PROJECT"),
        bigtable_instance="" if local_dev else _require("BIGTABLE_INSTANCE"),
        local_dev=local_dev,
        local_dir=os.environ.get("LOCAL_DIR", ".local"),
        log_level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        log_dir=os.environ.get("LOG_DIR", "/tmp/dotzero-logs"),
    )
