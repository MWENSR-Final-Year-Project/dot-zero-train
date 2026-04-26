import json
import logging
import os

import tensorflow as tf

from google.cloud import bigtable as bt
from network.model import DotZeroNet
from config.config import TrainerConfig
from storage import GCSStorage, LocalStorage
from storage.contracts import StorageBackend
from train.checkpoint import ModelStore
from train.collector import GameCollector, get_collector
from train.model_gating import gate_model
from train.network_trainer import train_step
from train.replay_buffer import ReplayBuffer

log = logging.getLogger(__name__)


class Trainer:
    def __init__(self, config: TrainerConfig) -> None:
        self.cfg = config

        self._storage: StorageBackend
        if config.local_dev:
            self._storage = LocalStorage(config.local_dir)
            log.info("LOCAL_DEV mode — storage root: %s", config.local_dir)
        else:
            self._storage = GCSStorage()

        self._store = ModelStore(
            self._storage,
            config.gcs_bucket,
            local_dev=config.local_dev,
            local_dir=config.local_dir,
        )

        self.model = DotZeroNet(
            board_size=config.board_size,
            channels=config.net_channels,
            num_res_blocks=config.net_res_blocks,
        )
        self.best_model = DotZeroNet(
            board_size=config.board_size,
            channels=config.net_channels,
            num_res_blocks=config.net_res_blocks,
        )

        _dummy = tf.zeros([1, config.board_size + 1, config.board_size + 1, 4])
        self.model(_dummy)
        self.best_model(_dummy)

        self.optimizer = self._build_optimizer()

        self.replay_buffer = ReplayBuffer(config.buffer_capacity)
        self._collector: GameCollector = get_collector(config, self.replay_buffer)

        self._tb_writer = tf.summary.create_file_writer(
            os.path.join(config.log_dir, config.run_id)
        )

        self._load_best_model()

    def _build_optimizer(self) -> tf.keras.optimizers.Optimizer:
        cfg = self.cfg
        schedule = cfg.lr_schedule.lower()

        if schedule == "cosine":
            lr_fn = tf.keras.optimizers.schedules.CosineDecay(
                initial_learning_rate=cfg.lr,
                decay_steps=cfg.training_iterations,
            )
        elif schedule == "step":
            t = cfg.training_iterations
            boundaries = [t // 3, 2 * t // 3, 5 * t // 6]
            values = [cfg.lr * (0.1 ** i) for i in range(len(boundaries) + 1)]
            lr_fn = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
                boundaries=boundaries, values=values,
            )
        else:
            lr_fn = cfg.lr

        return tf.keras.optimizers.Adam(learning_rate=lr_fn)

    def _load_best_model(self) -> None:
        prefix = self.cfg.models_prefix + "best_model_ckpt/"
        if self._store.load(self.best_model, prefix):
            self.model.set_weights(self.best_model.get_weights())
            log.info("Warm-started from checkpoint at %s", prefix)
        else:
            log.info("No existing checkpoint — starting from random weights")

    def _log_metrics(self, iteration: int, metrics: dict) -> None:
        with self._tb_writer.as_default():
            for k, v in metrics.items():
                tf.summary.scalar(k, v, step=iteration)
        self._tb_writer.flush()

        if not self.cfg.local_dev:
            self._write_bigtable_metrics(iteration, metrics)

    def _write_bigtable_metrics(self, iteration: int, metrics: dict) -> None:
        try:
            client = bt.Client(project=self.cfg.bigtable_project, admin=False)
            table = client.instance(self.cfg.bigtable_instance).table("metrics")
            row_key = f"{self.cfg.run_id}#{iteration:06d}".encode()
            row = table.direct_row(row_key)
            for k, v in metrics.items():
                row.set_cell("metrics", k.encode(), str(v).encode())
            row.commit()
            log.debug("Metrics written to Bigtable row %s", row_key.decode())
        except Exception as exc:
            log.warning("Failed to write metrics to Bigtable: %s", exc)

    def run(self) -> None:
        cfg = self.cfg
        log.info(
            "Trainer starting — run_id=%s board_size=%d iterations=%d local_dev=%s",
            cfg.run_id, cfg.board_size, cfg.training_iterations, cfg.local_dev,
        )

        min_positions = cfg.games_per_iteration * cfg.board_size * cfg.board_size

        for iteration in range(1, cfg.training_iterations + 1):
            log.info("=== Iteration %d / %d ===", iteration, cfg.training_iterations)

            log.info("Waiting for ≥%d positions from self-play workers…", min_positions)
            self._collector.wait_and_collect(min_positions)
            self._collector.collect()  # drain any extra available right now
            log.info("Replay buffer: %d positions", len(self.replay_buffer))

            last_metrics: dict | None = None
            for _ in range(cfg.epochs_per_iteration):
                m = train_step(self.model, self.replay_buffer, self.optimizer, cfg.batch_size)
                if m:
                    last_metrics = m

            metrics: dict = last_metrics or {}
            metrics["replay_buffer_size"] = len(self.replay_buffer)
            metrics["learning_rate"] = self._current_lr()
            metrics["iteration"] = iteration

            if last_metrics:
                log.info(
                    "loss=%.4f  policy=%.4f  value=%.4f  lr=%.2e",
                    metrics["total_loss"], metrics["policy_loss"],
                    metrics["value_loss"], metrics["learning_rate"],
                )

            if cfg.model_gating_enabled:
                accepted, win_rate = gate_model(
                    new_model=self.model,
                    best_model=self.best_model,
                    board_size=cfg.board_size,
                    n_games=cfg.model_gating_n_games,
                    win_threshold=cfg.model_gating_win_threshold,
                )
                metrics["win_rate_vs_best"] = win_rate
                metrics["model_accepted"] = int(accepted)
                if accepted:
                    self.best_model.set_weights(self.model.get_weights())
                    log.info("New model accepted (win_rate=%.2f) — promoting", win_rate)
                else:
                    self.model.set_weights(self.best_model.get_weights())
                    log.info("New model rejected (win_rate=%.2f) — reverting", win_rate)

            self._log_metrics(iteration, metrics)

            if iteration % cfg.save_every_n_iterations == 0:
                ckpt_prefix = f"{cfg.checkpoints_prefix}ckpt_{iteration:06d}/"
                self._store.save(self.model, ckpt_prefix)
                self._store.save(self.best_model, cfg.models_prefix + "best_model_ckpt/")

                self._store.publish(self.best_model, cfg.models_prefix + "best_model/")
                self._storage.upload(
                    cfg.gcs_bucket,
                    cfg.models_prefix + "best_model_updated",
                    str(iteration).encode(),
                )
                log.info("Checkpoint saved → %s | sentinel updated", ckpt_prefix)

            if iteration % cfg.eval_every_n_iterations == 0:
                request = json.dumps({
                    "run_id": cfg.run_id,
                    "iteration": iteration,
                    "checkpoint_prefix": f"{cfg.checkpoints_prefix}ckpt_{iteration:06d}/",
                }).encode()
                blob_path = f"{cfg.eval_requests_prefix}iter_{iteration:06d}.json"
                self._storage.upload(cfg.gcs_bucket, blob_path, request)
                log.info("Eval request written → %s", blob_path)

        self._tb_writer.flush()
        log.info("Training complete — %d iterations finished", cfg.training_iterations)

    def _current_lr(self) -> float:
        lr = self.optimizer.learning_rate
        if callable(lr):
            return float(lr(self.optimizer.iterations))
        return float(lr)
