# dot-zero-train

Training service for the DotZero AlphaZero-style Dots-and-Boxes pipeline.
Runs on a GKE GPU node, consuming self-play positions from Bigtable, training the neural network, and publishing updated model weights to GCS for the self-play workers to hot-swap.

## Architecture

```
Bigtable (game_queue table)
      │
      ▼
 Trainer (this repo)
  ├─ polls Bigtable for new self-play positions
  ├─ fills replay buffer
  ├─ trains DotZeroNet (policy + value heads) via TF GradientTape
  ├─ optional model gating (new model vs best model arena match)
  ├─ saves internal checkpoint (.weights.h5) to GCS
  ├─ publishes best model (SavedModel) to GCS → self-play workers hot-swap
  └─ writes eval request to GCS eval-requests/ prefix
      │
      ▼
GCS (models/ checkpoints/) + GCS / local (eval-requests/) + Bigtable (metrics table)
```

Each training iteration:

```
1. Wait for ≥ games_per_iteration × board_size² positions in Bigtable
2. Train epochs_per_iteration gradient steps (policy loss + value loss)
3. Optional model gating — reject if new model win rate < threshold
4. Log metrics → TensorBoard + Bigtable
5. Every save_every_n_iterations:
     - save internal checkpoint (.weights.h5) for trainer warm-start
     - publish best model (SavedModel) for self-play workers
     - update sentinel blob so self-play workers hot-swap
6. Every eval_every_n_iterations → write eval request to GCS / local eval-requests/ dir
```

## Project structure

```
src/
  config/
    config.py             TrainerConfig dataclass; load_config() reads env vars
    logging.py            setup_logging() — DEBUG / INFO / WARNING / ERROR

  storage/
    contracts/            StorageBackend protocol (upload / download / list_prefix / delete)
    google/               GCSStorage  (google-cloud-storage)
    local/                LocalStorage (filesystem — for local dev)

  train/
    __main__.py           Entry point: python -m train
    trainer.py            Trainer — full training loop orchestration
    replay_buffer.py      ReplayBuffer — fixed-capacity deque; push / extend / sample
    network_trainer.py    train_step() — one TF GradientTape epoch; returns metrics dict
    model_gating.py       gate_model() — lightweight arena match vs best model
    checkpoint.py         ModelStore — save/load .weights.h5; publish SavedModel
    collector/
      __init__.py         GameCollector protocol + get_collector() factory
      bigtable.py         BigtableCollector — incremental game_queue scan
      local.py            LocalCollector — .npz files from local dir

tests/
  conftest.py             Shared fixtures (tiny_model, tmp_dir, board_size, …)
  helpers.py              TinyModel, make_positions, write_npz
  config/                 test_config.py
  storage/                test_local_storage.py
  train/
    test_replay_buffer.py
    test_network_trainer.py
    test_model_gating.py
    test_checkpoint.py
    test_trainer.py
    collector/            test_local_collector.py
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
```

## Configuration

All configuration is via environment variables.

| Variable                       | Required | Default             | Description                                                          |
|--------------------------------|----------|---------------------|----------------------------------------------------------------------|
| `RUN_ID`                       | yes      | —                   | Experiment identifier                                                |
| `BOARD_SIZE`                   | yes      | —                   | Board size in boxes (e.g. `4` for a 4×4 board)                       |
| `GCS_BUCKET`                   | yes*     | —                   | GCS bucket for models, checkpoints, and eval requests                |
| `BIGTABLE_PROJECT`             | yes*     | —                   | GCP project for Bigtable                                             |
| `BIGTABLE_INSTANCE`            | yes*     | —                   | Bigtable instance ID                                                 |
| `NET_CHANNELS`                 | no       | `64`                | Residual tower width — must match self-play workers                  |
| `NET_RES_BLOCKS`               | no       | `6`                 | Number of residual blocks — must match self-play workers             |
| `MODELS_PREFIX`                | no       | `models/`           | GCS prefix for best model, checkpoint, and sentinel                  |
| `CHECKPOINTS_PREFIX`           | no       | `checkpoints/`      | GCS prefix for per-iteration checkpoints                             |
| `EVAL_REQUESTS_PREFIX`         | no       | `eval-requests/`    | GCS prefix where eval request markers are written                    |
| `TRAINING_ITERATIONS`          | no       | `100`               | Total training iterations                                            |
| `SAVE_EVERY_N_ITERATIONS`      | no       | `5`                 | Checkpoint + best-model publish cadence                              |
| `GAMES_PER_ITERATION`          | no       | `16`                | Minimum games to wait for before each training step                  |
| `BATCH_SIZE`                   | no       | `256`               | SGD mini-batch size                                                  |
| `EPOCHS_PER_ITERATION`         | no       | `5`                 | Gradient steps per iteration                                         |
| `BUFFER_CAPACITY`              | no       | `100000`            | Maximum positions in the replay buffer                               |
| `LR`                           | no       | `1e-3`              | Base learning rate                                                   |
| `LR_SCHEDULE`                  | no       | `constant`          | `constant`, `cosine`, or `step`                                      |
| `NUM_SIMULATIONS`              | no       | `200`               | MCTS simulations per move (reserved; gating uses greedy inference)   |
| `C_PUCT`                       | no       | `1.5`               | PUCT exploration constant                                            |
| `DIRICHLET_ALPHA`              | no       | `0.3`               | Dirichlet noise alpha                                                |
| `DIRICHLET_EPSILON`            | no       | `0.25`              | Dirichlet noise weight                                               |
| `EVAL_EVERY_N_ITERATIONS`      | no       | `10`                | How often to write an eval request (GCS in production, local filesystem in LOCAL_DEV) |
| `MODEL_GATING_ENABLED`         | no       | `true`              | Whether to gate new models before promotion                          |
| `MODEL_GATING_WIN_THRESHOLD`   | no       | `0.55`              | Min win rate vs best model to accept                                 |
| `MODEL_GATING_N_GAMES`         | no       | `20`                | Arena games played during gating                                     |
| `MODEL_GATING_NUM_SIMULATIONS` | no       | `100`               | MCTS simulations for gating (reserved; gating uses greedy inference) |
| `LOCAL_DEV`                    | no       | `false`             | Skip GCP — use local filesystem instead                              |
| `LOCAL_DIR`                    | no       | `.local`            | Root directory for local dev storage                                 |
| `LOG_LEVEL`                    | no       | `INFO`              | `DEBUG`, `INFO`, `WARNING`, or `ERROR`                               |
| `LOG_DIR`                      | no       | `/tmp/dotzero-logs` | TensorBoard log directory                                            |

\* Not required when `LOCAL_DEV=true`.

## Running locally

In local dev mode the trainer reads game `.npz` files produced by a local self-play worker instead of scanning Bigtable. `StorageBackend` maps to `LocalStorage` (filesystem under `.local/`). No GCP credentials required.

```bash
export LOCAL_DEV=true
export RUN_ID=test_run
export BOARD_SIZE=4
export TRAINING_ITERATIONS=10
export GAMES_PER_ITERATION=4
export BATCH_SIZE=32

python -m train
```

The trainer blocks at the collection step until enough `.npz` files appear under `.local/games/<RUN_ID>/`. Start a local self-play worker in a separate terminal to produce them:

```bash
# in dot-zero-selfplay repo:
export LOCAL_DEV=true RUN_ID=test_run BOARD_SIZE=4 NUM_SIMULATIONS=50 C_PUCT=1.5
python -m selfplay.worker_server
```

Checkpoints are saved to `.local/checkpoints/` and the published best model to `.local/models/best_model/`.

Set `LOG_LEVEL=DEBUG` for per-step detail (batch loss, gradient norms, collector polls):

```bash
LOG_LEVEL=DEBUG python -m train
```

## Running against GCP

```bash
export RUN_ID=dotzero_run_001
export BOARD_SIZE=4
export GCS_BUCKET=dot-zero-training
export BIGTABLE_PROJECT=your-gcp-project
export BIGTABLE_INSTANCE=dot-zero-metrics

python -m train
```

GCP credentials are picked up automatically via Application Default Credentials (`gcloud auth application-default login`).

The trainer blocks at the first iteration until self-play workers have written enough positions to Bigtable. Once training starts, checkpoints are pushed to GCS and workers hot-swap the new model automatically.

## Model storage layout

Two formats are written each save cycle:

| Path                        | Format        | Purpose                                                      |
|-----------------------------|---------------|--------------------------------------------------------------|
| `models/best_model/`        | TF SavedModel | Consumed by self-play workers via `tf.saved_model.load()`    |
| `models/best_model_ckpt/`   | `.weights.h5` | Trainer warm-start on restart                                |
| `models/best_model_updated` | plain text    | Sentinel — self-play workers poll this to detect a new model |
| `checkpoints/ckpt_NNNNNN/`  | `.weights.h5` | Per-iteration snapshot for rollback                          |

## Training metrics

Logged to TensorBoard (and Bigtable in GCP mode) each iteration:

| Metric                | Description                                          |
|-----------------------|------------------------------------------------------|
| `policy_loss`         | Cross-entropy between MCTS policy target and output  |
| `value_loss`          | MSE between game outcome and value head output       |
| `total_loss`          | `policy_loss + value_loss`                           |
| `policy_entropy`      | Mean entropy of the MCTS policy targets              |
| `grad_norm`           | Global L2 norm of gradients                          |
| `weight_norm`         | Global L2 norm of model weights                      |
| `policy_max_prob`     | Mean argmax probability of the predicted policy      |
| `value_pred_mean`     | Mean value head output across the batch              |
| `value_pred_std`      | Std of value head outputs across the batch           |
| `replay_buffer_size`  | Positions currently in the replay buffer             |
| `learning_rate`       | Current LR (handles both constant and scheduled)     |
| `win_rate_vs_best`    | New model win rate in gating match (when enabled)    |
| `model_accepted`      | `1` if new model promoted, `0` if reverted           |

View TensorBoard locally:

```bash
tensorboard --logdir /tmp/dotzero-logs
```

## Testing

```bash
pytest

pytest --cov --cov-report=term-missing
```

80 tests across 8 modules. No GCP credentials or GPU required — cloud services are replaced with `LocalStorage` and in-memory fakes.

## Deployment

The container image is published to GHCR on every push to `main` via `.github/workflows/publish.yml`:

```
ghcr.io/mwensr-final-year-project/dot-zero-train:latest
```

The base image is `tensorflow/tensorflow:2.15.0-gpu`. All configuration is injected via Kubernetes `env`/`envFrom`; no config files are baked into the image.
