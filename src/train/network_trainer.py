import logging

import numpy as np
import tensorflow as tf

from train.replay_buffer import ReplayBuffer

log = logging.getLogger(__name__)


def train_step(
    model: tf.keras.Model,
    replay_buffer: ReplayBuffer,
    optimizer: tf.keras.optimizers.Optimizer,
    batch_size: int,
) -> dict | None:
    if len(replay_buffer) < batch_size:
        log.debug(
            "Buffer too small to train: %d < %d — skipping step",
            len(replay_buffer),
            batch_size,
        )
        return None

    states, policies, values = replay_buffer.sample(batch_size)

    with tf.GradientTape() as tape:
        pred_p, pred_v = model(states, training=True)

        policy_loss = -tf.reduce_mean(
            tf.reduce_sum(policies * tf.nn.log_softmax(pred_p, axis=1), axis=1)
        )
        value_loss = tf.reduce_mean(tf.square(pred_v - values))
        loss = policy_loss + value_loss

    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

    grad_norm = float(tf.linalg.global_norm(grads))
    weight_norm = float(tf.linalg.global_norm(model.trainable_variables))
    policy_probs = tf.nn.softmax(pred_p, axis=1).numpy()
    entropy = float(-(policies * np.log(policies + 1e-8)).sum(axis=1).mean())

    metrics = {
        "policy_loss": float(policy_loss),
        "value_loss": float(value_loss),
        "total_loss": float(loss),
        "policy_entropy": entropy,
        "grad_norm": grad_norm,
        "weight_norm": weight_norm,
        "policy_max_prob": float(policy_probs.max(axis=1).mean()),
        "value_pred_mean": float(pred_v.numpy().mean()),
        "value_pred_std": float(pred_v.numpy().std()),
    }

    log.debug(
        "train_step — loss=%.4f policy=%.4f value=%.4f grad_norm=%.4f",
        metrics["total_loss"],
        metrics["policy_loss"],
        metrics["value_loss"],
        metrics["grad_norm"],
    )

    return metrics
