import logging
import numpy as np
import tensorflow as tf

from game.encoding import state_to_tensor
from game.action_encoding import move_to_index
from game.board import Board
from game.state import GameState
from game.action_encoding import index_to_move

log = logging.getLogger(__name__)


def _select_move_index(model: tf.keras.Model, state, board_size: int) -> int:
    tensor = state_to_tensor(state)
    batch = np.expand_dims(tensor, 0).astype(np.float32)
    policy_logits, _ = model(batch, training=False)
    policy_logits = policy_logits.numpy()[0]

    legal = state.get_legal_moves()
    legal_indices = {move_to_index(m, board_size) for m in legal}
    action_size = len(policy_logits)
    mask = np.full(action_size, -1e9, dtype=np.float32)
    for idx in legal_indices:
        mask[idx] = policy_logits[idx]

    return int(np.argmax(mask))


def _play_one_game(
    model_first: tf.keras.Model,
    model_second: tf.keras.Model,
    board_size: int,
) -> float:
    state = GameState(Board(board_size))
    models = [model_first, model_second]
    move_idx = 0

    while not state.is_terminal():
        model = models[move_idx % 2]
        action_idx = _select_move_index(model, state, board_size)
        move = index_to_move(action_idx, board_size)
        state = state.apply_move(move)
        move_idx += 1

    first_score = state.scores[1]
    second_score = state.scores[-1]
    if first_score > second_score:
        return 1.0
    if second_score > first_score:
        return -1.0
    return 0.0


def gate_model(
    new_model: tf.keras.Model,
    best_model: tf.keras.Model,
    board_size: int,
    n_games: int,
    win_threshold: float,
) -> tuple[bool, float]:
    wins = 0.0
    for i in range(n_games):
        if i % 2 == 0:
            result = _play_one_game(new_model, best_model, board_size)
            if result > 0:
                wins += 1
        else:
            result = _play_one_game(best_model, new_model, board_size)
            if result < 0:
                wins += 1

    win_rate = wins / n_games
    accepted = win_rate >= win_threshold
    log.info(
        "Model gating — win_rate=%.3f threshold=%.3f accepted=%s",
        win_rate,
        win_threshold,
        accepted,
    )
    return accepted, win_rate
