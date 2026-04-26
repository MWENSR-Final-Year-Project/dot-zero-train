from unittest.mock import MagicMock, patch
import pytest

from train.model_gating import gate_model
from helpers import TinyModel

class _FakeState:
    def __init__(self, steps_remaining: int = 3):
        self._steps = steps_remaining
        self.current_player = 1

    def is_terminal(self):
        return self._steps <= 0

    def legal_moves(self):
        return [object(), object()]

    def apply_move(self, move):
        s = _FakeState(self._steps - 1)
        s.current_player = -self.current_player
        return s

    def score(self):
        return (1, 0)


def _patch_game(monkeypatch, winner_is_new: bool = True):
    import numpy as np

    fake_state = _FakeState(steps_remaining=3)

    mock_state_module = MagicMock()
    mock_state_module.GameState.return_value = fake_state

    mock_encoding = MagicMock()
    mock_encoding.state_to_tensor.return_value = np.zeros(
        (5, 5, 4), dtype=np.float32
    )

    mock_action_enc = MagicMock()
    mock_action_enc.encode_move.return_value = 0
    mock_action_enc.decode_action_index.return_value = MagicMock()

    patches = [
        patch("train.model_gating.tf"),
        patch.dict(
            "sys.modules",
            {
                "game.state": mock_state_module,
                "game.encoding": mock_encoding,
                "game.action_encoding": mock_action_enc,
            },
        ),
    ]
    return patches


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGateModel:
    def _make_models(self):
        return TinyModel(board_size=4), TinyModel(board_size=4)

    def test_returns_tuple_bool_float(self, monkeypatch):
        new_model, best_model = self._make_models()

        with patch("train.model_gating._play_one_game", return_value=1.0):
            accepted, win_rate = gate_model(
                new_model=new_model,
                best_model=best_model,
                board_size=4,
                n_games=10,
                win_threshold=0.55,
            )

        assert isinstance(accepted, bool)
        assert isinstance(win_rate, float)

    def test_accepted_when_win_rate_above_threshold(self, monkeypatch):
        new_model, best_model = self._make_models()

        # Alternation: even games → new_model first (win if result > 0)
        #              odd games  → best_model first (new_model wins if result < 0)
        # [1.0, -1.0] gives new_model a win in EVERY game → win_rate = 1.0
        results = [1.0, -1.0] * 5
        with patch("train.model_gating._play_one_game", side_effect=results):
            accepted, win_rate = gate_model(
                new_model=new_model,
                best_model=best_model,
                board_size=4,
                n_games=10,
                win_threshold=0.55,
            )

        assert accepted is True
        assert win_rate == pytest.approx(1.0)

    def test_rejected_when_win_rate_below_threshold(self, monkeypatch):
        new_model, best_model = self._make_models()

        # [-1.0, 1.0]: even games → new_model loses; odd games → best_model wins
        # new_model wins 0 out of 10 → win_rate = 0.0
        results = [-1.0, 1.0] * 5
        with patch("train.model_gating._play_one_game", side_effect=results):
            accepted, win_rate = gate_model(
                new_model=new_model,
                best_model=best_model,
                board_size=4,
                n_games=10,
                win_threshold=0.55,
            )

        assert accepted is False
        assert win_rate == pytest.approx(0.0)

    def test_win_rate_exactly_at_threshold_is_accepted(self, monkeypatch):
        new_model, best_model = self._make_models()

        # Constant 1.0: even games → new_model wins (1.0 > 0 ✓)
        #               odd games  → best_model wins (1.0 < 0 ✗, no credit)
        # 5 wins / 10 games = 0.5 win_rate, threshold = 0.5 → accepted
        with patch("train.model_gating._play_one_game", return_value=1.0):
            accepted, win_rate = gate_model(
                new_model=new_model,
                best_model=best_model,
                board_size=4,
                n_games=10,
                win_threshold=0.5,
            )

        assert accepted is True
        assert win_rate == pytest.approx(0.5)

    def test_n_games_played(self, monkeypatch):
        new_model, best_model = self._make_models()
        play_mock = MagicMock(return_value=1.0)
        with patch("train.model_gating._play_one_game", play_mock):
            gate_model(
                new_model=new_model,
                best_model=best_model,
                board_size=4,
                n_games=6,
                win_threshold=0.55,
            )
        assert play_mock.call_count == 6

    def test_alternates_first_player(self, monkeypatch):
        """Even-indexed games: new_model goes first. Odd-indexed: best_model goes first."""
        new_model, best_model = self._make_models()
        calls = []

        def record(first, second, board_size):
            calls.append((first, second))
            return 1.0

        with patch("train.model_gating._play_one_game", side_effect=record):
            gate_model(
                new_model=new_model,
                best_model=best_model,
                board_size=4,
                n_games=4,
                win_threshold=0.55,
            )

        assert calls[0] == (new_model, best_model)
        assert calls[1] == (best_model, new_model)
        assert calls[2] == (new_model, best_model)
        assert calls[3] == (best_model, new_model)
