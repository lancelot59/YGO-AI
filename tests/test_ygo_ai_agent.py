import numpy as np
import pytest

from ygo_ai.agent import RandomLegalAgent, legal_action_indices
from ygo_ai.rewards import terminal_reward


def test_legal_action_indices_ignores_zero_padding():
    actions = np.zeros((1, 5, 12), dtype=np.uint8)
    actions[0, 0, 3] = 1
    actions[0, 3, 0] = 7
    obs = {"actions_": actions}
    np.testing.assert_array_equal(legal_action_indices(obs), np.array([0, 3]))


def test_random_agent_always_returns_a_legal_index():
    actions = np.zeros((1, 6, 12), dtype=np.uint8)
    actions[0, 2, 3] = 1
    actions[0, 5, 3] = 2
    agent = RandomLegalAgent(seed=123)
    selected = {agent.select_action({"actions_": actions}) for _ in range(50)}
    assert selected <= {2, 5}
    assert selected


def test_random_agent_rejects_empty_action_list():
    with pytest.raises(RuntimeError, match="no legal action"):
        RandomLegalAgent(seed=1).select_action(
            {"actions_": np.zeros((1, 4, 12), dtype=np.uint8)}
        )


def test_terminal_rewards():
    assert terminal_reward("win") == 3.0
    assert terminal_reward("loss") == -1.0
    assert terminal_reward("draw") == 1.0


def test_runner_maps_confirmed_winner_to_terminal_reward(monkeypatch):
    import sys
    import types

    from ygo_ai.runner import run_random_duel

    class FakeEnv:
        def __init__(self, **kwargs):
            assert kwargs["oppo_info"] is False
            self.obs = {"actions_": np.ones((1, 2, 12), dtype=np.uint8)}

        def step(self, action):
            assert action.shape == (1,)
            info = {"winner": np.asarray([0]), "win_reason": np.asarray([1])}
            return self.obs, [0.0], np.asarray([True]), np.asarray([False]), [info]

        def close(self):
            pass

    fake = types.ModuleType("ygoenv")
    fake.GameMode = types.SimpleNamespace(PLAY_VS_OPPONENT="play_vs_opponent")
    fake.OpponentMode = types.SimpleNamespace(BOT="bot")
    fake.YGOEnv = FakeEnv
    monkeypatch.setitem(sys.modules, "ygoenv", fake)

    result = run_random_duel(seed=4)
    assert result.outcome == "win"
    assert result.reward == 3.0
    assert result.winner_player == 0


def test_runner_does_not_mislabel_missing_winner_as_draw(monkeypatch):
    import sys
    import types

    from ygo_ai.runner import run_random_duel

    class FakeEnv:
        def __init__(self, **kwargs):
            self.obs = {"actions_": np.ones((1, 1, 12), dtype=np.uint8)}

        def step(self, action):
            info = {"winner": np.asarray([-1]), "win_reason": np.asarray([1])}
            return self.obs, [0.0], np.asarray([True]), np.asarray([False]), [info]

        def close(self):
            pass

    fake = types.ModuleType("ygoenv")
    fake.GameMode = types.SimpleNamespace(PLAY_VS_OPPONENT="play_vs_opponent")
    fake.OpponentMode = types.SimpleNamespace(BOT="bot")
    fake.YGOEnv = FakeEnv
    monkeypatch.setitem(sys.modules, "ygoenv", fake)

    result = run_random_duel(seed=4)
    assert result.outcome == "unknown"
    assert result.reward is None


def test_simulation_aggregates_results_and_card_metrics(monkeypatch):
    from ygo_ai import runner

    def fake_duel(deck, opponent_deck, *, seed, max_decisions, ai_player):
        from ygo_ai.runner import DuelResult
        outcome = {10: "win", 11: "loss", 12: "unknown"}[seed]
        reward = {"win": 3.0, "loss": -1.0}.get(outcome)
        return DuelResult(
            deck=deck,
            opponent_deck=opponent_deck,
            seed=seed,
            ai_player=ai_player,
            decisions=seed,
            outcome=outcome,
            winner_player=0 if outcome == "win" else (1 if outcome == "loss" else None),
            reward=reward,
            win_reason=1,
            max_legal_actions=seed - 8,
            card_exposure=["100", "200"] if seed != 11 else ["100"],
            card_usage={"100": 2},
            terminal_info={},
        )

    monkeypatch.setattr(runner, "run_random_duel", fake_duel)
    result = runner.run_random_simulation(
        "tear", "garnet", games=3, seed_start=10, max_decisions=500, ai_player=0
    )
    assert (result.wins, result.losses, result.unknown) == (1, 1, 1)
    assert result.win_rate == 0.5
    assert result.loss_rate == 0.5
    assert result.draw_rate == 0.0
    assert result.average_decisions == 11.0
    assert result.max_legal_actions == 4
    assert result.card_exposure_games == {"100": 3, "200": 2}
    assert result.card_usage == {"100": 6}


def test_simulation_requires_positive_game_count():
    from ygo_ai.runner import run_random_simulation
    with pytest.raises(ValueError, match="games must be positive"):
        run_random_simulation(games=0)


def test_simulation_json_writer_handles_native_numpy_info(tmp_path):
    from ygo_ai.runner import SimulationResult, write_simulation_json

    result = SimulationResult(
        deck="tear", opponent_deck="garnet", seed_start=1,
        games_requested=1, games_completed=1, wins=1, losses=0, draws=0,
        unknown=0, incomplete=0, win_rate=1.0, loss_rate=0.0, draw_rate=0.0,
        average_decisions=5.0, max_decisions=5, max_legal_actions=3,
        card_exposure_games={"123": 1}, card_usage={"123": 2},
        games=[{"terminal_info": {"winner": np.asarray([0])}}],
    )
    path = tmp_path / "nested" / "report.json"
    write_simulation_json(result, path)
    import json
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["wins"] == 1
    assert saved["games"][0]["terminal_info"]["winner"] == "[0]"
