import numpy as np
import pytest
import torch

from ygo_ai.policy import ActionScoringPolicy, PolicyObservation, COMBO_PROGRESS_SIZE
from ygo_ai.ppo import compute_gae


def small_policy():
    return ActionScoringPolicy(
        card_shape=(4, 6),
        global_size=3,
        history_shape=(5, 4),
        action_shape=(7, 12),
        state_hidden=32,
        state_size=16,
    )


def test_policy_observation_extracts_batched_and_unbatched():
    batched = {
        "cards_": np.zeros((1, 4, 6), dtype=np.uint8),
        "global_": np.zeros((1, 3), dtype=np.uint8),
        "h_actions_": np.zeros((1, 5, 4), dtype=np.uint8),
        "actions_": np.zeros((1, 7, 12), dtype=np.uint8),
    }
    batched["actions_"][0, 0, 3] = 1
    batched["h_actions_"][0, 0, 1:3] = [12, 34]
    parsed = PolicyObservation.from_raw(batched)
    assert parsed.cards.shape == (4, 6)
    assert parsed.global_state.shape == (3,)
    assert parsed.history.shape == (5, 4)
    assert parsed.actions.shape == (7, 12)
    assert parsed.history[0, 1:3].tolist() == [0, 0]
    assert parsed.action_mask.tolist() == [True, False, False, False, False, False, False]
    assert parsed.combo_progress.shape == (COMBO_PROGRESS_SIZE,)
    assert parsed.combo_progress.sum() == 0.0

    unbatched = {key: value[0] for key, value in batched.items()}
    parsed_unbatched = PolicyObservation.from_raw(unbatched, combo_progress_index=2)
    assert parsed_unbatched.cards.shape == (4, 6)
    assert parsed_unbatched.global_state.shape == (3,)
    assert parsed_unbatched.combo_progress[2] == 1.0
    assert parsed_unbatched.combo_progress.sum() == 1.0


def test_policy_only_samples_legal_actions():
    model = small_policy()
    state = PolicyObservation(
        cards=np.zeros((4, 6), dtype=np.uint8),
        global_state=np.zeros(3, dtype=np.uint8),
        history=np.zeros((5, 4), dtype=np.uint8),
        actions=np.zeros((7, 12), dtype=np.uint8),
        action_mask=np.array([False, True, False, True, False, False, False]),
    )
    for _ in range(20):
        action, log_prob, value = model.act(state, torch.device("cpu"))
        assert action in (1, 3)
        assert np.isfinite(log_prob)
        assert np.isfinite(value)

    action, _, _ = model.act(state, torch.device("cpu"), deterministic=True)
    assert action in (1, 3)


def test_policy_forward_shapes_and_masking():
    model = small_policy()
    cards = torch.zeros((2, 4, 6))
    global_state = torch.zeros((2, 3))
    history = torch.zeros((2, 5, 4))
    actions = torch.zeros((2, 7, 12))
    mask = torch.tensor([[True, False, True, False, False, False, False],
                         [False, True, True, False, False, False, False]])
    logits, values = model(
        cards, global_state, history, actions, mask,
        torch.zeros((2, model.combo_progress_size)),
    )
    assert logits.shape == (2, 7)
    assert values.shape == (2,)
    assert torch.isfinite(logits[mask]).all()
    assert (logits[~mask] < -1e20).all()


def test_policy_rejects_empty_legal_action_mask():
    model = small_policy()
    with pytest.raises(ValueError, match="at least one legal action"):
        model(
            torch.zeros((1, 4, 6)),
            torch.zeros((1, 3)),
            torch.zeros((1, 5, 4)),
            torch.zeros((1, 7, 12)),
            torch.zeros((1, 7), dtype=torch.bool),
        )


def test_gae_terminal_reward_propagates_backwards():
    advantages, returns = compute_gae(
        [0.0, 0.0, 3.0],
        [0.5, 0.4, 0.2],
        gamma=0.99,
        gae_lambda=0.95,
        terminal=True,
    )
    assert advantages.shape == (3,)
    assert returns.shape == (3,)
    assert returns[-1] == pytest.approx(3.0)
    assert returns[0] < returns[1] < returns[2]


def test_gae_bootstraps_nonterminal_truncation():
    advantages, returns = compute_gae(
        [0.0, 0.0],
        [0.5, 0.4],
        gamma=0.99,
        gae_lambda=0.95,
        bootstrap_value=0.8,
        terminal=False,
    )
    assert np.isfinite(advantages).all()
    assert returns[-1] > 0.4
