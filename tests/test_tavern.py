"""TavernGym adapter: networks, batched rollout, and one PPO update. Skipped without taverngym."""

import numpy as np
import pytest
import torch

taverngym = pytest.importorskip("taverngym")

from hsbg.ppo import PPOConfig, update_ppo  # noqa: E402
from hsbg.tavern.nets import TavernActor, TavernCritic, TavernNetConfig, pack  # noqa: E402
from hsbg.tavern.rollout import PADDING_ACTIONS, collect_tavern_rollout, play_batch  # noqa: E402

SMALL = dict(embed_dim=4, actor_hidden=(32,), critic_hidden=(32,))


def make_nets(seed=0):
    torch.manual_seed(seed)
    config = TavernNetConfig.from_taverngym(**SMALL)
    return TavernActor(config).eval(), TavernCritic(config).eval()


def test_pack_keeps_card_ids_exact():
    env = taverngym.BatchEnv(2, seed=1)
    obs = env.observe()
    packed = pack(obs["features"], obs["cards"])
    assert packed.shape == (env.n_slots, taverngym.OBS_FLOATS + taverngym.OBS_CARDS)
    assert np.array_equal(packed[:, taverngym.OBS_FLOATS:].astype(np.int32), obs["cards"])
    assert obs["cards"].max() <= taverngym.N_CARDS


def test_actor_only_picks_legal_actions():
    actor, critic = make_nets()
    env = taverngym.BatchEnv(3, seed=2)
    obs = env.observe()
    packed = torch.from_numpy(pack(obs["features"], obs["cards"]))
    mask = torch.from_numpy(obs["action_mask"])
    ready = torch.from_numpy(obs["ready"])
    action, log_prob, _ = actor.act(packed[ready], mask[ready])
    assert mask[ready][torch.arange(len(action)), action].all()
    assert torch.isfinite(log_prob).all()
    assert critic(packed).shape == (env.n_slots,)


def test_rollout_is_one_episode_per_game_with_terminal_reward():
    actor, critic = make_nets()
    buffer, stats = collect_tavern_rollout(actor, critic, n_games=3, seed=5)
    n = len(buffer.actions)
    assert n == stats.decisions > 0
    assert stats.episodes == 3
    for name in ("observations", "action_masks", "old_log_probs", "rewards", "old_values", "advantages"):
        assert len(getattr(buffer, name)) == n
    ends = buffer.terminated | buffer.truncated
    assert int(ends.sum()) == 3 and bool(ends[-1])
    # Only episode ends carry reward (the legal mask is exact, so no illegal penalties).
    assert torch.all(buffer.rewards[~ends] == 0)
    assert torch.all(buffer.rewards[buffer.terminated].abs() <= 1)
    assert all(1 <= p <= 8 for p in stats.placements)
    assert buffer.action_masks[torch.arange(n), buffer.actions].all()


def test_rollout_is_reproducible():
    actor, critic = make_nets()
    torch.manual_seed(1)
    a, _ = collect_tavern_rollout(actor, critic, n_games=2, seed=9)
    torch.manual_seed(1)
    b, _ = collect_tavern_rollout(actor, critic, n_games=2, seed=9)
    assert torch.equal(a.actions, b.actions) and torch.equal(a.rewards, b.rewards)


def test_self_play_seats_and_ppo_update():
    actor, critic = make_nets()
    snapshot = make_nets(seed=1)[0]
    buffer, stats = collect_tavern_rollout(
        actor, critic, n_games=2, seed=11, opponents=[snapshot], opponent_seats=(1, 2, 3)
    )
    assert stats.episodes == 2
    actor.train()
    critic.train()
    before = [p.clone() for p in actor.parameters()]
    metrics = update_ppo(
        actor, critic, buffer,
        torch.optim.Adam(actor.parameters(), lr=1e-3),
        torch.optim.Adam(critic.parameters(), lr=1e-3),
        PPOConfig(epochs=1, minibatch_size=128),
    )
    assert np.isfinite(metrics.policy_loss) and np.isfinite(metrics.value_loss)
    assert any(not torch.equal(b, p) for b, p in zip(before, actor.parameters()))


def test_action_cap_forces_end_turn():
    actor, critic = make_nets()
    buffer, _ = collect_tavern_rollout(actor, critic, n_games=2, seed=4, max_actions_per_turn=3)
    # Never more than 3 consecutive learner actions without an "end turn",
    # except inside pending choices where "end turn" is not legal.
    run = 0
    for action, mask in zip(buffer.actions.tolist(), buffer.action_masks):
        run = 0 if action == 0 else run + 1
        if run > 3:
            assert not mask[0]
    capped = buffer.action_masks.sum(-1) == 1
    assert capped.any() and bool((buffer.actions[capped & buffer.action_masks[:, 0]] == 0).all())


def test_evaluation_without_critic_records_nothing():
    actor, _ = make_nets()
    episodes, _, stats = play_batch(actor, None, n_games=2, seed=3, record=False)
    assert stats.episodes == 2 and all(not e.actions for e in episodes)


def test_padding_penalty_charges_only_moves_and_freezes():
    actor, critic = make_nets()
    torch.manual_seed(3)
    plain, _ = collect_tavern_rollout(actor, critic, n_games=2, seed=11)
    torch.manual_seed(3)
    charged, _ = collect_tavern_rollout(actor, critic, n_games=2, seed=11, padding_penalty=0.01)
    assert torch.equal(plain.actions, charged.actions)  # the penalty does not change play
    padding = torch.from_numpy(PADDING_ACTIONS)[charged.actions]
    assert padding.any()
    assert torch.allclose(charged.rewards - plain.rewards, torch.where(padding, -0.01, 0.0))
