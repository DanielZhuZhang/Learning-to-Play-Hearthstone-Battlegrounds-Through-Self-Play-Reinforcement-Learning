"""Collect one PPO batch from ``taverngym.BatchEnv``.

Each call plays ``n_games`` fresh eight-player games side by side, one episode
per game for the learner, and returns a ``hsbg.rollout.RolloutBuffer``.

Seats:

* seat ``LEARNER_SEAT`` (0) is the learner; only its decisions are recorded;
* ``opponent_seats`` are played by frozen snapshot actors (self-play);
* every other seat is played by TavernGym's scripted bot.

A new ``BatchEnv`` is built for every batch, seeded from ``seed``, so every
game in the batch starts fresh and is played to the end of the learner's
episode. (Reusing one env and stopping after N finished episodes would favour
short episodes, which are the ones the learner loses early.)

The engine's step reward is the placement reward when the learner's episode
ends, plus ``illegal_penalty`` for a rejected action (the legal mask is exact,
so that should not happen). Rewards are credited to the learner's most recent
decision, since they can arrive on a step where the learner was not asked to act.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from hsbg.rollout import RolloutBuffer, episode_advantages
from hsbg.tavern.nets import TavernActor, TavernCritic, pack

LEARNER_SEAT = 0
END_TURN = 0  # taverngym action index of "end turn"
FREEZE_ACTION = 2
MOVE_ACTIONS = slice(196, 245)  # "move warband minion i to position j"
# Actions that never change what the player owns: board moves and freeze toggles.
PADDING_ACTIONS = np.zeros(245, dtype=bool)
PADDING_ACTIONS[MOVE_ACTIONS] = True
PADDING_ACTIONS[FREEZE_ACTION] = True


@dataclass
class RolloutStats:
    episodes: int = 0
    decisions: int = 0
    placements: list[int] = field(default_factory=list)
    action_counts: np.ndarray | None = None  # learner decisions per action index
    env_steps: int = 0
    truncated_episodes: int = 0

    @property
    def mean_placement(self) -> float:
        return float(np.mean(self.placements)) if self.placements else float("nan")


@dataclass
class _Episode:
    observations: list[np.ndarray] = field(default_factory=list)
    masks: list[np.ndarray] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)


def _sample(actor: torch.nn.Module, obs: np.ndarray, mask: np.ndarray, deterministic: bool):
    obs_t = torch.from_numpy(obs)
    mask_t = torch.from_numpy(mask)
    action, log_prob, _ = actor.act(obs_t, mask_t, deterministic=deterministic)
    return action.numpy(), log_prob.numpy(), obs_t


@torch.no_grad()
def play_batch(
    actor: TavernActor,
    critic: TavernCritic | None,
    *,
    n_games: int,
    seed: int,
    opponents: Sequence[TavernActor] = (),
    opponent_seats: Sequence[int] = (),
    opponent_assignment: np.ndarray | None = None,
    threads: int = 1,
    deterministic: bool = False,
    config: dict | None = None,
    max_env_steps: int = 1_000_000,
    record: bool = True,
    max_actions_per_turn: int | None = 64,
    padding_penalty: float = 0.0,
) -> tuple[list[_Episode], list[bool], RolloutStats]:
    """Play one learner episode in each of ``n_games`` new games.

    ``padding_penalty``: reward subtracted for each learner board move or freeze
    toggle (``PADDING_ACTIONS``). With gamma = 1 these add up over the game, so
    keep (penalty x padding actions per game) well under one place (2/7).

    ``max_actions_per_turn``: after this many actions since the last "end turn",
    the mask of that seat (learner or snapshot) allows only "end turn" when it is
    legal. TavernGym has no such limit and an untrained policy can otherwise
    shuffle its board for thousands of actions. None = no limit.

    ``opponent_assignment[g, j]`` is the index into ``opponents`` that plays
    ``opponent_seats[j]`` in game ``g`` (default: drawn uniformly at random).
    Returns per-game episodes (empty if ``record`` is False), whether each
    ended by truncation, and summary stats.
    """
    import taverngym

    if LEARNER_SEAT in opponent_seats:
        raise ValueError("The learner's seat cannot also be an opponent seat.")
    if opponent_seats and not opponents:
        raise ValueError("opponent_seats needs at least one opponent actor.")
    controlled = (LEARNER_SEAT, *opponent_seats)
    k = len(controlled)
    env = taverngym.BatchEnv(n_games, seed=seed, controlled=controlled, config=config, threads=threads)

    rng = np.random.default_rng(seed)
    if opponent_seats and opponent_assignment is None:
        opponent_assignment = rng.integers(len(opponents), size=(n_games, len(opponent_seats)))

    n_slots = env.n_slots
    learner_slots = np.arange(0, n_slots, k)  # slot g*k is the learner of game g
    # policy_of_slot: -1 = learner, j >= 0 = opponents[j]
    policy_of_slot = np.full(n_slots, -1, dtype=np.int64)
    for j in range(len(opponent_seats)):
        policy_of_slot[np.arange(n_games) * k + 1 + j] = opponent_assignment[:, j]

    episodes = [_Episode() for _ in range(n_games)]
    active = np.ones(n_games, dtype=bool)  # learner episode still running
    truncated = [False] * n_games
    stats = RolloutStats(action_counts=np.zeros(taverngym.N_ACTIONS, dtype=np.int64))

    actions_this_turn = np.zeros(n_slots, dtype=np.int64)
    obs = env.observe()
    while active.any():
        if stats.env_steps >= max_env_steps:
            raise RuntimeError("Rollout exceeded max_env_steps; a game may be stuck.")
        ready = obs["ready"]
        packed = pack(obs["features"], obs["cards"])
        masks = obs["action_mask"]
        if max_actions_per_turn is not None:
            capped = ready & (actions_this_turn >= max_actions_per_turn) & masks[:, END_TURN]
            if capped.any():
                masks[capped] = False
                masks[capped, END_TURN] = True
        actions = np.zeros(n_slots, dtype=np.int64)

        # Learner: only games whose learner episode is still running.
        learner_ready = learner_slots[ready[learner_slots] & active]
        if len(learner_ready):
            act, logp, obs_t = _sample(actor, packed[learner_ready], masks[learner_ready], deterministic)
            actions[learner_ready] = act
            values = critic(obs_t).numpy() if (critic is not None and record) else None
            for i, slot in enumerate(learner_ready):
                game = slot // k
                stats.decisions += 1
                stats.action_counts[act[i]] += 1
                if record:
                    episode = episodes[game]
                    episode.observations.append(packed[slot])
                    episode.masks.append(masks[slot])
                    episode.actions.append(int(act[i]))
                    episode.log_probs.append(float(logp[i]))
                    episode.values.append(float(values[i]) if values is not None else 0.0)
                    episode.rewards.append(-padding_penalty if PADDING_ACTIONS[act[i]] else 0.0)

        # Opponent snapshots, batched per snapshot.
        for j, opponent in enumerate(opponents):
            slots = np.flatnonzero(ready & (policy_of_slot == j))
            if len(slots):
                act, _, _ = _sample(opponent, packed[slots], masks[slots], False)
                actions[slots] = act

        # Slots that are not ready are ignored by the engine; finished learner
        # slots (their game has restarted) just take their first legal action.
        idle = learner_slots[ready[learner_slots] & ~active]
        if len(idle):
            actions[idle] = masks[idle].argmax(-1)

        rewards, dones, info = env.step(actions)
        stats.env_steps += 1
        actions_this_turn[ready] += 1
        actions_this_turn[ready & (actions == END_TURN)] = 0
        actions_this_turn[dones] = 0

        for game in np.flatnonzero(active):
            slot = learner_slots[game]
            episode = episodes[game]
            if record and episode.rewards:
                episode.rewards[-1] += float(rewards[slot])
            if dones[slot]:
                active[game] = False
                placement = int(info["placement"][slot])
                if placement == 0:  # a simulator guard stopped the game
                    truncated[game] = True
                    stats.truncated_episodes += 1
                else:
                    stats.placements.append(placement)
                stats.episodes += 1
        obs = env.observe()

    return episodes, truncated, stats


def collect_tavern_rollout(
    actor: TavernActor,
    critic: TavernCritic,
    *,
    n_games: int,
    seed: int,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    **play_kwargs,
) -> tuple[RolloutBuffer, RolloutStats]:
    """Play ``n_games`` and turn the learner's decisions into a PPO batch."""
    episodes, truncated, stats = play_batch(actor, critic, n_games=n_games, seed=seed, **play_kwargs)

    observations, masks, actions, log_probs = [], [], [], []
    rewards, values, advantages, terminated, truncs = [], [], [], [], []
    for episode, was_truncated in zip(episodes, truncated):
        if not episode.actions:
            continue
        observations += episode.observations
        masks += episode.masks
        actions += episode.actions
        log_probs += episode.log_probs
        rewards += episode.rewards
        values += episode.values
        # Truncated games have no final placement; bootstrap from the critic's
        # estimate of the last state instead of pretending the reward was 0.
        bootstrap = episode.values[-1] if was_truncated else 0.0
        advantages += episode_advantages(
            episode.rewards, episode.values, bootstrap_value=bootstrap,
            gamma=gamma, gae_lambda=gae_lambda,
        )
        n = len(episode.actions)
        terminated += [False] * (n - 1) + [not was_truncated]
        truncs += [False] * (n - 1) + [was_truncated]

    if not actions:
        raise RuntimeError("The rollout recorded no learner decisions.")
    obs_t = torch.from_numpy(np.stack(observations))
    old_values = torch.tensor(values, dtype=torch.float32)
    raw_advantages = torch.tensor(advantages, dtype=torch.float32)
    buffer = RolloutBuffer(
        observations=obs_t,
        next_observations=obs_t,  # unused by the PPO update; shared to save memory
        action_masks=torch.from_numpy(np.stack(masks)),
        actions=torch.tensor(actions, dtype=torch.int64),
        old_log_probs=torch.tensor(log_probs, dtype=torch.float32),
        rewards=torch.tensor(rewards, dtype=torch.float32),
        terminated=torch.tensor(terminated, dtype=torch.bool),
        truncated=torch.tensor(truncs, dtype=torch.bool),
        old_values=old_values,
        advantages=raw_advantages,
        value_targets=old_values + raw_advantages,
    )
    return buffer, stats
