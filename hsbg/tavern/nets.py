"""Actor and critic networks for TavernGym observations.

A TavernGym observation has two parts: ``features`` (OBS_FLOATS numbers) and
``cards`` (OBS_CARDS card ids, 0 = empty slot). To keep one tensor per
decision, which is what ``RolloutBuffer`` and ``update_ppo`` expect, the two
are packed side by side into a float tensor of width OBS_FLOATS + OBS_CARDS
(see ``pack``). Each network unpacks it, looks the card ids up in a learned
embedding table, and feeds features plus embeddings to an MLP.

The actor has the same methods as ``hsbg.actor.ActorNetwork`` (``act``,
``evaluate_actions``, ...) and the critic the same as
``hsbg.critic.CriticNetwork`` (``forward``, ``value_loss``), so the existing
PPO update works on them unchanged. Actor and critic share no layers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


@dataclass(frozen=True, slots=True)
class TavernNetConfig:
    """Sizes of both networks. Stored in checkpoints so they can be rebuilt."""

    n_floats: int  # taverngym.OBS_FLOATS
    n_cards: int  # taverngym.OBS_CARDS
    vocab_size: int  # taverngym.N_CARDS (+1 if ids are 1-based)
    n_actions: int  # taverngym.N_ACTIONS
    embed_dim: int = 16
    actor_hidden: tuple[int, ...] = (512, 256)
    critic_hidden: tuple[int, ...] = (256, 256)
    output_init_gain: float = 0.01  # small actor output -> near-uniform start

    @classmethod
    def from_taverngym(cls, **overrides) -> TavernNetConfig:
        import taverngym

        return cls(
            n_floats=taverngym.OBS_FLOATS,
            n_cards=taverngym.OBS_CARDS,
            vocab_size=taverngym.N_CARDS + 1,  # +1 is a safe margin if ids reach N_CARDS
            n_actions=taverngym.N_ACTIONS,
            **overrides,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> TavernNetConfig:
        data = dict(data)
        for key in ("actor_hidden", "critic_hidden"):
            data[key] = tuple(data[key])
        return cls(**data)

    @property
    def observation_size(self) -> int:
        return self.n_floats + self.n_cards


def pack(features: np.ndarray, cards: np.ndarray) -> np.ndarray:
    """``[N, OBS_FLOATS]`` features and ``[N, OBS_CARDS]`` card ids -> ``[N, OBS_FLOATS + OBS_CARDS]`` float32.

    Card ids are small integers, so float32 stores them exactly.
    """
    return np.concatenate([features.astype(np.float32), cards.astype(np.float32)], axis=-1)


class ObservationEncoder(nn.Module):
    """Packed observation -> features concatenated with flattened card embeddings."""

    def __init__(self, config: TavernNetConfig) -> None:
        super().__init__()
        self.n_floats = config.n_floats
        self.n_cards = config.n_cards
        self.embedding = nn.Embedding(config.vocab_size, config.embed_dim, padding_idx=0)
        # Features arrive on mixed scales (counts, stats, flags); a LayerNorm on
        # the raw features keeps the first layer's inputs comparable.
        self.feature_norm = nn.LayerNorm(config.n_floats)
        self.output_size = config.n_floats + config.n_cards * config.embed_dim

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        features = self.feature_norm(observation[..., : self.n_floats].float())
        cards = observation[..., self.n_floats :].long()
        embedded = self.embedding(cards).flatten(-2)
        return torch.cat([features, embedded], dim=-1)


def _mlp(width: int, hidden: tuple[int, ...]) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    for size in hidden:
        layers += [nn.Linear(width, size), nn.LayerNorm(size), nn.ReLU()]
        width = size
    return nn.Sequential(*layers), width


class TavernActor(nn.Module):
    """Policy over TavernGym's actions, with illegal actions masked out."""

    def __init__(self, config: TavernNetConfig) -> None:
        super().__init__()
        self.net_config = config
        self.observation_size = config.observation_size
        self.action_size = config.n_actions
        self.encoder = ObservationEncoder(config)
        self.body, width = _mlp(self.encoder.output_size, config.actor_hidden)
        self.head = nn.Linear(width, config.n_actions)
        nn.init.orthogonal_(self.head.weight, config.output_init_gain)
        nn.init.zeros_(self.head.bias)

    def forward(self, observation: torch.Tensor, action_mask: torch.Tensor | None = None) -> torch.Tensor:
        if observation.shape[-1] != self.observation_size:
            raise ValueError(f"Expected packed observations of width {self.observation_size}.")
        logits = self.head(self.body(self.encoder(observation)))
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask.bool(), torch.finfo(logits.dtype).min)
        return logits

    def distribution(self, observation: torch.Tensor, action_mask: torch.Tensor) -> Categorical:
        return Categorical(logits=self(observation, action_mask))

    def act(
        self, observation: torch.Tensor, action_mask: torch.Tensor, *, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.distribution(observation, action_mask)
        action = dist.probs.argmax(-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy()

    def evaluate_actions(
        self, observation: torch.Tensor, action_mask: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dist = self.distribution(observation, action_mask)
        return dist.log_prob(actions), dist.entropy()


class TavernCritic(nn.Module):
    """Predicts the final placement reward (+1 for 1st ... -1 for 8th)."""

    def __init__(self, config: TavernNetConfig) -> None:
        super().__init__()
        self.observation_size = config.observation_size
        self.encoder = ObservationEncoder(config)
        self.body, width = _mlp(self.encoder.output_size, config.critic_hidden)
        self.head = nn.Linear(width, 1)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != self.observation_size:
            raise ValueError(f"Expected packed observations of width {self.observation_size}.")
        return torch.tanh(self.head(self.body(self.encoder(observation)))).squeeze(-1)

    def value_loss(self, observations: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        predictions = self(observations)
        if predictions.shape != targets.shape:
            raise ValueError("Expected one scalar value target per observation.")
        return (predictions - targets.detach()).square().mean()
