"""PPO training on TavernGym (AutoTavern's full-card-pool Battlegrounds engine).

Same PPO update as rl/train_ppo.py; different simulator, observation and networks.

    # learner vs 7 scripted bots
    python rl/train_tavern.py --iterations 200 --games 64 --threads 8

    # self-play: 5 seats of frozen snapshots, 2 seats of scripted bots
    python rl/train_tavern.py --iterations 200 --games 64 --threads 8 --self-play --pool-size 5 --bot-seats 2

Needs the taverngym package (see docs on the taverngym branch).
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hsbg.checkpoint import save_checkpoint  # noqa: E402
from hsbg.ppo import PPOConfig, update_ppo  # noqa: E402
from hsbg.tavern.nets import TavernActor, TavernCritic, TavernNetConfig  # noqa: E402
from hsbg.tavern.rollout import (  # noqa: E402
    FREEZE_ACTION, MOVE_ACTIONS, collect_tavern_rollout, play_batch,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PPO on TavernGym.")
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--games", type=int, default=64, help="games per iteration (one learner episode each)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--threads", type=int, default=1, help="TavernGym engine threads")
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=0.02, help="0 disables KL early stopping")
    p.add_argument("--embed-dim", type=int, default=16)
    p.add_argument("--actor-hidden", type=int, nargs="+", default=[512, 256])
    p.add_argument("--critic-hidden", type=int, nargs="+", default=[256, 256])
    p.add_argument("--self-play", action="store_true", help="snapshot opponents instead of all scripted bots")
    p.add_argument("--pool-size", type=int, default=5)
    p.add_argument("--bot-seats", type=int, default=2, help="with --self-play, seats kept as scripted bots")
    p.add_argument("--max-actions-per-turn", type=int, default=64,
                   help="after this many actions in a turn only 'end turn' is allowed (0 = no limit)")
    p.add_argument("--action-penalty", type=float, default=0.0,
                   help="reward cost per learner board move or freeze toggle (0 = off)")
    p.add_argument("--eval-every", type=int, default=0, help="evaluate vs 7 scripted bots every N iterations (0 = off)")
    p.add_argument("--eval-games", type=int, default=64)
    p.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints" / "tavern")
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--resume", type=Path)
    return p.parse_args()


def frozen(actor: TavernActor) -> TavernActor:
    copy_ = copy.deepcopy(actor).eval()
    copy_.requires_grad_(False)
    return copy_


def evaluate_vs_bots(actor: TavernActor, games: int, seed: int, threads: int) -> dict[str, float]:
    """Learner (sampling) against 7 scripted bots. Mean placement: 4.5 = average, lower is better."""
    _, _, stats = play_batch(actor, None, n_games=games, seed=seed, threads=threads, record=False)
    placements = np.array(stats.placements)
    return {
        "placement": float(placements.mean()) if len(placements) else float("nan"),
        "top4": float((placements <= 4).mean()) if len(placements) else float("nan"),
        "first": float((placements == 1).mean()) if len(placements) else float("nan"),
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    import taverngym

    net_config = TavernNetConfig.from_taverngym(
        embed_dim=args.embed_dim,
        actor_hidden=tuple(args.actor_hidden),
        critic_hidden=tuple(args.critic_hidden),
    )
    ppo_config = PPOConfig(
        epochs=args.epochs,
        minibatch_size=args.minibatch_size,
        clip_epsilon=args.clip,
        entropy_coefficient=args.entropy_coef,
        target_kl=args.target_kl or None,
    )
    actor, critic = TavernActor(net_config), TavernCritic(net_config)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)

    start = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        saved = TavernNetConfig.from_dict(state["metadata"]["net_config"])
        if saved != net_config:
            actor, critic = TavernActor(saved), TavernCritic(saved)
            actor_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
            critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)
            net_config = saved
            print("note: network sizes taken from the checkpoint")
        actor.load_state_dict(state["actor"])
        critic.load_state_dict(state["critic"])
        actor_opt.load_state_dict(state["actor_optimizer"])
        critic_opt.load_state_dict(state["critic_optimizer"])
        start = int(state["iteration"])
        print(f"resumed from {args.resume} at iteration {start}")

    if args.action_penalty < 0:
        raise ValueError("action-penalty must be non-negative.")
    if args.self_play and not 0 <= args.bot_seats <= 6:
        raise ValueError("bot-seats must be in [0, 6] with --self-play.")
    opponent_seats = tuple(range(1, 8 - args.bot_seats)) if args.self_play else ()
    pool: list[TavernActor] = [frozen(actor)] if args.self_play else []

    n_params = sum(p.numel() for p in actor.parameters())
    print(f"taverngym: {taverngym.OBS_FLOATS} features, {taverngym.OBS_CARDS} card slots, "
          f"{taverngym.N_CARDS} cards, {taverngym.N_ACTIONS} actions; actor parameters: {n_params:,}")
    print(f"opponents: {'self-play, snapshot seats ' + str(opponent_seats) if opponent_seats else '7 scripted bots'}")
    if args.action_penalty:
        print(f"action penalty: {args.action_penalty} per board move or freeze toggle")
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metadata = {"net_config": net_config.to_dict(), "simulator": "taverngym", "args": {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}

    for iteration in range(start + 1, start + args.iterations + 1):
        t0 = time.perf_counter()
        actor.eval()
        critic.eval()
        buffer, stats = collect_tavern_rollout(
            actor, critic,
            n_games=args.games,
            seed=args.seed * 1_000_000 + iteration,
            gamma=args.gamma, gae_lambda=args.gae_lambda,
            opponents=pool if opponent_seats else (),
            opponent_seats=opponent_seats,
            threads=args.threads,
            max_actions_per_turn=args.max_actions_per_turn or None,
            padding_penalty=args.action_penalty,
        )
        t1 = time.perf_counter()
        actor.train()
        critic.train()
        metrics = update_ppo(actor, critic, buffer, actor_opt, critic_opt, ppo_config)
        t2 = time.perf_counter()
        if opponent_seats:
            pool.append(frozen(actor))
            del pool[: -args.pool_size]

        counts = stats.action_counts
        decisions = max(stats.decisions, 1)
        print(
            f"iteration={iteration} games={stats.episodes} decisions={stats.decisions} "
            f"placement={stats.mean_placement:.2f} return={buffer.rewards.sum().item() / max(stats.episodes, 1):.3f} "
            f"policy_loss={metrics.policy_loss:.5f} value_loss={metrics.value_loss:.5f} "
            f"entropy={metrics.entropy:.3f} approx_kl={metrics.approximate_kl:.4f} epochs={metrics.epochs_completed} "
            f"moves={counts[MOVE_ACTIONS].sum() / decisions:.0%} freeze={counts[FREEZE_ACTION] / decisions:.0%} "
            f"end_turn={counts[0] / decisions:.0%} truncated={stats.truncated_episodes} "
            f"rollout_s={t1 - t0:.1f} update_s={t2 - t1:.1f}",
            flush=True,
        )

        if args.eval_every and iteration % args.eval_every == 0:
            actor.eval()
            result = evaluate_vs_bots(actor, args.eval_games, 900_000_000, args.threads)
            print(f"  eval vs 7 scripted bots ({args.eval_games} games): placement={result['placement']:.2f} "
                  f"top4={result['top4']:.0%} first={result['first']:.0%}", flush=True)

        if iteration % args.save_every == 0 or iteration == start + args.iterations:
            for name in (f"ppo_{iteration}.pt", "ppo_latest.pt"):
                save_checkpoint(args.checkpoint_dir / name, actor, critic, actor_opt, critic_opt,
                                iteration=iteration, seed=args.seed, ppo_config=ppo_config, metadata=metadata)


if __name__ == "__main__":
    main()
