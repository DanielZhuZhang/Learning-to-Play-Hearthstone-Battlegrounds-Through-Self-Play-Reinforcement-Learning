"""Evaluate a TavernGym checkpoint.

Against 7 scripted bots (default), or against 7 copies of a reference
checkpoint with --reference. The learner samples its actions unless --greedy.
Mean placement: 1 = always first, 8 = always last, 4.5 = an even match.

    python rl/eval_tavern.py checkpoints/tavern/ppo_latest.pt --games 256 --threads 8
    python rl/eval_tavern.py checkpoints/tavern/ppo_500.pt --reference checkpoints/tavern/ppo_100.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hsbg.tavern.nets import TavernActor, TavernNetConfig  # noqa: E402
from hsbg.tavern.rollout import play_batch  # noqa: E402

MOVE_ACTIONS = slice(196, 245)


def load_actor(path: Path) -> TavernActor:
    state = torch.load(path, map_location="cpu")
    actor = TavernActor(TavernNetConfig.from_dict(state["metadata"]["net_config"]))
    actor.load_state_dict(state["actor"])
    return actor.eval()


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a TavernGym checkpoint.")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--seed", type=int, default=900_000_000)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--reference", type=Path, help="opponents are 7 copies of this checkpoint (sampling)")
    p.add_argument("--greedy", action="store_true", help="learner always takes its top choice")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    actor = load_actor(args.checkpoint)
    kwargs = {}
    if args.reference:
        kwargs = {"opponents": [load_actor(args.reference)], "opponent_seats": tuple(range(1, 8))}
    _, _, stats = play_batch(actor, None, n_games=args.games, seed=args.seed, threads=args.threads,
                             deterministic=args.greedy, record=False, **kwargs)

    placements = np.array(stats.placements)
    counts = stats.action_counts
    opponents = f"7 copies of {args.reference}" if args.reference else "7 scripted bots"
    print(f"{args.checkpoint} vs {opponents}, {args.games} games, learner {'greedy' if args.greedy else 'sampling'}")
    print(f"mean placement {placements.mean():.2f}  (noise about +/-{4.6 / max(len(placements), 1) ** 0.5:.2f})")
    print(f"top 4 {np.mean(placements <= 4):.0%}  first {np.mean(placements == 1):.0%}  "
          f"truncated games {stats.truncated_episodes}")
    print(f"decisions per game {stats.decisions / max(stats.episodes, 1):.0f}  "
          f"moves {counts[MOVE_ACTIONS].sum() / max(stats.decisions, 1):.0%}")
    print("placement counts 1..8:", np.bincount(placements, minlength=9)[1:].tolist())


if __name__ == "__main__":
    main()
