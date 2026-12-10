"""Four-game local integration check; deliberately not a performance benchmark."""
import argparse
import csv
import platform
import subprocess
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from hsbg.actor import ActorNetwork
from hsbg.critic import CriticNetwork
from hsbg.checkpoint import load_checkpoint
from hsbg.env import BattlegroundsEnv, placement_reward
from hsbg.game.legal import RecruitActionKind as K

PROFILE = ROOT / "data/profiles/initial-15.6.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "checkpoints/best_9000/ppo_latest.pt")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/baseline_smoke")
    parser.add_argument("--seed", type=int, default=900000100,
                        help="First of two matched environment seeds.")
    return parser.parse_args()


class ScriptedPolicy:
    """Simple own-state-only baseline: fill board, then upgrade or end.

    Greedy buyer prioritizes PLAY, BUY, UPGRADE, END. Tavern upgrader
    prioritizes PLAY, UPGRADE, BUY, END. Buying requires a free board slot;
    highest printed attack+health (plus own bonuses) wins, ties use legal order.
    No selling/replacement, synergy scoring, rerolling or tactical board moves.
    These smoke policies are not claimed to be strong opponents.
    """
    def __init__(self, env, seat, upgrade_first):
        self.env, self.seat = env, seat
        self.priority = (
            (K.PLAY, K.UPGRADE_TAVERN, K.BUY, K.END_RECRUIT)
            if upgrade_first
            else (K.PLAY, K.BUY, K.UPGRADE_TAVERN, K.END_RECRUIT)
        )
        self.cards = {c.card_id: c for c in env.cards}

    def choose_action(self, legal_actions, rng):
        player = self.env.engine.player_state(self.seat)
        for kind in self.priority:
            choices = [a for a in legal_actions if a.kind == kind]
            if kind == K.BUY:
                if len(player.board) >= self.env.profile.rules.board_limit:
                    continue
                offers = {o.offer_id: o for o in player.shop}
                def score(action):
                    offer = offers[action.target_id]
                    card = self.cards[offer.definition_id]
                    return card.attack + card.health + offer.attack_bonus + offer.health_bonus
                if choices:
                    return max(choices, key=score)
            elif choices:
                return choices[0]
        raise AssertionError("No supported legal action, including END_RECRUIT")


@torch.no_grad()
def main():
    if not __debug__:
        raise RuntimeError("Run without -O / PYTHONOPTIMIZE: assertions perform the checks.")
    args = parse_args()
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {checkpoint}")
    with checkpoint.open("rb") as handle:
        if handle.read(100).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError("Checkpoint is a Git LFS pointer. Download the model with git lfs pull first.")
    output = args.output.resolve()
    # Never overwrite earlier evidence or leave a stale success marker.
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    template = BattlegroundsEnv.from_profile(PROFILE)
    actor, critic = ActorNetwork.from_env(template), CriticNetwork.from_env(template)
    state = load_checkpoint(checkpoint, actor, critic)
    actor.eval()
    results = []
    start = time.monotonic()
    for name, upgrade_first in (("greedy_buyer", False), ("tavern_upgrader", True)):
        for episode, seat in enumerate(("player-1", "player-5")):
            seed = args.seed + episode
            game = f"{name}_{seed}_{seat}"
            env = BattlegroundsEnv.from_profile(PROFILE, learner_id=seat)
            env.opponents = {f"player-{i}": ScriptedPolicy(env, f"player-{i}", upgrade_first) for i in range(1, 9) if f"player-{i}" != seat}
            observation, info = env.reset(seed)
            applied = []
            original_apply = env.engine.apply_action
            def checked_apply(player_id, action, **kwargs):
                legal = env.engine.legal_actions(player_id)
                assert action in legal, (player_id, action)
                row = {"seat": player_id, "turn": env.engine.state.turn, "kind": action.kind.value, "target": action.target_id, "effect_target": action.effect_target_id, "legal": True}
                value = original_apply(player_id, action, **kwargs)
                applied.append(row)
                return value
            env.engine.apply_action = checked_apply
            total_reward = 0.0
            decisions = 0
            with (output / f"{game}_policy.jsonl").open("w") as log:
                while True:
                    assert np.isfinite(observation).all()
                    mask = torch.as_tensor(info["action_mask"], dtype=torch.bool)
                    assert mask.any()
                    obs = torch.as_tensor(observation, dtype=torch.float32)
                    dist = actor.distribution(obs, mask)
                    probs = dist.probs
                    assert torch.isfinite(probs).all() and torch.isclose(probs.sum(), torch.tensor(1.0))
                    assert probs[~mask].sum().item() == 0.0
                    action, log_prob, entropy = actor.act(obs, mask, deterministic=True)
                    index = int(action.item())
                    assert mask[index] and index == int(probs.argmax())
                    assert torch.isfinite(log_prob) and torch.isfinite(entropy)
                    record = {"step": decisions, "turn": info["turn"], "action": index, "description": env.describe_action(index), "legal_indices": mask.nonzero().flatten().tolist(), "probabilities": probs.tolist(), "log_probability": log_prob.item(), "entropy": entropy.item()}
                    observation, reward, terminated, truncated, info = env.step(index)
                    record.update(reward=float(reward), terminated=terminated, truncated=truncated, placement=info["placement"])
                    log.write(json.dumps(record) + "\n")
                    total_reward += float(reward)
                    decisions += 1
                    assert decisions < 20000, "Unexpected episode length"
                    if terminated or truncated:
                        break
            place = int(info["placement"])
            assert terminated and not truncated and 1 <= place <= 8
            assert abs(total_reward - placement_reward(place, 8)) < 1e-7
            assert not info["action_mask"].any()
            assert len(applied) == len(env.engine.action_history)
            assert sum(a["seat"] == seat for a in applied) == decisions
            with (output / f"{game}_actions.jsonl").open("w") as log:
                for row in applied:
                    log.write(json.dumps(row) + "\n")
            counts = Counter(a["kind"] for a in applied if a["seat"] != seat)
            row = {"baseline": name, "seed": seed, "learner_seat": seat, "placement": place, "reward": total_reward, "ppo_decisions": decisions, "all_actions_checked": len(applied), "illegal_actions": 0, "terminated": terminated, "truncated": truncated, "turn": info["turn"], "opponent_action_counts": json.dumps(dict(counts), sort_keys=True)}
            results.append(row)
            print(json.dumps(row), flush=True)
    with (output / "games.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    # Read saved files back: logged probability masks, terminal records and counts.
    with (output / "games.csv").open(newline="") as handle:
        saved = list(csv.DictReader(handle))
    assert len(saved) == 4
    for row in saved:
        game = f'{row["baseline"]}_{row["seed"]}_{row["learner_seat"]}'
        policy = [json.loads(line) for line in (output / f"{game}_policy.jsonl").read_text().splitlines()]
        actions = [json.loads(line) for line in (output / f"{game}_actions.jsonl").read_text().splitlines()]
        assert len(policy) == int(row["ppo_decisions"])
        assert len(actions) == int(row["all_actions_checked"])
        assert policy[-1]["terminated"] and policy[-1]["placement"] == int(row["placement"])
        assert abs(sum(p["reward"] for p in policy) - float(row["reward"])) < 1e-7
        assert all(p["action"] in p["legal_indices"] for p in policy)
    meta = {
        "purpose": "Smoke check only; not a statistically meaningful benchmark",
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_iteration": state["iteration"],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "policy_mode": "greedy",
        "action_penalty": 0,
        "device": "cpu",
        "games": 4,
        "environment_seeds": [args.seed, args.seed + 1],
        "learner_seats": ["player-1", "player-5"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        # HEAD can precede an uncommitted smoke script; its exact bytes are hashed above.
        "checkout_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "elapsed_seconds": time.monotonic() - start,
        "all_checks_passed": True,
        "limitations": (
            "Simple rules; no replacement or synergy optimization. Two seats only; "
            "learner always acts first in this environment. No model training or weight updates."
        ),
    }
    (output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
