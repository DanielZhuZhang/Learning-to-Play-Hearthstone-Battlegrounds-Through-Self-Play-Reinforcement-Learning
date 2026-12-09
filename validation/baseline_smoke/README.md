# Baseline evaluation smoke check

Jingying Gao added this small local check to exercise two scripted opponent
strategies, PPO action masking, episode termination and result logging. It is
supporting work for issue #32, **not completion of its stronger-baseline benchmark**.

## Reproduce

From the repository root, with Python 3.11+ and the RL dependencies installed:

```bash
python -m pip install -e '.[rl,dev]'
git lfs pull --include='checkpoints/best_9000/ppo_latest.pt'
python scripts/smoke_baselines.py \
  --checkpoint checkpoints/best_9000/ppo_latest.pt \
  --output results/baseline_smoke
```

Git LFS must be installed to retrieve the actual checkpoint. A pointer text file
is not a model; the script reports this explicitly. Alternatively, pass the path
to an already downloaded compatible checkpoint. No GPU or Explorer job is needed.
Run without Python's `-O` option because assertions perform the validation.
The output directory must not already exist; use a new directory for each run.

The script performs four games on one CPU thread, with a frozen, greedy PPO actor:
two games per baseline, using the same seed/seat pairs for both. The default
pairs are seed 900000100 / player-1 and seed 900000101 / player-5.
`--seed` changes the first seed. Evaluation uses zero action penalty, so reward
is solely the terminal placement reward. No optimizer or training is run.

## Opponents

- **Greedy buyer:** play a held minion first, then buy the legal shop offer with
  highest printed attack + health + its bonuses, then upgrade, then end the turn.
- **Tavern upgrader:** play first, then prioritize a legal upgrade over buying;
  otherwise use the same purchase rule and end the turn.

Both only buy when there is board space. Ties and legal Battlecry targets use
the supplied legal-action order. They inspect their own player's state and public
card definitions only. These intentionally simple rules do not sell/replace
minions, optimize synergies, reroll or reorder their boards. They have not been
established as strong baselines.

## Checks and output

The script checks finite observations and action probabilities, probabilities
summing to one, zero probability on illegal actions, and a legal greedy PPO choice.
Every applied learner/opponent action is checked against the engine's legal-action
list, including forced end-turn actions. It checks normal episode termination,
placement range, terminal reward, empty terminal action mask, and action counts.
Finally, saved files are read back to verify their counts and terminal results.

Each run writes:

- `games.csv`: four game summaries, placements, rewards and opponent action counts.
- `*_policy.jsonl`: each PPO decision, legal indices, all action probabilities,
  action name, reward and termination flags.
- `*_actions.jsonl`: applied actions for all seats, including action targets.
- `metadata.json`: success marker written only after all checks pass, checkpoint
  and script hashes, runtime versions, seed/seat choices and limitations.

An error exits unsuccessfully; partial logs may remain, but there will be no new
success metadata. Existing output directories are never overwritten.
Full logs are generated under the ignored `results/` directory. Only the small
verified CSV and metadata snapshot are committed here; no model is duplicated.

## Observed smoke result

The iteration-9000 model with SHA-256
`f8ac562017c663625157eba99729e077b7b379c42ab14fefcb07127d22398f74`
finished all four games in first place. All **1,841 applied actions**, including
**1,065 PPO decisions**, passed the legality checks. Result-file readback passed.
See [games.csv](games.csv) and [metadata.json](metadata.json).

Tests for opponent priorities, strongest available purchase, legal Battlecry
targets, full boards and end-turn fallback can be run with:

```bash
python -m pytest tests/test_smoke_baselines.py tests/test_agents.py tests/test_evaluate.py -q
```

This is an integration check, not a win-rate estimate or evidence of superior
play. Two seed/seat pairs do not balance all eight seats, and the environment
always lets the learner recruit first even when its seat changes. A complete
issue #32 evaluation needs stronger rules and a larger, controlled evaluation.
