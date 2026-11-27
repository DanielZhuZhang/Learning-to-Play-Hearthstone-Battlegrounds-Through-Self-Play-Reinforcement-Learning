# PPO on TavernGym (branch `taverngym`)

This branch trains the project's PPO agent on **TavernGym**, the Battlegrounds engine from
[AutoTavern](https://github.com/MCG-NJU/AutoTavern) (MIT license; paper: Ma & Wang,
arXiv 2610.33845). TavernGym is a Rust engine with Python bindings that covers the full card
pool of patch 37.0.2. The project's own 29-card simulator on `main` is untouched.

## What is shared and what is new

| Piece | File | Notes |
|---|---|---|
| PPO update | `hsbg/ppo.py` | unchanged |
| Rollout buffer, GAE | `hsbg/rollout.py` | unchanged (`RolloutBuffer`, `episode_advantages`) |
| Networks | `hsbg/tavern/nets.py` | new: card embedding + MLP actor and critic |
| Rollout collection | `hsbg/tavern/rollout.py` | new: batched games through `taverngym.BatchEnv` |
| Training | `rl/train_tavern.py` | new |
| Evaluation | `rl/eval_tavern.py` | new: vs scripted bots or vs a reference checkpoint |
| Cluster job | `scripts/train_tavern.sbatch` | new |
| Tests | `tests/test_tavern.py` | skipped when taverngym is not installed |

## How it differs from the project's simulator

| | Project simulator | TavernGym |
|---|---|---|
| Cards | 29 | 3,984 card ids (full 37.0.2 pool) |
| Observation | 1,076 numbers | 3,227 numbers in [0, 1] + 124 card ids |
| Actions | 112 | 245 (play a card *at a position*, move, buy, sell, freeze, hero power, choices, magnetize...) |
| Opponents built in | random bots | scripted bots that play reasonably well |
| Reward | placement, +1 to -1 | the same (+ -0.01 for an illegal action, which the mask prevents) |

**Networks.** Each card id goes through a learned 16-number embedding (shared table across
all 124 card slots). Features (after a LayerNorm) and the embeddings are concatenated and fed
to an MLP: actor 512 → 256 → 245 actions (about 2.9 M parameters), critic 256 → 256 → 1.
Actor and critic share no layers, as on `main`.

**Rollouts.** Each iteration builds a fresh `BatchEnv` with `--games` games and plays until
the learner's episode has ended in every game (one episode per game, no bias towards short
games). The learner is seat 0. With `--self-play`, seats 1 to 7 − `--bot-seats` are frozen
snapshots of the learner (from the last `--pool-size` iterations, chosen at random per game
and seat) and the rest are scripted bots. Without it, all 7 opponents are scripted bots.

## Setup

### Windows (no Visual Studio)

TavernGym has no prebuilt package; it is compiled from source.

```bash
# 1. Rust with the GNU toolchain (no admin rights needed)
#    download https://static.rust-lang.org/rustup/dist/x86_64-pc-windows-gnu/rustup-init.exe
rustup-init.exe -y --default-host x86_64-pc-windows-gnu --profile minimal

# 2. The build needs a working `dlltool`. LLVM's llvm-ar acts as one when named dlltool.exe:
rustup component add llvm-tools --toolchain 1.98.1-x86_64-pc-windows-gnu
mkdir %USERPROFILE%\llvm-shim
copy %USERPROFILE%\.rustup\toolchains\1.98.1-x86_64-pc-windows-gnu\lib\rustlib\x86_64-pc-windows-gnu\bin\llvm-ar.exe %USERPROFILE%\llvm-shim\dlltool.exe
set PATH=%USERPROFILE%\llvm-shim;%USERPROFILE%\.cargo\bin;%PATH%

# 3. A venv that reuses the installed torch, then build taverngym (10-20 min the first time)
python -m venv --system-site-packages .venv-tavern
.venv-tavern\Scripts\python -m pip install -e ".[rl,tavern]"
```

### Linux / Explorer cluster

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
source ~/.cargo/env
module load python/3.13
.venv/bin/python -m pip install -e ".[rl,tavern]"
```

Check it with `python -m pytest tests/test_tavern.py`.

## Running

Train with self-play. Training only against the scripted bots does not learn from scratch:
the untrained agent finishes 8th in nearly every game, so the reward is always about −1 and
there is nothing to learn from (tested: 80 iterations, placement stayed at 7.9–8.0). In
self-play the agent's placements spread from 1st to 8th, and the two scripted-bot seats keep
a fixed opponent in every game.

TavernGym has no per-turn action limit. Like `main`, the adapter allows only "end turn" after
64 actions in a turn (`--max-actions-per-turn`, 0 = off); without it an untrained policy once
reached about 1,700 decisions per game, mostly board moves.

```bash
# self-play: 5 snapshot seats + 2 scripted bots (recommended)
python rl/train_tavern.py --iterations 200 --games 64 --threads 8 --torch-threads 4 \
    --self-play --pool-size 5 --bot-seats 2 --checkpoint-dir checkpoints/tavern_sp --eval-every 25

# learner vs 7 scripted bots only (e.g. to fine-tune an agent that already wins some games)
python rl/train_tavern.py --iterations 200 --games 64 --threads 8 --torch-threads 4 \
    --checkpoint-dir checkpoints/tavern_bots --resume checkpoints/tavern_sp/ppo_latest.pt

# evaluate
python rl/eval_tavern.py checkpoints/tavern_bots/ppo_latest.pt --games 256 --threads 8
python rl/eval_tavern.py checkpoints/tavern_sp/ppo_200.pt --reference checkpoints/tavern_sp/ppo_50.pt

# cluster (self-play by default, 3 seeds)
sbatch --array=0-2 scripts/train_tavern.sbatch
```

PPO settings are flags: `--actor-lr`, `--critic-lr`, `--epochs`, `--minibatch-size` (256),
`--entropy-coef`, `--clip`, `--target-kl` (0 = off), `--gamma`, `--gae-lambda`, plus network
sizes `--embed-dim`, `--actor-hidden`, `--critic-hidden`.

## First measurements (laptop, 16 cores)

- Untrained agent vs 7 scripted bots: mean placement about 7.9 (the bots are competent).
- About 70–90 learner decisions per game vs bots; moves are about 20% of actions
  (vs about 90% on the project simulator).
- 32 games per iteration: about 4 s of play + 7 s of PPO update.
