# Learning to Play Hearthstone Battlegrounds Through Self-Play Reinforcement Learning

## Overview

Hearthstone Battlegrounds is an eight-player auto-battler. Each turn, players spend gold to buy, sell and arrange minions, then their boards fight automatically. The last player standing wins, and the result of a game is a placement from 1st to 8th.

The game is hard for reinforcement learning:
- **Sparse reward.** A game lasts hundreds of decisions, but the only feedback is the placement at the end.
- **Shifting opponents.** Seven opponents share the same minion pool and change their play over time.
- **Randomness.** Tavern offers, combat targets and pairings are all random.
- **Changing actions.** Which actions are legal changes at every step.

This project trains an agent to play from scratch, with no human data. It uses **Proximal Policy Optimization (PPO)** and **self-play** against frozen copies of itself, on a game simulator built for the project. The simulator uses a 29-card pool from patch 15.6 and implements a subset of card effects, so it is a simplified version of the real game.

Detailed documentation: [METHOD.md](METHOD.md) explains the environment, networks and training algorithm; [RUNNING.md](RUNNING.md) lists every command-line option.

## Features

- **Game simulator**
  - A seeded, reproducible eight-player match engine: tavern, economy, tavern tiers, combat, damage and elimination.
  - Card stats and effects are read from JSON (battlecries, deathrattles, Divine Shield, Taunt, Poisonous), so card pools and rules change without code changes.

- **Reinforcement learning environment**
  - A Gym-style interface (`reset` / `step`) for one seat.
  - A 1,076-number observation.
  - 112 actions, with a mask of the ones that are legal.
  - A placement reward from +1 (1st) to −1 (8th).
  - An optional small penalty for board moves and freeze toggles (the project's operational definition of "padding"). These actions can also be strategically useful.

- **PPO with self-play**
  - Actor-critic networks, with the actor masked so it only chooses legal actions.
  - Clipped PPO with Generalized Advantage Estimation, an entropy bonus, gradient clipping and KL early stopping.
  - Opponents drawn from a pool of the agent's recent snapshots, mixed with random bots.
  - Games played in parallel worker processes.
  - Checkpoints that restore model and optimizer state, iteration count and next environment seed, and runs that can branch from a checkpoint. Resuming is not bit-for-bit continuation: RNG states and the historical opponent pool are not saved.

- **Evaluation**
  - Placement against random bots, with configurable evaluation seeds. Choose a range that does not overlap any training run; the CLI defaults alone do not guarantee this.
  - Learning curves: every checkpoint of a run against 7 copies of a fixed reference checkpoint.
  - Round-robin tournaments between checkpoints.

- **Desktop client**
  - A Pygame client for playing against random bots or trained agents, or watching agents play each other.

## Document Overview

- `hsbg/game/`: the game simulator (engine, state, actions, legal moves, tavern, minion pool, combat, card effects, random bots). It has no RL code.
- `hsbg/data/`: loading and validating the card library and profiles.
- `hsbg/env.py`: the RL environment: observation encoding, action mask, reward, action penalty and opponent seats.
- `hsbg/actor.py`, `hsbg/critic.py`: the policy and value networks.
- `hsbg/rollout.py`: plays games with the current policy and computes GAE advantages.
- `hsbg/ppo.py`: the PPO update.
- `hsbg/selfplay.py`: the snapshot pool and frozen-agent opponents.
- `hsbg/parallel.py`: plays a batch of games in parallel worker processes.
- `hsbg/checkpoint.py`: saves and restores training state.
- `hsbg/play.py`, `hsbg/pygame_gui.py`, `hsbg/gui.py`, `hsbg/agent_bot.py`, `hsbg/ui_common.py`: the desktop client.
- `rl/train_ppo.py`: the training entry point.
- `rl/evaluate.py`: evaluates one checkpoint against random bots.
- `rl/learning_curve.py`: scores every checkpoint of a run against random bots and a reference checkpoint.
- `rl/tournament.py`: round-robin tournament between checkpoints.
- `rl/minimal_example.py`, `rl/critic_example.py`: small examples of the environment and critic.
- `scripts/train_ppo.sbatch`: SLURM job for one training run per array task, with automatic resume and branching.
- `scripts/eval_branches.sbatch`: SLURM job that evaluates a set of branched runs.
- `data/cards.json`: the card library (stats, text and effects).
- `data/profiles/`: game rules and the enabled card pool.
- `tests/`: the pytest suite.
- `checkpoints/`: trained checkpoints, stored with Git LFS. `best_9000/` is the strongest agent (9,000 iterations, from stage 4 below); the others are early runs.
- `papers/`: background reading (see [papers/README.md](papers/README.md)).
- `report_figures/`: reproducible Run 1 figures, English captions and explicitly sourced summary CSVs (see [report_figures/README.md](report_figures/README.md)).
- `scripts/plot_report_figures.py`: regenerates those figures without running training.

## Getting Started

### Prerequisites

- Python 3.11+
- Git with [Git LFS](https://git-lfs.com), for the included checkpoints
- A CPU. A GPU is not required.

Python packages, installed in step 4 below:

| Extra | Packages | Needed for |
|---|---|---|
| `rl` | numpy, torch | training and evaluation |
| `gui` | pygame | the desktop client |
| `dev` | pytest | the tests |
| `report` | matplotlib | regenerating report figures |

### Installation

1. Set up Git LFS (once per machine) and clone the repository:
   ```bash
   git lfs install
   git clone https://github.com/DanielZhuZhang/Learning-to-Play-Hearthstone-Battlegrounds-Through-Self-Play-Reinforcement-Learning.git
   cd Learning-to-Play-Hearthstone-Battlegrounds-Through-Self-Play-Reinforcement-Learning
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   ```

3. Install PyTorch. On macOS, use the normal package index:
   ```bash
   python -m pip install torch
   ```
   On Linux/Windows when a CPU-only build is desired:
   ```bash
   python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```

4. Install the project with all extras:
   ```bash
   python -m pip install -e ".[rl,gui,dev]"
   ```

5. Check the installation:
   ```bash
   python -m pytest -q
   python rl/minimal_example.py
   ```

If a checkpoint fails to load, it is probably a Git LFS pointer rather than the real file; run `git lfs pull`.

### Quick local verification (no cluster required)

These commands run a tiny fresh experiment in a separate directory; they do not reproduce the reported training results or overwrite the included models. Run them from the repository root after activating the virtual environment:

```bash
python rl/train_ppo.py --self-play --pool-size 5 --random-opponents 2 --workers 1 --iterations 1 --episodes-per-rollout 1 --save-every 1 --checkpoint-dir checkpoints/smoke_check
python rl/evaluate.py checkpoints/smoke_check/ppo_latest.pt --episodes 2 --seed 900000000
python rl/train_ppo.py --resume checkpoints/smoke_check/ppo_latest.pt --self-play --pool-size 5 --random-opponents 2 --workers 1 --iterations 1 --episodes-per-rollout 1 --save-every 1 --checkpoint-dir checkpoints/smoke_check
```

The last command should print `iteration=2` and create `ppo_2.pt`. In the Python CLI, `--iterations` means **additional iterations**; in the SLURM script, `TOTAL_ITERATIONS` is the **absolute target**. Keep the same self-play, reward and rollout settings when continuing a run.

For a quick check of the provided trained model (requires its LFS download):

```bash
python rl/evaluate.py checkpoints/best_9000/ppo_latest.pt --episodes 2 --seed 900000000
```

Two games are an installation check, not a performance benchmark. For a research comparison, use a prespecified larger evaluation set and record the checkpoint, seed range, opponent, action-selection mode and code commit.

### Where files live

| Artifact | Location | Included in a clone? |
| --- | --- | --- |
| Selected model snapshots | `checkpoints/**/ppo_latest.pt` | Yes, after Git LFS download |
| Intermediate training checkpoints | `checkpoints/<run>/ppo_<iteration>.pt` | No; obtain from the original run or regenerate |
| Cluster console logs | `logs/` | No; generated by SLURM |
| Raw branch evaluation CSV/text | `results/run2/`, `results/run3/` | No; generated by the evaluation script |
| Historical experiment summaries | [EXPERIMENTS.md](EXPERIMENTS.md) | Yes |
| Figure inputs and exports | [report_figures/](report_figures/) | Yes; inputs are transcribed summaries, not raw episode data |

The full reproduction commands below require historical checkpoint directories that are not all distributed with the repository. `best_9000/ppo_latest.pt` is available for a demo; its presence alone does not supply the missing Run 2/3 evaluation tables. The current `EXPERIMENTS.md` still marks Run 2 results as pending. Do not infer the current cluster job status from that document.

### Play or watch

```bash
python -m hsbg.play                                                   # you against 7 random bots
python -m hsbg.play --agent checkpoints/best_9000/ppo_latest.pt       # you against a trained agent
python -m hsbg.play --spectate --agent checkpoints/best_9000/ppo_latest.pt \
  --agent-seats player-1,player-2,player-3,player-4,player-5,player-6,player-7,player-8   # agent in all 8 seats
```

## Reproducing the Results

The results were produced on a SLURM cluster, with one 8-CPU job per training run.

**One-time cluster setup:** follow installation steps 1–4 with `module load python/3.13` loaded first, then run `mkdir -p logs`. Submit every job from the repository root.

**How runs work:**
- Each array task is a separate run with its own seed (7 + task × 1,000,000), saved to `checkpoints/<RUN_NAME>_s<task>/`.
- If a job stops at the 24-hour limit, submit the same command again: it resumes from that run's `ppo_latest.pt`.
- Every run uses the same PPO settings: 16 games per iteration, learning rate 3×10⁻⁴, γ = 1, λ = 0.95, clip 0.2, entropy bonus 0.01, target KL 0.02, and 5 snapshot plus 2 random-bot opponents.

1. **Self-play from scratch**, 5 seeds, to 1,000 iterations:
   ```bash
   PYTHON_MODULE=python/3.13 sbatch --array=0-4 scripts/train_ppo.sbatch
   ```
   Without a cluster, one seed:
   ```bash
   python rl/train_ppo.py --self-play --pool-size 5 --random-opponents 2 --episodes-per-rollout 16 \
     --workers 8 --save-every 25 --seed 7 --iterations 1000 --checkpoint-dir checkpoints/cluster_selfplay_s0
   ```

2. **Continue to 5,000 iterations, then rank the seeds.** First continue training:
   ```bash
   PYTHON_MODULE=python/3.13 TOTAL_ITERATIONS=5000 sbatch --array=0-4 scripts/train_ppo.sbatch
   ```
   Score each run's learning curve against seed 0's iteration-1,000 checkpoint. Repeat for each seed `_s0` to `_s4`:
   ```bash
   python rl/learning_curve.py checkpoints/cluster_selfplay_s3 --reference checkpoints/cluster_selfplay_s0/ppo_1000.pt \
     --every 20 --episodes 200 --workers 16 --seed 900000000 --csv curve_s3.csv
   ```
   Then run the tournament of the five final checkpoints:
   ```bash
   python rl/tournament.py checkpoints/cluster_selfplay_s{0,1,2,3,4}/ppo_5000.pt --names s0 s1 s2 s3 s4 \
     --episodes 100 --workers 16 --seed 900000000 --csv tournament_5000.csv
   ```

3. **Action-penalty branches from the tournament winner** (seed 2), 5,000 → 7,000 iterations, 3 seeds each. Train the three variants:
   ```bash
   for cfg in "s2base 0" "s2pad0003 0.0003" "s2pad001 0.001"; do
     set -- $cfg
     PYTHON_MODULE=python/3.13 RUN_NAME=$1 ACTION_PENALTY=$2 PENALIZED_ACTIONS=padding \
       TOTAL_ITERATIONS=7000 INIT_FROM='checkpoints/cluster_selfplay_s2/ppo_5000.pt' \
       sbatch --array=0-2 scripts/train_ppo.sbatch
   done
   ```
   Then evaluate them. This writes learning curves and a tournament to `results/run2/`:
   ```bash
   sbatch scripts/eval_branches.sbatch
   ```

4. **Larger penalties from the best stage-3 checkpoint** (`s2pad001_s1`), 7,000 → 9,000 iterations. Train:
   ```bash
   for cfg in "p1pad001 0.001" "p1pad002 0.002" "p1pad003 0.003"; do
     set -- $cfg
     PYTHON_MODULE=python/3.13 RUN_NAME=$1 ACTION_PENALTY=$2 PENALIZED_ACTIONS=padding \
       TOTAL_ITERATIONS=9000 INIT_FROM='checkpoints/s2pad001_s1/ppo_7000.pt' \
       sbatch --array=0-2 scripts/train_ppo.sbatch
   done
   ```
   Then evaluate, writing to `results/run3/`:
   ```bash
   START=checkpoints/s2pad001_s1/ppo_7000.pt VARIANTS="p1pad001 p1pad002 p1pad003" \
     ITERATION=9000 OUT=results/run3 sbatch scripts/eval_branches.sbatch
   ```

**Reading the results:**
- Placement runs from 1 (always first) to 8 (always last). 4.5 is the symmetry reference for evenly treated seats, not a guarantee for the fixed learner seat used in these scripts.
- In a tournament matrix, row *i*, column *j* is checkpoint *i*'s placement against 7 copies of checkpoint *j*.
- `padding` is the share of the agent's decisions that are board moves or freeze toggles.
- The scripts' printed `4.6/sqrt(n)` values are rough heuristics, not confidence intervals computed from the observed outcomes. Summary tables alone cannot establish statistical significance. Seat effects and shared evaluation games also matter.

The explicit `900000000` seed above is a suggested held-out range for new evaluations of the documented runs; it is not a claim about the seeds used for the historical tables. Check it against your actual training seed ranges. `scripts/eval_branches.sbatch` currently uses the learning-curve and tournament CLI defaults (5000 and 7000), which can overlap the original s0 training range; update that evaluation setup before calling new results held-out.

### Regenerate the report figures

```bash
python -m pip install -e ".[report]"
python scripts/plot_report_figures.py
```

This writes PNG and PDF files under `report_figures/`, using the committed summary CSVs. See [the captions and provenance](report_figures/README.md) before using the figures in the report. It does not train or evaluate an agent. Missing s1/s2 curves and Run 2 results remain explicitly incomplete.

## Baseline evaluation smoke check

For a four-game CPU check of scripted opponents, legal actions and result logging,
see the [smoke-check instructions and sample results](validation/baseline_smoke/README.md).
This checks the evaluation pipeline; it is not a full stronger-baseline benchmark.

## Acknowledgments

This project uses the following libraries and resources:
- [PyTorch](https://pytorch.org/) for the neural networks and training
- [NumPy](https://numpy.org/) for observation encoding
- [Pygame](https://www.pygame.org/) for the desktop client
- [pytest](https://pytest.org/) for testing
- Northeastern University's Explorer cluster for compute
- Card statistics and text come from a community-maintained spreadsheet of Battlegrounds cards by patch (`season -1 (beta).xlsx`). Hearthstone and Battlegrounds are trademarks of Blizzard Entertainment; this project is not affiliated with Blizzard.

## Resources

The methods are based on the following papers (copies and a reading index are in [papers/](papers/)):

- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017
- Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, 2016
- Huang and Ontañón, *A Closer Look at Invalid Action Masking in Policy Gradient Algorithms*, 2022
- Bansal et al., *Emergent Complexity via Multi-Agent Competition*, 2018 (self-play with opponent sampling)
- Agarwal et al., *Deep Reinforcement Learning at the Edge of the Statistical Precipice*, 2021 (evaluation across seeds)
- *Hearthstone Battleground: An AI Assistant with Monte Carlo Tree Search*, CATA 2022 (prior work on Battlegrounds)
