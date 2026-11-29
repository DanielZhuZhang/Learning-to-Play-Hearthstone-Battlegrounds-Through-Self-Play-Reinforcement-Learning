#!/bin/bash
# PPO training on TavernGym (AutoTavern's engine) for a SLURM cluster (Explorer).
#
# One-time setup on a login node, from the repository root (see TAVERNGYM.md):
#     curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
#     source ~/.cargo/env
#     module load python/3.13
#     .venv/bin/python -m pip install -e ".[rl,tavern]"     # builds taverngym (10-20 min)
#     mkdir -p logs
#
# Submit from the repository root:
#     sbatch --array=0-2 scripts/train_tavern.sbatch           # self-play, 3 seeds (default)
#     SELF_PLAY=0 RUN_NAME=tavern_bots sbatch scripts/train_tavern.sbatch   # vs 7 scripted bots only
#     ACTION_PENALTY=0 RUN_NAME=tavern_nopen sbatch --array=0-2 scripts/train_tavern.sbatch  # no padding penalty
#
# ACTION_PENALTY (default 0.003) is a small reward cost per board move or freeze
# toggle, so the agent stops filling turns with them. Moves stay allowed.
#
# Training only against the scripted bots does not learn from scratch: the
# untrained agent finishes 8th nearly every game, so the reward never varies.
#
# Resubmitting the same command resumes from the run's ppo_latest.pt.

#SBATCH --job-name=hsbg-tavern
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.out

set -euo pipefail

# ---- settings (override with VAR=value sbatch ...) -------------------------
RUN_NAME="${RUN_NAME:-tavern_sp}"
TOTAL_ITERATIONS="${TOTAL_ITERATIONS:-2000}"
GAMES="${GAMES:-64}"                    # games per iteration
SAVE_EVERY="${SAVE_EVERY:-25}"
EVAL_EVERY="${EVAL_EVERY:-50}"          # quick eval vs scripted bots; 0 = off
SELF_PLAY="${SELF_PLAY:-1}"
POOL_SIZE="${POOL_SIZE:-5}"
BOT_SEATS="${BOT_SEATS:-2}"
BASE_SEED="${BASE_SEED:-7}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
TORCH_THREADS="${TORCH_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
PYTHON_MODULE="${PYTHON_MODULE:-python/3.13}"
ACTION_PENALTY="${ACTION_PENALTY:-0.003}"  # cost per board move / freeze toggle; 0 = off
EXTRA_ARGS="${EXTRA_ARGS:-}"            # e.g. "--entropy-coef 0.003 --actor-lr 1e-4"
# ---------------------------------------------------------------------------

cd "${SLURM_SUBMIT_DIR}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    RUN_DIR="checkpoints/${RUN_NAME}_s${TASK_ID}"
else
    RUN_DIR="checkpoints/${RUN_NAME}"
fi
SEED=$(( BASE_SEED + TASK_ID * 1000 ))

module load "${PYTHON_MODULE}" 2>/dev/null || echo "note: module ${PYTHON_MODULE} not loaded"
PY="${SLURM_SUBMIT_DIR}/.venv/bin/python"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${TORCH_THREADS}" MKL_NUM_THREADS="${TORCH_THREADS}"
mkdir -p "${RUN_DIR}"

ARGS=(--checkpoint-dir "${RUN_DIR}" --games "${GAMES}" --seed "${SEED}"
      --threads "${THREADS}" --torch-threads "${TORCH_THREADS}"
      --save-every "${SAVE_EVERY}" --eval-every "${EVAL_EVERY}"
      --action-penalty "${ACTION_PENALTY}")
if [[ "${SELF_PLAY}" == "1" ]]; then
    ARGS+=(--self-play --pool-size "${POOL_SIZE}" --bot-seats "${BOT_SEATS}")
fi

DONE=0
if [[ -f "${RUN_DIR}/ppo_latest.pt" ]]; then
    DONE=$("${PY}" -c "import torch,sys; print(int(torch.load(sys.argv[1], map_location='cpu')['iteration']))" "${RUN_DIR}/ppo_latest.pt")
    ARGS+=(--resume "${RUN_DIR}/ppo_latest.pt")
fi
REMAINING=$(( TOTAL_ITERATIONS - DONE ))

echo "job=${SLURM_JOB_ID:-local} task=${TASK_ID} host=$(hostname) start=$(date -Is)"
echo "run_dir=${RUN_DIR} seed=${SEED} self_play=${SELF_PLAY} action_penalty=${ACTION_PENALTY} done=${DONE} target=${TOTAL_ITERATIONS}"
if (( REMAINING > 0 )); then
    # shellcheck disable=SC2086
    "${PY}" rl/train_tavern.py "${ARGS[@]}" --iterations "${REMAINING}" ${EXTRA_ARGS}
fi
"${PY}" rl/eval_tavern.py "${RUN_DIR}/ppo_latest.pt" --games 256 --threads "${THREADS}"
echo "end=$(date -Is)"
