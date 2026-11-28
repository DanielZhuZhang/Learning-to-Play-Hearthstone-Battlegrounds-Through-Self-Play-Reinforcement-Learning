#!/bin/bash
# Evaluate a set of runs branched from one checkpoint. Submit from the repository root.
#
# Defaults evaluate Run 2 (s2 branches, 5000 -> 7000):
#     sbatch scripts/eval_branches.sbatch
# Another set of branches, e.g. from pad001_s1 to iteration 9000:
#     START=checkpoints/s2pad001_s1/ppo_7000.pt VARIANTS="p1pad001 p1pad002 p1pad003" \
#       ITERATION=9000 OUT=results/run3 sbatch scripts/eval_branches.sbatch
#
# Step 1, learning curves: for each run <variant>_s<seed>, scores every 20th checkpoint
#   (every 500 iterations) and the final one against 7 copies of START, and reports the
#   padding share (moves and freezes).
# Step 2, tournament: every run's ppo_<ITERATION>.pt plus START, each against 7 copies
#   of each other.
#
# Results go to $OUT (text + CSV) and logs/hsbg-eval-<jobid>.out.
# 9 runs + start at 100 games per pairing take about 2.5 hours on 16 CPUs.

#SBATCH --job-name=hsbg-eval
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail

START="${START:-checkpoints/cluster_selfplay_s2/ppo_5000.pt}"
VARIANTS=(${VARIANTS:-s2base s2pad0003 s2pad001})
SEEDS=(${SEEDS:-0 1 2})
ITERATION="${ITERATION:-7000}"
OUT="${OUT:-results/run2}"
EPISODES="${EPISODES:-100}"            # tournament games per pairing
CURVE_EPISODES="${CURVE_EPISODES:-50}" # learning-curve games per checkpoint per opponent
PYTHON_MODULE="${PYTHON_MODULE:-python/3.13}"

cd "${SLURM_SUBMIT_DIR}"
module load "${PYTHON_MODULE}" 2>/dev/null || true
PY="${SLURM_SUBMIT_DIR}/.venv/bin/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "${OUT}"

# Check everything exists before spending hours.
[[ -f "${START}" ]] || { echo "error: missing ${START}" >&2; exit 1; }
CKPTS=("${START}"); NAMES=(start)
for v in "${VARIANTS[@]}"; do
    for s in "${SEEDS[@]}"; do
        f="checkpoints/${v}_s${s}/ppo_${ITERATION}.pt"
        [[ -f "${f}" ]] || { echo "error: missing ${f} (has that run finished?)" >&2; exit 1; }
        CKPTS+=("${f}"); NAMES+=("${v}_s${s}")
    done
done
echo "job=${SLURM_JOB_ID:-local} host=$(hostname) start=$(date -Is)"
echo "start=${START} variants=${VARIANTS[*]} seeds=${SEEDS[*]} iteration=${ITERATION} out=${OUT}"

echo; echo "===== Step 1: learning curves vs START (${CURVE_EPISODES} games each) ====="
# One variant at a time, its seeds side by side (5 checkpoints each).
for v in "${VARIANTS[@]}"; do
    for s in "${SEEDS[@]}"; do
        "${PY}" rl/learning_curve.py "checkpoints/${v}_s${s}" --reference "${START}" \
            --every 20 --episodes "${CURVE_EPISODES}" --workers 5 \
            --csv "${OUT}/curve_${v}_s${s}.csv" > "${OUT}/curve_${v}_s${s}.txt" 2>&1 &
    done
    wait
    for s in "${SEEDS[@]}"; do echo "--- ${v}_s${s}"; cat "${OUT}/curve_${v}_s${s}.txt"; done
done

echo; echo "===== Step 2: tournament (${EPISODES} games per pairing) ====="
"${PY}" rl/tournament.py "${CKPTS[@]}" --names "${NAMES[@]}" \
    --episodes "${EPISODES}" --workers "${SLURM_CPUS_PER_TASK:-16}" \
    --csv "${OUT}/tournament_${ITERATION}.csv" | tee "${OUT}/tournament_${ITERATION}.txt"

echo "end=$(date -Is)"
