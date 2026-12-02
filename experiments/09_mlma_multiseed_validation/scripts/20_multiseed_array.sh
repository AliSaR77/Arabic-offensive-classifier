#!/bin/bash
#SBATCH --job-name=mlma-seeds
#SBATCH --partition=gpu-student
#SBATCH --qos=gpu-student
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-39%2
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
. /etc/profile.d/conda.sh
conda activate /data/shared_envs/gpu_pytorch

MODELS=(MARBERTv2 MARBERT AraBERT_Twitter CAMeLBERT_DA)
TASKS=(directness hostility target_attribute target_group annotator_sentiment)
SEEDS=(43 44)

INDEX=${SLURM_ARRAY_TASK_ID}
MODEL_INDEX=$((INDEX / 10))
TASK_INDEX=$(((INDEX / 2) % 5))
SEED_INDEX=$((INDEX % 2))

MODEL=${MODELS[$MODEL_INDEX]}
TASK=${TASKS[$TASK_INDEX]}
SEED=${SEEDS[$SEED_INDEX]}

echo "Job: $SLURM_JOB_ID Array task: $SLURM_ARRAY_TASK_ID"
echo "Node: $SLURMD_NODENAME GPU: $CUDA_VISIBLE_DEVICES"
echo "Running model=$MODEL task=$TASK seed=$SEED"
nvidia-smi
python train_single_task.py --model "$MODEL" --task "$TASK" --seed "$SEED"
