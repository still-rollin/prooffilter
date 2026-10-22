#!/bin/bash
# ReProver retriever on PSEB T7 + T8 (and optionally T6/T2/T3) on one GPU.
#
# Edit the lines marked EDIT for your cluster, then:   sbatch reprover_cluster.sbatch
#
# Files this job needs in $PSEB_DIR (copy them over first):
#   pseb_reprover_eval.py  pseb_baselines.py  pseb_t8_baseline.py
#   tasks_full/t8.jsonl            (and t2/t3/t6.jsonl if you run those)
#   t7_conditions/*.jsonl          (made by pseb_t7_suite.py --dump-dir)
# The model (kaiyuy/leandojo-lean4-retriever-byt5-small) is downloaded from
# Hugging Face on first use, so the node needs internet access, or set
# HF_HOME to a folder where you have already cached it (see the note below).

#SBATCH --job-name=pseb-reprover
#SBATCH --partition=gpu            # EDIT: your GPU partition
#SBATCH --gres=gpu:1               # one GPU is enough
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00            # T7 + T8 need minutes; leave slack
#SBATCH --output=reprover_%j.log
##SBATCH --account=YOUR_ACCOUNT    # EDIT if your cluster requires one

set -euo pipefail

PSEB_DIR="$HOME/pseb"              # EDIT: where you copied the files
cd "$PSEB_DIR"

# --- environment (EDIT to match your cluster) ---------------------------------
# module load cuda python           # if your cluster uses modules
# source "$HOME/venvs/pseb/bin/activate"
# One-time setup, if you have no environment yet:
#   python -m venv ~/venvs/pseb && source ~/venvs/pseb/bin/activate
#   pip install torch transformers sentencepiece numpy
#
# If compute nodes have no internet, cache the model on a login node first:
#   python -c "from transformers import AutoTokenizer, T5EncoderModel; \
#     m='kaiyuy/leandojo-lean4-retriever-byt5-small'; \
#     AutoTokenizer.from_pretrained(m); T5EncoderModel.from_pretrained(m)"
# and keep HF_HOME the same here:
# export HF_HOME="$HOME/.cache/huggingface"
# export HF_HUB_OFFLINE=1

nvidia-smi || true
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda available:", torch.cuda.is_available())
PY

# --- run ----------------------------------------------------------------------
# T7 matched-control conditions + T8, 1000 queries (same sample as the baselines).
python pseb_reprover_eval.py \
    --tasks-dir tasks_full \
    --tasks t7,t8 \
    --t7-dir t7_conditions \
    --sample 1000 --seed 0 \
    --out reprover_t7_t8.json

# Optional, much larger and of limited value (ReProver is a premise retriever):
# python pseb_reprover_eval.py --tasks-dir tasks_full --tasks t6 \
#     --sample 1000 --out reprover_t6.json
# python pseb_reprover_eval.py --tasks-dir tasks_full --tasks t2,t3 \
#     --sample 1000 --out reprover_t2_t3.json

echo "done"
