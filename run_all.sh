#!/usr/bin/env bash

set -euo pipefail

# Run from the repository root.
cd "$(dirname "$0")"

export PYTHONHASHSEED=42
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

if [ -z "${PYTHON:-}" ]; then
    if [ -f .venv/Scripts/python.exe ]; then
        PYTHON="./.venv/Scripts/python.exe"
    elif [ -f .venv/bin/python ]; then
        PYTHON="./.venv/bin/python"
    elif command -v python >/dev/null 2>&1; then
        PYTHON=python
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON=python3
    else
        echo "ERROR: Python not found."
        exit 1
    fi
fi

echo "Python executable: $PYTHON"

# Protect existing experimental results.
if [ -d models ] && \
   [ -n "$(find models -name 'best_model.pth' -print -quit)" ]; then
    echo "Existing checkpoints detected."
    echo "Please run reproduction in a fresh clone."
    exit 1
fi

# Verify dataset availability.
if [ ! -d dataset/EuroSAT_MS ]; then
    echo "ERROR: EuroSAT multispectral dataset not found."
    echo "Download and extract it to dataset/EuroSAT_MS."
    exit 1
fi

# Verify Python environment.
"$PYTHON" --version
"$PYTHON" -m pip check

mkdir -p reproduction_logs

LOG_FILE="reproduction_logs/run_$(date +%Y%m%d_%H%M%S).log"

# Save all subsequent output to the terminal and log file.
exec > >(tee -a "$LOG_FILE") 2>&1

# Preserve published results before regenerating them in this clone.
# The proposal runner requires its experiment directories to be absent.
if [ -d results ]; then
    BACKUP_DIR=$(mktemp -d reproduction_logs/published_results_XXXXXX)
    mv results "$BACKUP_DIR/results"
    echo "Published results preserved at: $BACKUP_DIR/results"
fi

START_TIME=$(date +%s)

echo "========================================"
echo "EuroSAT Land-Cover Mapping"
echo "Complete Reproduction Pipeline"
echo "========================================"

echo "Started: $(date)"
echo "Random seed: 42"
echo "Maximum epochs: 30"
echo "Batch size: 64"

"$PYTHON" --version

"$PYTHON" -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA version:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
print('Device:', torch.cuda.get_device_name(0)
      if torch.cuda.is_available() else 'CPU')
"

echo ""
echo "[1/11] Creating dataset splits"
"$PYTHON" src/split_dataset.py

echo ""
echo "[2/11] Computing training normalization"
"$PYTHON" src/compute_normalization.py

echo ""
echo "[3/11] Training original seven models"
"$PYTHON" src/run_experiments.py

echo ""
echo "[4/11] Training additional three models"
"$PYTHON" src/run_proposal_experiments.py

echo ""
echo "[5/11] Evaluating all ten models"
"$PYTHON" src/evaluate_experiments.py

echo ""
echo "[6/11] Generating main results table"
"$PYTHON" src/compare_experiments.py

echo ""
echo "[7/11] Generating comparison figures"
"$PYTHON" src/plot_comparison.py

echo ""
echo "[8/11] Computing baseline controls"
"$PYTHON" src/baseline_controls.py

echo ""
echo "[9/11] Performing statistical analysis"
"$PYTHON" src/statistical_analysis.py

echo ""
echo "[10/11] Performing failure analysis"
"$PYTHON" src/error_analysis.py

echo ""
echo "[11/11] Computing spectral permutation importance"
"$PYTHON" src/band_importance.py

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo ""
echo "========================================"
echo "REPRODUCTION COMPLETED SUCCESSFULLY"
echo "========================================"

echo "Finished: $(date)"
echo "Total runtime: $ELAPSED seconds"

echo "Main results table:"
echo "results/comparison/experiment_comparison.csv"

echo "Execution log:"
echo "$LOG_FILE"
