#!/bin/bash
# ============================================
# Run All LDA-RM Experiments
# Submit Track A and Track B jobs to SLURM
# ============================================

set -e

PROJECT_ROOT="/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing"
SCRIPTS_DIR="${PROJECT_ROOT}/scripts"

echo "=== LDA-RM Experiment Launcher ==="
echo ""

# Check if environment exists
if [ ! -d "${PROJECT_ROOT}/lda_rm_env" ]; then
    echo "ERROR: Environment not found at ${PROJECT_ROOT}/lda_rm_env"
    echo "Please run: bash ${SCRIPTS_DIR}/setup_env.sh"
    exit 1
fi

# Check if models are downloaded
if [ ! -d "${PROJECT_ROOT}/models_cache/hub" ]; then
    echo "WARNING: Models may not be downloaded yet."
    echo "Consider running: sbatch ${SCRIPTS_DIR}/download_models.sh"
    echo ""
fi

# Parse arguments
TRACK_A=false
TRACK_B=false
DOWNLOAD=false

for arg in "$@"; do
    case $arg in
        --track-a)
            TRACK_A=true
            ;;
        --track-b)
            TRACK_B=true
            ;;
        --download)
            DOWNLOAD=true
            ;;
        --all)
            TRACK_A=true
            TRACK_B=true
            ;;
        --help)
            echo "Usage: bash run_all.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --download    Submit model download job (lrd_all_serial)"
            echo "  --track-a     Submit Track A exploration job"
            echo "  --track-b     Submit Track B deep dive job"
            echo "  --all         Submit both Track A and Track B"
            echo "  --help        Show this help message"
            echo ""
            echo "Examples:"
            echo "  bash run_all.sh --download      # Download models first"
            echo "  bash run_all.sh --all           # Run both tracks"
            echo "  bash run_all.sh --track-b       # Run only Track B"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Default to running all if no specific track requested
if [ "$TRACK_A" = false ] && [ "$TRACK_B" = false ] && [ "$DOWNLOAD" = false ]; then
    echo "No options specified. Use --help for usage information."
    exit 1
fi

# Submit jobs
cd "${SCRIPTS_DIR}"

if [ "$DOWNLOAD" = true ]; then
    echo "Submitting model download job..."
    JOB_ID=$(sbatch download_models.sh | awk '{print $4}')
    echo "  Download job submitted: ${JOB_ID}"
    echo ""
fi

if [ "$TRACK_A" = true ]; then
    echo "Submitting Track A exploration job..."
    JOB_ID=$(sbatch run_track_a.sh | awk '{print $4}')
    echo "  Track A job submitted: ${JOB_ID}"
    echo ""
fi

if [ "$TRACK_B" = true ]; then
    echo "Submitting Track B deep dive job..."
    JOB_ID=$(sbatch run_track_b.sh | awk '{print $4}')
    echo "  Track B job submitted: ${JOB_ID}"
    echo ""
fi

echo "Jobs submitted. Check status with: squeue -u \$USER"
echo "View logs in: ${PROJECT_ROOT}/outputs/logs/"
