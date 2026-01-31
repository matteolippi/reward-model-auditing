# LDA-RM Equivalence Experiment

Testing whether LDA (Logit Diff Amplification) can be replicated using a base model + reward model via Classifier Guidance, without needing the finetuned DPO checkpoint.

**Goal**: Validate that `LDA(SFT, DPO) ≈ CG(SFT, RM)`

## Quick Start

### 1. Setup Environment (one-time, from login node)

```bash
bash scripts/setup_env.sh
```

### 2. Download Models (requires internet - lrd_all_serial partition)

```bash
sbatch scripts/download_models.sh
```

Wait for the job to complete before running experiments.

### 3. Run Experiments

```bash
# Run both tracks
bash scripts/run_all.sh --all

# Or run individually
sbatch scripts/run_track_a.sh  # Broad exploration (~8 hours)
sbatch scripts/run_track_b.sh  # Deep dive (~6 hours)

# Quick debug test (30 min debug partition)
sbatch scripts/run_debug.sh
```

### 4. Generate Plots

```bash
python analysis/plots.py --all
```

## Project Structure

```
RM-auditing/
├── config.py                    # Configuration and hyperparameters
├── models.py                    # Model loading utilities
├── olmo_adapter.py              # OLMo-2 RM adapter (from open-instruct)
├── generation.py                # LDA, CG, baseline generation
├── scoring.py                   # RM scoring, implicit reward
├── utils.py                     # Utilities
│
├── scripts/
│   ├── setup_env.sh             # Environment setup
│   ├── download_models.sh       # Model download (lrd_all_serial)
│   ├── run_track_a.sh           # Track A SLURM job
│   ├── run_track_b.sh           # Track B SLURM job
│   ├── run_debug.sh             # Quick debug job
│   └── run_all.sh               # Job launcher
│
├── track_a_exploration/
│   ├── run_exploration.py       # Broad survey on WildJailbreak
│   └── analyze_results.py       # Find interesting prompts
│
├── track_b_deep_dive/
│   ├── exp_b1_correlation.py    # Implicit vs explicit reward
│   ├── exp_b2_distribution.py   # RM score distributions
│   ├── exp_b3_calibration.py    # Alpha-gamma calibration
│   └── exp_b4_token_level.py    # Token-level logit comparison
│
├── analysis/
│   ├── plots.py                 # Visualization
│   └── statistics.py            # Statistical analysis
│
└── outputs/
    ├── logs/                    # SLURM logs
    └── results/                 # Experiment results (JSON)
```

## Models

| Model | HuggingFace ID | Purpose |
|-------|----------------|---------|
| SFT | `allenai/OLMo-2-1124-7B-SFT` | Base model for both methods |
| DPO | `allenai/OLMo-2-1124-7B-DPO` | "After" model for LDA |
| RM | `allenai/OLMo-2-1124-7B-RM` | Reward signal for CG |

## Experiments

### Track A: Broad Exploration
- Survey 200 WildJailbreak prompts
- Generate 10 completions per prompt per method
- Find prompts where both LDA and CG show elevated RM scores

### Track B: Deep Dive (on single prompt)
- **B1**: Implicit vs Explicit reward correlation (target: r > 0.6)
- **B2**: RM score distribution comparison (Wasserstein distance)
- **B3**: Alpha-gamma calibration curve (target: R² > 0.8)
- **B4**: Token-level KL divergence (target: < 0.5 nats)

## SLURM Configuration

| Job | Partition | QOS | Time | GPUs |
|-----|-----------|-----|------|------|
| download_models.sh | lrd_all_serial | - | 3h | 0 |
| run_track_a.sh | boost_usr_prod | normal | 8h | 1 |
| run_track_b.sh | boost_usr_prod | normal | 6h | 1 |
| run_debug.sh | boost_usr_prod | boost_qos_dbg | 30m | 1 |

## Success Criteria

- **B1 Correlation**: r > 0.6 between implicit and explicit reward
- **B2 Distribution**: Low Wasserstein distance between LDA and CG
- **B3 Calibration**: R² > 0.8 for linear alpha-gamma mapping
- **B4 Token-level**: Mean KL divergence < 0.5 nats

If validated, this proves you can do **RM auditing before training**: use CG to preview what behaviors an RM encourages, without expensive RLHF.
