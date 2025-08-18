# DCVLR Experiment Metrics System

This directory contains a comprehensive metrics tracking system for DCVLR experiments, linking each training run to specific git commits with detailed performance and cost analysis.

## Overview

The metrics system automatically captures:
- **Training Configuration**: Model, dataset, hyperparameters with integrity hashes
- **Environment Info**: GPU specifications, CUDA version, framework versions
- **Training Results**: Loss progression, tokens seen, wall time, completion status
- **Evaluation Metrics**: Performance on VMCBench_DEV and other benchmarks
- **Cost Analysis**: GPU hours and estimated USD cost with budget tracking

## Directory Structure

```
results/
├── README.md              # This documentation
├── schema.json             # JSON schema for metrics format
├── metrics.jsonl           # Master log (newline-delimited JSON)
└── runs/                   # Individual experiment results
    └── <git_sha>/
        ├── metadata.json   # Experiment metadata
        ├── train.yaml      # Training configuration copy
        ├── train.log       # Complete training logs
        ├── eval.log        # Evaluation logs
        └── metrics.json    # Parsed metrics (single JSON object)
```

## Metrics Schema

Each experiment produces a JSON object conforming to `results/schema.json` with these key sections:

- **Identity**: `commit`, `tag`, `exp_id`, `timestamp_utc`
- **Configuration**: `config_path`, `config_sha256`, `model_name`, `trainer_type`
- **Training Setup**: `peft` (QLoRA config), `dataset`, `precision`, `batch_size`
- **Environment**: `env.gpu_name`, `env.cuda`, `env.oumi` versions
- **Results**: `train.final_loss`, `train.tokens_seen`, `eval.vmc_dev_acc`
- **Cost**: `cost.gpu_hours`, `cost.usd_estimate`, `cost.usd_per_hour`

## Usage

### Running Experiments

Use the main script to run and log experiments:

```bash
# Basic usage
./scripts/run_and_log.sh experiments/configs/qwen25vl3b_openr1_qlora.yaml baseline-openr1-qlora

# With custom timeout
./scripts/run_and_log.sh experiments/configs/ablation_mixed.yaml mixed-reasoning-3k 90
```

The script will:
1. Ensure clean git working tree (auto-commit if needed)
2. Create git tag `exp/<shortsha>-<exp_slug>`
3. Run training with timeout protection
4. Attempt evaluation (with fallback for compatibility issues)
5. Parse logs and generate metrics
6. Add git note with key metrics
7. Stage results for commit

### Budget Control

Set GPU hourly rate for cost estimation:
```bash
export GPU_USD_PER_HOUR=2.50  # Lambda Labs A100-40GB rate
./scripts/run_and_log.sh config.yaml experiment-name
```

### Viewing Results

**Recent experiments:**
```bash
# View last 10 commits with metrics
git log --show-notes --oneline -10

# View specific experiment
cat results/runs/<sha>/metrics.json | jq .
```

**Metrics analysis:**
```bash
# All experiments summary
cat results/metrics.jsonl | jq -r '[.exp_id, .train.final_loss, .eval.vmc_dev_acc, .cost.usd_estimate] | @csv'

# Best performing experiments
cat results/metrics.jsonl | jq -s 'sort_by(.eval.vmc_dev_acc) | reverse | .[0:5]'
```

**Budget tracking:**
```bash
# Total spend
cat results/metrics.jsonl | jq -s 'map(.cost.usd_estimate) | add'

# Cost per experiment
cat results/metrics.jsonl | jq -r '[.exp_id, .cost.usd_estimate] | @csv'
```

## Utility Scripts

Individual utility scripts for custom workflows:

- `scripts/hash_file.py <file>` - Calculate SHA256 hash for config integrity
- `scripts/estimate_cost.py <minutes> [rate]` - Calculate GPU cost estimates
- `scripts/parse_oumi_log.py <log>` - Extract training metrics from Oumi logs  
- `scripts/parse_vmceval_log.py <log>` - Extract evaluation metrics from VLMEvalKit logs

## Integration with Git

The system integrates tightly with git for reproducibility:

- **Tags**: Each experiment gets tagged as `exp/<shortsha>-<slug>`
- **Notes**: Key metrics attached to commits via `git notes`
- **Integrity**: Config files hashed to detect changes
- **History**: Full lineage from code → config → results

View git integration:
```bash
# Show all experiment tags
git tag -l "exp/*"

# Show commit with notes
git show --show-notes <sha>

# Compare two experiments
git diff exp/abc123-baseline..exp/def456-mixed
```

## Troubleshooting

**Training failures**: Check `results/runs/<sha>/train.log` for errors. The system captures partial metrics even for failed runs.

**Evaluation issues**: VLMEvalKit compatibility problems are common. The system logs mock results to maintain workflow continuity.

**Git conflicts**: The system auto-commits uncommitted changes before experiments to ensure reproducibility.

**Budget overruns**: Set `MAX_MINUTES` parameter to hard-stop long-running experiments while preserving partial results.

## Links

- **Oumi Training**: https://oumi.ai/docs/en/latest/user_guides/train/train.html
- **VLMEvalKit**: https://vlmevalkit.readthedocs.io/
- **DCVLR Competition**: https://dcvlr-neurips.github.io/
