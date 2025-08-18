# DCVLR: Data Curation for Vision-Language Reasoning

<div align="center">
  <img src="https://dcvlr-neurips.github.io/static/images/dcvlr-logo.png" alt="DCVLR Logo" width="300">
</div>

[![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-blue.svg)](https://neurips.cc/Conferences/2025)
[![Competition](https://img.shields.io/badge/Competition-Open-green.svg)](https://dcvlr-neurips.github.io/)

This repository is dedicated to participating in the **[DCVLR (Data Curation for Vision-Language Reasoning) NeurIPS 2025 competition](https://dcvlr-neurips.github.io/)**. The competition focuses on curating high-quality instruction-tuning datasets (≤10K examples) to enhance vision-language reasoning capabilities in models through strategic data curation rather than manual annotation.

## Competition Overview

**DCVLR** is the first open-data, open-models, open-source competition for data curation in vision-language reasoning. Key highlights:

- **Goal**: Curate up to 10K high-quality instruction-tuning examples using synthetic generation, smart filtering, or novel approaches
- **Rules**: BYOD (Bring Your Own Data), no manual annotation allowed, reproducible scalable methods required
- **Evaluation**: Models trained on curated datasets evaluated across diverse reasoning benchmarks
- **Timeline**: Team signup (July 2025), Submission portal (Aug 2025), Deadline (Oct 2025), Results (Nov 2025)
- **Prizes**: $6K total prize pool, podium presentations at NeurIPS, co-authorship opportunities

**Submission Format**:
- Parquet file with fields: `image` (binary), `prompt` (str), `response` (str)  
- Technical report (≤4 pages) documenting curation methodology
- Open-source code repository

## Quickstart

### 1. Install Dependencies

```bash
# Install Oumi training framework
uv pip install "oumi[gpu]"

# Install VLMEvalKit for evaluation
pip install vlmevalkit
```

### 2. Data Curation & Ablation Training

**ITERATION 1 APPROACH**: Create high-leverage training mix (≤3k samples) for efficient ablations

```bash
# Set up data curation pipeline
mkdir -p experiments/scripts experiments/data

# Create curated dataset mixing two sources:
# (A) lmms-lab/multimodal-open-r1-8k-verified  
# (B) Xkev/LLaVA-CoT-100k (converted to reasoning format)
python experiments/scripts/curate_dataset.py

# Run short ablation experiments (≤2h each):
# 1. Baseline: OpenR1 only
# 2. Mixed: OpenR1 + LLaVA-CoT (reasoning format)
# 3. No-rationale: Mixed but answer-only
oumi train -c experiments/configs/ablation_baseline.yaml
oumi train -c experiments/configs/ablation_mixed.yaml  
oumi train -c experiments/configs/ablation_no_rationale.yaml
```

**Curation Strategy**:
- **Quality Filters**: Remove non-image-dependent samples, deduplicate with pHash/MinHash
- **Reasoning Focus**: Keep responses with ≥30 tokens of rationale for step-by-step learning
- **Balance**: ~50/50 split between sources, balanced across reasoning types (spatial, temporal, visual-math)
- **Format**: Parquet with `image/prompt/response` columns, reasoning preserved as "Reasoning:\n...\nAnswer:\n..."

### 3. Evaluate on VMCBench Development Slice

```bash
# Set up VLMEvalKit evaluation
export MODEL_NAME="path/to/your/trained/model"
export WORK_DIR="experiments/logs/evaluation"
mkdir -p "$WORK_DIR"

# Run evaluation on sample benchmarks
python -m vlmevalkit.run \
    --data VMCBench_DEV \
    --model $MODEL_NAME \
    --work-dir $WORK_DIR \
    --verbose
```

## Budget & Instance Guidance

**Recommended Setup**:
- **Hardware**: Single-GPU instances with 24–80GB VRAM (e.g., RTX A6000, A100-40GB/80GB)
- **Budget Target**: <$150 total spend
- **Cost Examples**:
  - Lambda Labs A100-40GB: ~$2.50/hr → 60 hours usage = $150
  - Lambda Labs RTX A6000: ~$1.50/hr → 100 hours usage = $150

**Optimization Tips**:
- Use mixed precision (bf16/fp16) and QLoRA with r=16
- Set batch_size=1 with gradient accumulation (4-16 steps)
- Prefer PEFT adapters over full model merges to save storage
- Monitor training/eval time and adjust epochs accordingly

**Lambda Labs Resources**: [Pricing](https://lambda.ai/pricing) | [GPU Cloud](https://lambda.ai/service/gpu-cloud)

## Repository Structure

```
DCVLR/
├── experiments/
│   ├── configs/          # Training YAML configurations
│   ├── logs/            # Training and evaluation logs  
│   └── checkpoints/     # Model adapters (PEFT only)
├── DCVLR/
│   ├── configs/         # Baseline configurations
│   └── starterKit/      # Official starter kit resources
└── README.md           # This file
```

## Submission Packing

### 1. Export Curated Dataset to Parquet

```python
import pandas as pd
import pyarrow.parquet as pq

# Convert your curated dataset to required format
submission_data = []
for example in your_curated_dataset:
    submission_data.append({
        'image': example['image_bytes'],  # Binary image data
        'prompt': example['question'],    # Input prompt/question
        'response': example['answer']     # Expected model response
    })

# Export to Parquet
df = pd.DataFrame(submission_data)
df.to_parquet('submission/dataset.parquet', index=False)
```

### 2. Write Technical Report (≤4 pages)

Include in `submission/technical_report.pdf`:
- Data curation methodology and selection criteria
- Conversation generation approach (if applicable)
- Computational resources and scalability analysis
- Ablation studies and performance insights
- References and acknowledgments

### 3. Package and Submit

```bash
# Create submission directory
mkdir -p submission/
# Add dataset.parquet and technical_report.pdf
# Compress for upload
zip -r dcvlr_submission.zip submission/
```

## Base Datasets to Explore

1. **[lmms-lab/multimodal-open-r1-8k-verified](https://huggingface.co/datasets/lmms-lab/multimodal-open-r1-8k-verified)**
   - Schema: `image`, `problem`, `solution`
   - 8K verified reasoning examples
   - Mathematical and visual reasoning tasks

2. **[Xkev/LLaVA-CoT-100k](https://huggingface.co/datasets/Xkev/LLaVA-CoT-100k)**
   - Schema: JSON conversations with rationale fields
   - 100K chain-of-thought examples
   - Multi-turn visual conversations

## Key Resources

### Competition & Documentation
- **DCVLR Website**: https://dcvlr-neurips.github.io/
- **Competition Announcements**: https://www.oumi.ai/blog/posts/announcing-dcvlr
- **DCVLR Baselines**: https://oumi.ai/blog/posts/dcvlr-baselines

### Oumi Training Framework
- **Training Guide**: https://oumi.ai/docs/en/latest/user_guides/train/train.html
- **Configuration**: https://oumi.ai/docs/en/latest/user_guides/train/configuration.html
- **Training Methods**: https://oumi.ai/docs/en/latest/user_guides/train/training_methods.html
- **VL SFT Collators**: https://oumi.ai/docs/en/latest/api/oumi.core.collators.html
- **Quickstart**: https://oumi.ai/docs/en/latest/get_started/quickstart.html

### VLMEvalKit Evaluation
- **Documentation**: https://vlmevalkit.readthedocs.io/
- **GitHub Repository**: https://github.com/open-compass/VLMEvalKit

### Models & Datasets
- **Qwen2.5-VL-3B-Instruct**: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
- **Multimodal Open R1**: https://huggingface.co/datasets/lmms-lab/multimodal-open-r1-8k-verified
- **LLaVA-CoT-100k**: https://huggingface.co/datasets/Xkev/LLaVA-CoT-100k

## Getting Started

1. **Explore the starter kit**: `DCVLR/starterKit/dcvlr/`
2. **Review baseline configs**: `DCVLR/configs/`
3. **Set up your first experiment**: Copy a config to `experiments/configs/` and modify
4. **Run a small-scale pilot**: Train for a few steps to verify setup
5. **Scale up**: Increase dataset size and training duration based on budget

## Competition Rules Reminder

- ✅ Use any datasets for curation (BYOD)
- ✅ Leverage external tools/LLMs for synthetic generation
- ✅ Apply smart filtering and novel curation approaches
- ❌ No manual annotation allowed
- ❌ Each individual can join only one team
- ❌ Maximum 3 dataset submissions per team

---

**Good luck with the competition!** 🚀

For questions, refer to the [DCVLR website](https://dcvlr-neurips.github.io/) or explore the linked documentation.
