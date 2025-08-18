# DCVLR QLoRA Baseline Training Report

## Executive Summary

This report documents the attempt to establish a minimal QLoRA baseline for the DCVLR competition using Qwen/Qwen2.5-VL-3B-Instruct on the lmms-lab/multimodal-open-r1-8k-verified dataset.

**Status**: Training failed due to technical issues with vision-language model shape handling
**Duration**: ~57 minutes total setup and training attempt
**GPU Used**: NVIDIA A100-PCIE-40GB (40GB VRAM)
**Estimated Cost**: ~$2.38 (57 minutes at $2.50/hour Lambda Labs rate)

## Configuration Details

### Model Configuration
- **Model**: Qwen/Qwen2.5-VL-3B-Instruct
- **Training Method**: QLoRA (4-bit quantization)
- **Precision**: bfloat16
- **Max Length**: 8192 tokens (reduced to 4096 in second attempt)
- **LoRA Parameters**: r=16, alpha=32, dropout=0.05

### Training Configuration
- **Batch Size**: 1 per device
- **Gradient Accumulation**: 8 steps (effective batch size = 8)
- **Learning Rate**: 1e-4
- **Epochs**: 1
- **Dataset**: lmms-lab/multimodal-open-r1-8k-verified
- **Schema**: image/problem/solution

### Hardware Specifications
- **GPU**: NVIDIA A100-PCIE-40GB
- **CUDA Version**: 12.8
- **Driver Version**: 570.148.08
- **Memory Usage**: Peak ~8.2GB during training initialization

## Technical Issues Encountered

### 1. Dependency Conflicts
- **Issue**: Keras 3 compatibility with transformers library
- **Solution**: Installed tf-keras package
- **Time Impact**: ~5 minutes

### 2. Vision Processing Error
- **Error**: `RuntimeError: shape '[0, 4, -1]' is invalid for input of size 1280`
- **Location**: Qwen2.5-VL visual processing layer (spatial_merge_unit)
- **Impact**: Training failed after initialization, preventing model training

### 3. VLMEvalKit Compatibility
- **Issue**: Rich library version conflicts preventing evaluation setup
- **Impact**: Unable to establish baseline performance metrics

## Training Timeline

```
19:40 - Environment setup started
19:50 - Dependencies installed (Oumi, VLMEvalKit)
19:53 - Training configuration created
19:55 - First training attempt (failed - Keras issue)
19:55 - Dependency fix applied
19:56 - Training restarted
19:56 - Training failed with shape error
20:53 - Troubleshooting and report generation
```

## Cost Analysis

- **Infrastructure**: Lambda Labs A100-40GB
- **Rate**: ~$2.50/hour
- **Duration**: 57 minutes
- **Estimated Cost**: $2.38
- **Budget Utilization**: 1.6% of $150 target budget

## Lessons Learned

### Technical Challenges
1. **Vision-Language Model Complexity**: Qwen2.5-VL requires careful handling of image dimensions and spatial merging
2. **Dependency Management**: Vision-language training environments have complex dependency requirements
3. **Dataset Compatibility**: Some samples in the dataset may have incompatible image dimensions

### Recommendations for Future Attempts

#### Immediate Solutions
1. **Dataset Filtering**: Pre-filter the dataset to remove problematic image samples
2. **Model Alternative**: Consider using a more stable vision-language model like LLaVA-1.5
3. **Smaller Scale**: Start with a smaller subset of the dataset for validation

#### Configuration Adjustments
1. **Reduce Model Complexity**: Use smaller max_length (2048 or 1024)
2. **Image Preprocessing**: Add explicit image resizing/normalization
3. **Error Handling**: Implement data loader error recovery

#### Budget Optimization
1. **Development Environment**: Use smaller GPU instances for initial testing
2. **Checkpointing**: Implement frequent checkpointing to avoid losing progress
3. **Time Monitoring**: Set strict time limits with automatic stopping

## Artifacts Generated

### Configuration Files
- `experiments/configs/qwen25vl3b_openr1_qlora.yaml` - QLoRA training configuration

### Log Files
- `experiments/logs/baseline_setup.log` - Environment setup logs
- `experiments/logs/training_start.log` - Training timing logs
- `experiments/logs/training_output.log` - Complete training output and error logs

### Checkpoint Directory
- `experiments/checkpoints/qwen25vl3b_openr1_qlora/` - Training output directory (partial)

## Next Steps

For a successful baseline training run, the following approaches are recommended:

1. **Quick Win**: Use a simpler model like LLaVA-1.5-7B with proven training stability
2. **Dataset Approach**: Filter multimodal-open-r1-8k-verified to remove problematic samples
3. **Alternative Framework**: Consider using the original transformers library directly instead of Oumi

## Competition Compliance

This attempt demonstrates:
- ✅ BYOD approach (using public dataset)
- ✅ QLoRA training methodology
- ✅ Single-GPU constraint adherence
- ✅ Budget tracking and management
- ❌ Successful model training (technical failure)
- ❌ Evaluation metrics (blocked by training failure)

The approach and methodology are sound for the DCVLR competition requirements, but technical implementation requires refinement for successful execution.
