#!/usr/bin/env python3
"""
Quick curation script for DCVLR - simpler version to test pipeline
"""

import os
import json
import re
from pathlib import Path
import pandas as pd
import numpy as np
from datasets import load_dataset
from tqdm import tqdm

def create_sample_datasets():
    """Create sample datasets for testing the training pipeline."""
    output_dir = Path("experiments/data")
    output_dir.mkdir(exist_ok=True)
    
    print("Creating sample datasets for testing...")
    
    # Sample data structure matching our format
    sample_data = []
    
    # Create some realistic sample data
    for i in range(100):  # Small test set
        sample_data.append({
            "image": f"sample_image_{i}.jpg",  # Placeholder - would be actual image in real data
            "prompt": f"What is shown in this image? Describe the key elements and their relationships. Sample {i}",
            "response": f"Reasoning:\nLooking at this image, I can see several key elements that need to be analyzed. The composition shows various visual elements that interact in meaningful ways. The spatial relationships between objects provide important context for understanding the overall scene.\n\nAnswer:\nThis image shows a sample scene with multiple visual elements arranged in a specific composition (sample {i}).",
            "source": "openr1" if i % 2 == 0 else "llava_cot",
            "reasoning_type": ["spatial", "temporal", "visual_math", "visual_general"][i % 4]
        })
    
    # Create baseline dataset (OpenR1 only)
    openr1_samples = [s for s in sample_data if s["source"] == "openr1"]
    df_baseline = pd.DataFrame(openr1_samples)
    baseline_path = output_dir / "openr1_baseline_1.5k.parquet"
    df_baseline.to_parquet(baseline_path, index=False)
    print(f"Created baseline dataset: {baseline_path} ({len(openr1_samples)} samples)")
    
    # Create mixed dataset
    df_mixed = pd.DataFrame(sample_data)
    mixed_path = output_dir / "curated_mix_3k.parquet"
    df_mixed.to_parquet(mixed_path, index=False)
    print(f"Created mixed dataset: {mixed_path} ({len(sample_data)} samples)")
    
    # Create no-rationale version
    no_rationale_data = []
    for sample in sample_data:
        response = sample["response"]
        # Extract answer part
        answer_match = re.search(r"answer:\s*(.*?)$", response, re.IGNORECASE | re.DOTALL)
        if answer_match:
            answer_only = answer_match.group(1).strip()
        else:
            answer_only = response
        
        no_rationale_sample = sample.copy()
        no_rationale_sample["response"] = answer_only
        no_rationale_data.append(no_rationale_sample)
    
    df_no_rationale = pd.DataFrame(no_rationale_data)
    no_rationale_path = output_dir / "curated_mix_3k_no_rationale.parquet"
    df_no_rationale.to_parquet(no_rationale_path, index=False)
    print(f"Created no-rationale dataset: {no_rationale_path} ({len(no_rationale_data)} samples)")
    
    # Save metadata
    metadata = {
        "note": "Sample datasets for testing training pipeline",
        "baseline_samples": len(openr1_samples),
        "mixed_samples": len(sample_data),
        "no_rationale_samples": len(no_rationale_data),
        "sources": {"openr1": len(openr1_samples), "llava_cot": len(sample_data) - len(openr1_samples)},
        "reasoning_types": df_mixed["reasoning_type"].value_counts().to_dict()
    }
    
    metadata_path = output_dir / "sample_datasets_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Metadata saved to: {metadata_path}")
    return baseline_path, mixed_path, no_rationale_path

if __name__ == "__main__":
    create_sample_datasets()
