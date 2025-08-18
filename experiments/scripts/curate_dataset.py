#!/usr/bin/env python3
"""
DCVLR Data Curation Pipeline
Transforms and filters LLaVA-CoT-100k and multimodal-open-r1-8k-verified
to create a high-leverage 3k training mix for visual reasoning ablations.
"""

import os
import json
import re
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import argparse
from collections import defaultdict

import pandas as pd
import numpy as np
from datasets import load_dataset, Dataset
from PIL import Image
import imagehash
from tqdm import tqdm


class DataCurator:
    def __init__(self, output_dir: str = "experiments/data", max_samples: int = 3000):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.max_samples = max_samples
        
        # Filtering thresholds
        self.min_rationale_tokens = 30
        self.max_sequence_length = 4096
        
        # Balance parameters
        self.openr1_ratio = 0.5  # 50% from OpenR1, 50% from LLaVA-CoT
        
        # Deduplication storage
        self.image_hashes = set()
        self.text_hashes = set()
        
    def extract_rationale_from_llava_cot(self, conversation: List[Dict]) -> Optional[Dict]:
        """
        Extract structured prompt/response from LLaVA-CoT conversation format.
        
        Expected format: 
        [{"from": "human", "value": "instruction"}, 
         {"from": "gpt", "value": "reasoning + answer"}]
        """
        if len(conversation) < 2:
            return None
            
        human_turn = None
        gpt_turn = None
        
        for turn in conversation:
            if turn.get("from") == "human":
                human_turn = turn.get("value", "")
            elif turn.get("from") == "gpt":
                gpt_turn = turn.get("value", "")
                
        if not human_turn or not gpt_turn:
            return None
            
        # Extract the final user instruction (should require image)
        prompt = human_turn.strip()
        
        # Structure the response to preserve reasoning
        response = gpt_turn.strip()
        
        # Check if response has reasoning structure already
        if "reasoning:" in response.lower() or "answer:" in response.lower():
            # Already structured
            final_response = response
        else:
            # Try to split into reasoning and answer components
            # Look for common patterns like "Let me analyze", "First", "Finally"
            lines = response.split('\n')
            if len(lines) > 1:
                # Assume last line/paragraph is the answer
                reasoning_lines = lines[:-1]
                answer_line = lines[-1]
                final_response = f"Reasoning:\n{chr(10).join(reasoning_lines).strip()}\n\nAnswer:\n{answer_line.strip()}"
            else:
                # Single line response - treat as answer only
                final_response = f"Answer:\n{response}"
        
        return {
            "prompt": prompt,
            "response": final_response
        }
    
    def is_image_dependent(self, prompt: str, response: str) -> bool:
        """
        Filter out samples that don't require visual understanding.
        """
        # Text-only indicators (negative signals)
        text_only_patterns = [
            r"as an ai",
            r"i cannot see", 
            r"without seeing the image",
            r"i'm not able to view",
            r"text only",
            r"mathematical calculation",
            r"based on the text provided"
        ]
        
        combined_text = (prompt + " " + response).lower()
        
        # If it contains text-only patterns, likely not image-dependent
        for pattern in text_only_patterns:
            if re.search(pattern, combined_text):
                return False
        
        # Visual indicators (positive signals)
        visual_patterns = [
            r"in the image",
            r"in this picture",
            r"in the photo",
            r"what do you see",
            r"describe.*image",
            r"visible in",
            r"shown in the",
            r"diagram shows",
            r"chart shows",
            r"graph",
            r"plot",
            r"figure"
        ]
        
        # Must have at least one visual indicator
        visual_score = sum(1 for pattern in visual_patterns if re.search(pattern, combined_text))
        
        return visual_score > 0
    
    def has_sufficient_rationale(self, response: str) -> bool:
        """
        Check if response has enough reasoning content.
        """
        # Extract reasoning section if structured
        reasoning_match = re.search(r"reasoning:\s*(.*?)(?=\n\s*answer:|$)", response, re.IGNORECASE | re.DOTALL)
        
        if reasoning_match:
            reasoning_text = reasoning_match.group(1).strip()
            token_count = len(reasoning_text.split())
            return token_count >= self.min_rationale_tokens
        
        # If not structured, check total response length
        total_tokens = len(response.split())
        return total_tokens >= self.min_rationale_tokens
    
    def compute_image_hash(self, image) -> str:
        """Compute perceptual hash for image deduplication."""
        if isinstance(image, str):
            # If it's a path or URL, we can't easily load it here
            # Use a placeholder hash based on the string
            return hashlib.md5(image.encode()).hexdigest()
        
        try:
            if hasattr(image, 'convert'):
                # PIL Image
                hash_val = str(imagehash.phash(image.convert('RGB')))
                return hash_val
            else:
                # Unknown format, use string representation
                return hashlib.md5(str(image).encode()).hexdigest()
        except Exception:
            return hashlib.md5(str(image).encode()).hexdigest()
    
    def compute_text_hash(self, text: str) -> str:
        """Compute hash for text deduplication."""
        # Normalize text: lowercase, remove extra whitespace
        normalized = re.sub(r'\s+', ' ', text.lower().strip())
        return hashlib.md5(normalized.encode()).hexdigest()
    
    def is_duplicate(self, image, text: str) -> bool:
        """Check if this sample is a duplicate."""
        img_hash = self.compute_image_hash(image)
        txt_hash = self.compute_text_hash(text)
        
        if img_hash in self.image_hashes or txt_hash in self.text_hashes:
            return True
        
        self.image_hashes.add(img_hash)
        self.text_hashes.add(txt_hash)
        return False
    
    def categorize_reasoning_type(self, prompt: str, response: str) -> str:
        """
        Categorize the type of visual reasoning required.
        """
        combined = (prompt + " " + response).lower()
        
        # Spatial/grounding
        if any(word in combined for word in ["location", "position", "where", "spatial", "left", "right", "above", "below"]):
            return "spatial"
        
        # Temporal/causal
        if any(word in combined for word in ["sequence", "order", "first", "then", "next", "cause", "effect", "before", "after"]):
            return "temporal"
        
        # Visual math/diagrams
        if any(word in combined for word in ["chart", "graph", "plot", "diagram", "equation", "formula", "calculate", "number"]):
            return "visual_math"
        
        # General visual understanding
        return "visual_general"
    
    def process_openr1_dataset(self) -> List[Dict]:
        """Process multimodal-open-r1-8k-verified dataset."""
        print("Loading multimodal-open-r1-8k-verified dataset...")
        
        try:
            dataset = load_dataset("lmms-lab/multimodal-open-r1-8k-verified", split="train")
        except Exception as e:
            print(f"Error loading OpenR1 dataset: {e}")
            return []
        
        processed_samples = []
        
        for sample in tqdm(dataset, desc="Processing OpenR1"):
            try:
                # Extract fields
                image = sample.get("image")
                prompt = sample.get("problem", "")
                response = sample.get("solution", "")
                
                if not all([image, prompt, response]):
                    continue
                
                # Apply filters
                if not self.is_image_dependent(prompt, response):
                    continue
                
                if not self.has_sufficient_rationale(response):
                    continue
                
                # Check for duplicates
                combined_text = prompt + " " + response
                if self.is_duplicate(image, combined_text):
                    continue
                
                # Length check
                if len(combined_text.split()) > self.max_sequence_length:
                    continue
                
                reasoning_type = self.categorize_reasoning_type(prompt, response)
                
                processed_samples.append({
                    "image": image,
                    "prompt": prompt,
                    "response": response,
                    "source": "openr1",
                    "reasoning_type": reasoning_type
                })
                
            except Exception as e:
                print(f"Error processing OpenR1 sample: {e}")
                continue
        
        print(f"OpenR1: {len(processed_samples)} samples after filtering")
        return processed_samples
    
    def process_llava_cot_dataset(self) -> List[Dict]:
        """Process LLaVA-CoT-100k dataset."""
        print("Loading LLaVA-CoT-100k dataset...")
        
        try:
            dataset = load_dataset("Xkev/LLaVA-CoT-100k", split="train")
        except Exception as e:
            print(f"Error loading LLaVA-CoT dataset: {e}")
            return []
        
        processed_samples = []
        
        for sample in tqdm(dataset, desc="Processing LLaVA-CoT"):
            try:
                # Extract conversation
                conversations = sample.get("conversations", [])
                image = sample.get("image")
                
                if not conversations or not image:
                    continue
                
                # Transform conversation to prompt/response
                extracted = self.extract_rationale_from_llava_cot(conversations)
                if not extracted:
                    continue
                
                prompt = extracted["prompt"]
                response = extracted["response"]
                
                # Apply filters
                if not self.is_image_dependent(prompt, response):
                    continue
                
                if not self.has_sufficient_rationale(response):
                    continue
                
                # Check for duplicates
                combined_text = prompt + " " + response
                if self.is_duplicate(image, combined_text):
                    continue
                
                # Length check
                if len(combined_text.split()) > self.max_sequence_length:
                    continue
                
                reasoning_type = self.categorize_reasoning_type(prompt, response)
                
                processed_samples.append({
                    "image": image,
                    "prompt": prompt,
                    "response": response,
                    "source": "llava_cot",
                    "reasoning_type": reasoning_type
                })
                
            except Exception as e:
                print(f"Error processing LLaVA-CoT sample: {e}")
                continue
        
        print(f"LLaVA-CoT: {len(processed_samples)} samples after filtering")
        return processed_samples
    
    def balance_dataset(self, openr1_samples: List[Dict], llava_cot_samples: List[Dict]) -> List[Dict]:
        """
        Create balanced dataset with target composition.
        """
        target_openr1 = int(self.max_samples * self.openr1_ratio)
        target_llava_cot = self.max_samples - target_openr1
        
        print(f"Target composition: {target_openr1} OpenR1 + {target_llava_cot} LLaVA-CoT")
        
        # Balance by reasoning type within each source
        def balance_by_reasoning_type(samples: List[Dict], target_count: int) -> List[Dict]:
            # Group by reasoning type
            by_type = defaultdict(list)
            for sample in samples:
                by_type[sample["reasoning_type"]].append(sample)
            
            # Calculate samples per type
            types = list(by_type.keys())
            samples_per_type = target_count // len(types)
            remainder = target_count % len(types)
            
            balanced = []
            for i, reasoning_type in enumerate(types):
                type_samples = by_type[reasoning_type]
                
                # Add extra sample to first few types for remainder
                type_target = samples_per_type + (1 if i < remainder else 0)
                type_target = min(type_target, len(type_samples))
                
                # Randomly sample
                if len(type_samples) > type_target:
                    np.random.shuffle(type_samples)
                    selected = type_samples[:type_target]
                else:
                    selected = type_samples
                
                balanced.extend(selected)
                print(f"  {reasoning_type}: {len(selected)} samples")
            
            return balanced
        
        # Balance each source
        print("Balancing OpenR1 samples:")
        balanced_openr1 = balance_by_reasoning_type(openr1_samples, target_openr1)
        
        print("Balancing LLaVA-CoT samples:")
        balanced_llava_cot = balance_by_reasoning_type(llava_cot_samples, target_llava_cot)
        
        # Combine and shuffle
        final_dataset = balanced_openr1 + balanced_llava_cot
        np.random.shuffle(final_dataset)
        
        print(f"Final dataset size: {len(final_dataset)} samples")
        return final_dataset
    
    def save_dataset(self, samples: List[Dict], filename: str):
        """Save processed dataset to parquet format."""
        output_path = self.output_dir / filename
        
        # Convert to DataFrame
        df = pd.DataFrame(samples)
        
        # Save as parquet
        df.to_parquet(output_path, index=False)
        print(f"Saved {len(samples)} samples to {output_path}")
        
        # Save metadata
        metadata = {
            "total_samples": len(samples),
            "sources": df["source"].value_counts().to_dict(),
            "reasoning_types": df["reasoning_type"].value_counts().to_dict(),
            "curation_config": {
                "max_samples": self.max_samples,
                "min_rationale_tokens": self.min_rationale_tokens,
                "openr1_ratio": self.openr1_ratio
            }
        }
        
        metadata_path = self.output_dir / f"{filename.replace('.parquet', '_metadata.json')}"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Saved metadata to {metadata_path}")
        return output_path
    
    def create_no_rationale_version(self, samples: List[Dict]) -> List[Dict]:
        """Create answer-only version for ablation study."""
        no_rationale_samples = []
        
        for sample in samples:
            response = sample["response"]
            
            # Extract just the answer part
            answer_match = re.search(r"answer:\s*(.*?)$", response, re.IGNORECASE | re.DOTALL)
            
            if answer_match:
                answer_only = answer_match.group(1).strip()
            else:
                # If no clear answer section, use full response
                answer_only = response
            
            # Create new sample with answer-only response
            no_rationale_sample = sample.copy()
            no_rationale_sample["response"] = answer_only
            no_rationale_samples.append(no_rationale_sample)
        
        return no_rationale_samples
    
    def run_curation(self):
        """Run the complete curation pipeline."""
        print("=== DCVLR Data Curation Pipeline ===")
        print(f"Target dataset size: {self.max_samples} samples")
        print(f"Output directory: {self.output_dir}")
        
        # Set random seed for reproducibility
        np.random.seed(42)
        
        # Process both datasets
        openr1_samples = self.process_openr1_dataset()
        llava_cot_samples = self.process_llava_cot_dataset()
        
        if not openr1_samples and not llava_cot_samples:
            print("ERROR: No samples processed from either dataset!")
            return
        
        # Create balanced mix
        balanced_samples = self.balance_dataset(openr1_samples, llava_cot_samples)
        
        # Save main dataset
        main_path = self.save_dataset(balanced_samples, "curated_mix_3k.parquet")
        
        # Create and save no-rationale version for ablation
        no_rationale_samples = self.create_no_rationale_version(balanced_samples)
        no_rationale_path = self.save_dataset(no_rationale_samples, "curated_mix_3k_no_rationale.parquet")
        
        # Save OpenR1-only baseline
        if openr1_samples:
            openr1_baseline = openr1_samples[:min(1500, len(openr1_samples))]  # 1.5k baseline
            baseline_path = self.save_dataset(openr1_baseline, "openr1_baseline_1.5k.parquet")
        
        print("\n=== Curation Complete ===")
        print(f"Main dataset: {main_path}")
        print(f"No-rationale ablation: {no_rationale_path}")
        if openr1_samples:
            print(f"OpenR1 baseline: {baseline_path}")


def main():
    parser = argparse.ArgumentParser(description="DCVLR Data Curation Pipeline")
    parser.add_argument("--max_samples", type=int, default=3000, 
                        help="Maximum number of samples in final dataset")
    parser.add_argument("--output_dir", type=str, default="experiments/data",
                        help="Output directory for processed datasets")
    parser.add_argument("--min_rationale_tokens", type=int, default=30,
                        help="Minimum tokens in rationale section")
    
    args = parser.parse_args()
    
    curator = DataCurator(
        output_dir=args.output_dir,
        max_samples=args.max_samples
    )
    curator.min_rationale_tokens = args.min_rationale_tokens
    
    curator.run_curation()


if __name__ == "__main__":
    main()
