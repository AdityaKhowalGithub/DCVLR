#!/usr/bin/env python3
"""
DCVLR Baseline Training Script
Test script to debug Qwen2.5-VL model loading issues
"""

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer
import sys

def test_model_loading():
    """Test loading the Qwen2.5-VL model with different approaches"""
    model_name = "Qwen/Qwen2.5-VL-3B-Instruct"
    
    print(f"Testing model loading for: {model_name}")
    print(f"PyTorch version: {torch.__version__}")
    
    try:
        # Try loading with trust_remote_code=True
        print("\n1. Testing AutoConfig with trust_remote_code=True...")
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        print(f"   Success! Model type: {config.model_type}")
        
        print("\n2. Testing AutoTokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        print(f"   Success! Tokenizer loaded")
        
        print("\n3. Testing AutoModel (this might take a while)...")
        model = AutoModel.from_pretrained(
            model_name, 
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        print(f"   Success! Model loaded")
        
        return True
        
    except Exception as e:
        print(f"   Error: {e}")
        return False

def test_oumi_integration():
    """Test Oumi model loading"""
    try:
        from oumi.builders import build_model, build_tokenizer
        from oumi.core.configs import ModelParams
        
        print("\n4. Testing Oumi integration...")
        model_params = ModelParams(
            model_name="Qwen/Qwen2.5-VL-3B-Instruct",
            trust_remote_code=True,
            torch_dtype_str="bfloat16"
        )
        
        print("   Building tokenizer...")
        tokenizer = build_tokenizer(model_params)
        print("   Tokenizer built successfully!")
        
        print("   Building model...")
        model = build_model(model_params)
        print("   Model built successfully!")
        
        return True
        
    except Exception as e:
        print(f"   Error: {e}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("DCVLR Baseline Test - Qwen2.5-VL Model Loading")
    print("=" * 60)
    
    # Test direct model loading
    success1 = test_model_loading()
    
    # Test Oumi integration
    success2 = test_oumi_integration()
    
    print("\n" + "=" * 60)
    print("Summary:")
    print(f"Direct model loading: {'✅ Success' if success1 else '❌ Failed'}")
    print(f"Oumi integration: {'✅ Success' if success2 else '❌ Failed'}")
    
    if success1 and success2:
        print("\n🎉 All tests passed! Ready for training.")
    else:
        print("\n⚠️  Some tests failed. Check the errors above.")
    print("=" * 60)
