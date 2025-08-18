#!/usr/bin/env python3
"""
Parse VLMEvalKit evaluation logs to extract performance metrics.
Usage: python scripts/parse_vmceval_log.py <log_file_path>
"""

import sys
import re
import json
from pathlib import Path

def parse_vmceval_log(log_path: str) -> dict:
    """Extract evaluation metrics from VLMEvalKit log file."""
    result = {
        "vmc_dev_acc": None,
        "eval_dataset": "unknown",
        "eval_samples": 0,
        "notes": ""
    }
    
    try:
        with open(log_path, 'r') as f:
            content = f.read()
        
        # Extract accuracy - look for various patterns
        accuracy_patterns = [
            r'accuracy[=:]\s*([0-9.]+)',
            r'acc[=:]\s*([0-9.]+)',
            r'score[=:]\s*([0-9.]+)',
            r'VMCBench.*?([0-9.]+)%',
            r'Performance.*?([0-9.]+)%'
        ]
        
        for pattern in accuracy_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            if matches:
                result["vmc_dev_acc"] = float(matches[-1])
                break
        
        # Extract dataset name
        dataset_patterns = [
            r'dataset[=:]\s*(\w+)',
            r'evaluating.*?on.*?(\w+)',
            r'VMCBench[_\w]*'
        ]
        
        for pattern in dataset_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            if matches:
                result["eval_dataset"] = matches[-1]
                break
        
        # Extract number of samples evaluated
        sample_patterns = [
            r'(\d+)\s*samples',
            r'total[=:]\s*(\d+)',
            r'evaluated.*?(\d+)'
        ]
        
        for pattern in sample_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            if matches:
                result["eval_samples"] = int(matches[-1])
                break
        
        # Extract any error messages or notes
        if "error" in content.lower() or "failed" in content.lower():
            error_lines = [line.strip() for line in content.split('\n') 
                          if 'error' in line.lower() or 'failed' in line.lower()]
            if error_lines:
                result["notes"] = "; ".join(error_lines[:3])  # First 3 error lines
        
    except FileNotFoundError:
        print(f"Error: Log file {log_path} not found", file=sys.stderr)
        result["notes"] = f"Log file not found: {log_path}"
    except Exception as e:
        print(f"Error parsing log file: {e}", file=sys.stderr)
        result["notes"] = f"Parse error: {str(e)}"
    
    return result

def main():
    if len(sys.argv) != 2:
        print("Usage: python scripts/parse_vmceval_log.py <log_file_path>", file=sys.stderr)
        sys.exit(1)
    
    log_path = sys.argv[1]
    result = parse_vmceval_log(log_path)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
