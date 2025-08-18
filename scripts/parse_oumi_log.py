#!/usr/bin/env python3
"""
Parse Oumi training logs to extract training metrics.
Usage: python scripts/parse_oumi_log.py <log_file_path>
"""

import sys
import re
import json
from pathlib import Path

def parse_oumi_log(log_path: str) -> dict:
    """Extract training metrics from Oumi log file."""
    result = {
        "steps": 0,
        "final_loss": None,
        "tokens_seen": 0,
        "wall_time_min": None,
        "status": "unknown"
    }
    
    try:
        with open(log_path, 'r') as f:
            content = f.read()
        
        # Extract training steps
        step_pattern = r'(\d+)%\|.*?\| (\d+)/(\d+)'
        step_matches = re.findall(step_pattern, content)
        if step_matches:
            result["steps"] = int(step_matches[-1][1])  # Last recorded step
        
        # Extract final loss (look for training loss in progress bars)
        loss_pattern = r'train_loss[=:]\s*([0-9.]+)'
        loss_matches = re.findall(loss_pattern, content)
        if loss_matches:
            result["final_loss"] = float(loss_matches[-1])
        
        # Extract tokens seen (if logged)
        token_pattern = r'tokens[_\s]seen[=:]\s*([0-9,]+)'
        token_matches = re.findall(token_pattern, content)
        if token_matches:
            # Remove commas and convert to int
            tokens_str = token_matches[-1].replace(',', '')
            result["tokens_seen"] = int(tokens_str)
        
        # Extract wall time (look for training duration)
        time_patterns = [
            r'Training.*?(\d+\.\d+).*?seconds',
            r'Training.*?(\d+\.\d+).*?minutes',
            r'wall.*?time.*?(\d+\.\d+)',
        ]
        for pattern in time_patterns:
            time_matches = re.findall(pattern, content, re.IGNORECASE)
            if time_matches:
                time_val = float(time_matches[-1])
                # Assume seconds if no unit specified, convert to minutes
                if 'minutes' in pattern:
                    result["wall_time_min"] = time_val
                else:
                    result["wall_time_min"] = time_val / 60.0
                break
        
        # Determine status
        if "Training completed" in content or "Training finished" in content:
            result["status"] = "completed"
        elif "CUDA out of memory" in content or "OutOfMemoryError" in content:
            result["status"] = "failed"
        elif "KeyboardInterrupt" in content or "timeout" in content.lower():
            result["status"] = "stopped"
        elif result["steps"] > 0:
            result["status"] = "completed"  # Assume completed if we have steps
        else:
            result["status"] = "failed"
            
    except FileNotFoundError:
        print(f"Error: Log file {log_path} not found", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error parsing log file: {e}", file=sys.stderr)
        result["status"] = "failed"
    
    return result

def main():
    if len(sys.argv) != 2:
        print("Usage: python scripts/parse_oumi_log.py <log_file_path>", file=sys.stderr)
        sys.exit(1)
    
    log_path = sys.argv[1]
    result = parse_oumi_log(log_path)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
