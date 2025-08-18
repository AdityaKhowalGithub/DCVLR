#!/usr/bin/env python3
"""
Estimate training cost based on wall time and GPU hourly rate.
Usage: python scripts/estimate_cost.py <wall_time_minutes> [usd_per_hour]
"""

import sys
import os
import json

def estimate_cost(wall_time_min: float, usd_per_hour: float = None) -> dict:
    """Calculate GPU cost estimate."""
    if usd_per_hour is None:
        # Get rate from environment variable or use default
        usd_per_hour = float(os.environ.get('GPU_USD_PER_HOUR', '1.25'))
    
    gpu_hours = wall_time_min / 60.0
    usd_estimate = gpu_hours * usd_per_hour
    
    return {
        "gpu_hours": round(gpu_hours, 4),
        "usd_estimate": round(usd_estimate, 2),
        "usd_per_hour": usd_per_hour,
        "wall_time_min": wall_time_min
    }

def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/estimate_cost.py <wall_time_minutes> [usd_per_hour]", file=sys.stderr)
        sys.exit(1)
    
    try:
        wall_time_min = float(sys.argv[1])
        usd_per_hour = float(sys.argv[2]) if len(sys.argv) > 2 else None
    except ValueError:
        print("Error: Arguments must be numeric", file=sys.stderr)
        sys.exit(1)
    
    result = estimate_cost(wall_time_min, usd_per_hour)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
