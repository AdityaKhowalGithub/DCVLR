#!/usr/bin/env python3
"""
Calculate SHA256 hash of a file for integrity verification.
Usage: python scripts/hash_file.py <file_path>
"""

import sys
import hashlib
import json
from pathlib import Path

def hash_file(file_path: str) -> str:
    """Calculate SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    try:
        with open(file_path, "rb") as f:
            # Read file in chunks to handle large files
            for chunk in iter(lambda: f.read(4096), b""):
                sha256_hash.update(chunk)
        return sha256_hash.hexdigest()
    except FileNotFoundError:
        print(f"Error: File {file_path} not found", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error reading file {file_path}: {e}", file=sys.stderr)
        sys.exit(1)

def main():
    if len(sys.argv) != 2:
        print("Usage: python scripts/hash_file.py <file_path>", file=sys.stderr)
        sys.exit(1)
    
    file_path = sys.argv[1]
    file_hash = hash_file(file_path)
    
    # Output as JSON for easy parsing
    result = {
        "file_path": file_path,
        "sha256": file_hash
    }
    print(json.dumps(result))

if __name__ == "__main__":
    main()
