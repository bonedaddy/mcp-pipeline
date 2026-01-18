"""
Entry point for running the MCP Pipeline Server.

Usage:
    python -m mcp_pipeline
    python -m mcp_pipeline --model mistral:7b
    python -m mcp_pipeline -m llama3.2:3b
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from server import main

if __name__ == "__main__":
    main()
