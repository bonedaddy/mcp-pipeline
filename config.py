"""
Configuration for the MCP Pipeline Server.

Edit this file to configure your downstream MCP servers.
"""

# Planner configuration for auto_pipeline
# This is the server/model used to automatically construct pipelines
PLANNER_SERVER = "ollama"  # Must match a key in SERVERS
PLANNER_MODEL = "llama3.1:8b"  # Model to use for planning

# Downstream server configurations
# Each entry maps a server name to its connection config

SERVERS = {
    # Example: Python script server (stdio transport)
    # "rag": "path/to/rag_server.py",
    "rag": {
        "command": "/home/solidity/.local/bin/uv",
        "args": [
            "run",
            "--project",
            "/home/solidity/code/ollama-mcp",
            "/home/solidity/code/ollama-mcp/rag.py",
        ],
        "env": {"VECTOR_DB_PATH": "/home/solidity/Documents/pipELINE-vector.db"},
    },
    "ollama": {
        "command": "/home/solidity/code/ollama-mcp/.venv/bin/python",
        "args": ["/home/solidity/code/ollama-mcp/server.py"],
    },
    # Example: Command-based server
    # "ollama": {
    #     "command": "python",
    #     "args": ["-m", "ollama_mcp_server"]
    # },
    # Example: HTTP server
    # "weather": "https://weather-api.example.com/mcp",
    # Example: NPX package
    # "filesystem": {
    #     "command": "npx",
    #     "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
    # },
}


def get_server_config():
    """Return the server configuration."""
    return SERVERS


def get_planner_config():
    """Return the planner configuration."""
    return {"server": PLANNER_SERVER, "model": PLANNER_MODEL}
