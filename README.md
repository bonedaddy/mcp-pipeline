# MCP Pipeline Server

An MCP (Model Context Protocol) server that chains multiple downstream MCP servers together, allowing you to create pipelines where the output of one tool becomes the input to another. For example you can get the output of claude to be summarized by llama3.1:8b, and the nahve that summarize persisted into RAG.

Claude canl ater on retrieve this with near equivalent accuacy, ant no extra token quots.

Heavy WIP stil..

Built with [FastMCP](https://gofastmcp.com/).

## Features

- **Pipeline Execution**: Chain multiple MCP tool calls together
- **Auto Pipeline**: Let an LLM automatically construct pipelines from natural language
- **Variable Interpolation**: Use `$prev_output` or `$<step_id>_output` to reference previous results
- **Multiple Transports**: Connect to downstream servers via stdio, HTTP, or in-memory
- **Error Handling**: Configurable stop-on-error behavior
- **Server Discovery**: List downstream servers and their available tools

## Installation

```bash
cd /home/solidity/mcp-pipeline

# Create and activate virtual environment
uv venv
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt
```

Or install as a project:

```bash
cd /home/solidity/mcp-pipeline
uv venv
source .venv/bin/activate
uv pip install -e .
```

## Configuration

Edit `config.py` to configure your downstream MCP servers and planner:

```python
# Planner configuration (for auto_pipeline)
PLANNER_SERVER = "ollama"      # Must match a key in SERVERS
PLANNER_MODEL = "llama3.1:8b"  # Model to use for planning

SERVERS = {
    # Python script (stdio transport)
    "rag": "path/to/rag_server.py",

    # Command-based server
    "ollama": {
        "command": "python",
        "args": ["-m", "ollama_mcp_server"]
    },

    # HTTP server
    "weather": "https://weather-api.example.com/mcp",

    # NPX package
    "filesystem": {
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
    },
}
```

## Usage

### Running the Server

```bash
cd /home/solidity/mcp-pipeline
source .venv/bin/activate
python server.py
```

Or as a module:

```bash
source .venv/bin/activate
python -m mcp_pipeline
```

### Available Tools

The pipeline server exposes these tools:

#### `pipeline`

Execute a pipeline of chained tool calls.

```json
{
  "steps": [
    {
      "id": "search",
      "server": "rag",
      "tool": "similarity_search",
      "arguments": { "query": "how to process data" }
    },
    {
      "id": "summarize",
      "server": "ollama",
      "tool": "ollama_generate",
      "arguments": { "prompt": "Summarize this: $search_output" }
    }
  ],
  "stop_on_error": true
}
```

#### `list_servers`

List all configured downstream servers.

#### `list_server_tools`

List available tools on a specific downstream server.

```json
{ "server": "rag" }
```

#### `call_single`

Call a single tool on a downstream server (useful for testing).

```json
{
  "server": "rag",
  "tool": "similarity_search",
  "arguments": { "query": "test" }
}
```

#### `auto_pipeline`

**The magic tool!** Automatically construct and execute a pipeline using an LLM.

Just describe what you want in natural language:

```json
{
  "task": "Search for how errors are handled and summarize the findings",
  "model": "llama3.1:8b",
  "execute": true
}
```

The pipeline server will:

1. Gather all available servers and their tools
2. Ask the LLM (via the configured planner server) to design a pipeline
3. Parse the LLM's response into pipeline steps
4. Execute the pipeline (if `execute: true`)

Set `execute: false` to just see the planned pipeline without running it.

#### `get_capabilities`

Get a summary of all available servers and their tools. Useful for understanding what the pipeline can do.

## Variable Interpolation

In pipeline step arguments, you can reference outputs from previous steps:

- `$prev_output` - The output from the immediately previous step
- `$<step_id>_output` - The output from a specific step by its ID

Examples:

```json
{
  "steps": [
    { "id": "step1", "server": "a", "tool": "get_data", "arguments": {} },
    {
      "id": "step2",
      "server": "b",
      "tool": "process",
      "arguments": { "data": "$step1_output" }
    },
    {
      "id": "step3",
      "server": "c",
      "tool": "format",
      "arguments": { "input": "$prev_output" }
    }
  ]
}
```

## Claude Desktop Integration

Add to your Claude Desktop config (`~/.config/claude-code/settings.json` or similar):

```json
{
  "mcpServers": {
    "pipeline": {
      "command": "/home/solidity/mcp-pipeline/.venv/bin/python",
      "args": ["/home/solidity/mcp-pipeline/server.py"]
    }
  }
}
```

Or use `uv run`:

```json
{
  "mcpServers": {
    "pipeline": {
      "command": "uv",
      "args": [
        "--directory",
        "/home/solidity/mcp-pipeline",
        "run",
        "python",
        "server.py"
      ]
    }
  }
}
```

## Programmatic Usage

```python
from server import create_pipeline_server

# Create with pre-configured servers
server = create_pipeline_server({
    "rag": "rag_server.py",
    "llm": {"command": "python", "args": ["-m", "llm_server"]}
})

# Or add servers dynamically
server.add_server_script("rag", "rag_server.py")
server.add_server_url("api", "https://api.example.com/mcp")
server.add_server_command("tool", "npx", ["-y", "some-mcp-tool"])

# Run the server
server.run()
```

## Quick Start

```bash
cd /home/solidity/mcp-pipeline
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt

# Edit config.py to add your downstream servers, then:
python server.py
```

## Example Pipeline

Here's a real-world example that searches a codebase and summarizes the results:

```json
{
  "steps": [
    {
      "id": "search",
      "server": "rag",
      "tool": "similarity_search",
      "arguments": {
        "query": "how are bets processed",
        "top_k": 5
      }
    },
    {
      "id": "analyze",
      "server": "ollama",
      "tool": "ollama_generate",
      "arguments": {
        "prompt": "Based on these code snippets, explain how bets are processed:\n\n$search_output",
        "model": "llama3.1:8b"
      }
    }
  ]
}
```

## License

MIT
