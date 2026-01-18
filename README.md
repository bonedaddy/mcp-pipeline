# Summarize Memory MCP Server

An MCP (Model Context Protocol) server that implements summarization memory with **Milvus vector database** storage. It uses Ollama for generating summaries and embeddings, enabling semantic retrieval of relevant past conversations.

The goal is to offload as much of the memory storage and processing from your primary agent to lightweight, free to use ones.



## Features

- **Automatic Summarization**: Messages are automatically summarized when added using Ollama
- **Incremental Updates**: New messages update the existing summary rather than regenerating from scratch
- **Automatic Context Chunking**: Large conversations are automatically split into chunks that fit within the model's context limit
- **Vector Database Storage**: Summaries are persisted to Milvus for semantic search and retrieval
- **Semantic Search**: Find past conversations by meaning, not just keywords
- **Maximum Marginal Relevance (MMR)**: Get diverse search results with MMR support
- **Configurable**: Supports custom Ollama endpoints, models, embedding models, and context limits

## Prerequisites

- Python 3.10+
- Ollama running locally (or accessible via network)
- Ollama models installed:
  - Summarization model (default: `llama3.1:8b`)
  - Embedding model (default: `mxbai-embed-large`)

## Installation

```bash
cd summarize-memory-mcp
pip install -e .
```

Or install dependencies directly:

```bash
pip install mcp httpx langchain-milvus langchain-ollama langchain-core
```

## Usage

### Running the Server

**Stdio transport (default):**
```bash
python server.py
```

**HTTP/SSE transport (for multi-agent access):**
```bash
# Install HTTP dependencies first
pip install "summarize-memory-mcp[http]"
# Or manually: pip install starlette uvicorn sse-starlette

# Run with HTTP transport
python server.py --transport http --host 0.0.0.0 --port 8765
```

### Transport Options

The server supports two transport modes:

| Transport | Use Case | Multiple Agents |
|-----------|----------|-----------------|
| `stdio` | Single agent, Claude Desktop | No |
| `http` | Multiple agents sharing same DB | Yes |

**HTTP/SSE Endpoints:**
- `GET /sse` - SSE connection endpoint
- `POST /messages/` - Message posting endpoint
- `GET /health` - Health check

### Environment Variables

| Variable                 | Default                         | Description                                    |
| ------------------------ | ------------------------------- | ---------------------------------------------- |
| `MEMORY_DB_PATH`         | `~/.summarize_memory/memory.db` | Path to the Milvus database                    |
| `MEMORY_EMBEDDING_MODEL` | `qwen3-embedding:4b`            | Ollama embedding model to use                  |
| `MEMORY_MODEL`           | `llama3.1:8b`                   | Ollama model for summarization                 |
| `MEMORY_OLLAMA_URL`      | `http://localhost:11434`        | Ollama API URL                                 |
| `MEMORY_CONTEXT_LIMIT`   | (auto-detected)                 | Override context token limit for summarization |
| `MEMORY_TRANSPORT`       | `stdio`                         | Transport type: `stdio` or `http`              |
| `MEMORY_HTTP_HOST`       | `127.0.0.1`                     | HTTP server bind address                       |
| `MEMORY_HTTP_PORT`       | `8765`                          | HTTP server port                               |

Example startup with HTTP transport:

```bash
MEMORY_TRANSPORT=http MEMORY_HTTP_PORT=8765 python server.py
```

### Claude Desktop Configuration (Stdio)

For single-agent use with Claude Desktop (`~/.config/claude/claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "summarize-memory": {
      "command": "python",
      "args": ["/path/to/server.py"],
      "env": {
        "MEMORY_MODEL": "llama3.1:8b",
        "MEMORY_CONTEXT_LIMIT": "10000",
        "MEMORY_EMBEDDING_MODEL": "qwen3-embedding:4b",
        "MEMORY_DB_PATH": "/path/to/memory.db"
      }
    }
  }
}
```

### Multi-Agent Configuration (HTTP/SSE)

For multiple agents sharing the same memory database:

**1. Start the server in HTTP mode:**
```bash
python server.py --transport http --host 0.0.0.0 --port 8765
```

**2. Configure clients to connect via SSE:**

Claude Desktop / Claude Code config:
```json
{
  "mcpServers": {
    "summarize-memory": {
      "url": "http://localhost:8765/sse"
    }
  }
}
```

Or with environment variables for other MCP clients:
```bash
export MCP_SERVER_URL="http://localhost:8765/sse"
```

**3. Multiple agents can now connect simultaneously:**
- All agents share the same vector database
- Each agent gets its own session memory state
- Summaries saved by one agent are searchable by all others

## Available Tools

### Session Memory Tools

| Tool               | Description                                      |
| ------------------ | ------------------------------------------------ |
| `add_message`      | Add a single message to memory (auto-summarizes) |
| `add_messages`     | Add multiple messages at once (auto-summarizes)  |
| `get_summary`      | Get the current conversation summary             |
| `get_memory_state` | Get full memory state (messages + summary)       |
| `clear_memory`     | Clear session memory (preserves vector database) |
| `summarize_now`    | Force immediate re-summarization                 |
| `new_conversation` | Start a new conversation session                 |

### Vector Database Tools

| Tool                   | Description                                                    |
| ---------------------- | -------------------------------------------------------------- |
| `save_to_vector_db`    | Persist current summary to vector database with optional tags  |
| `search_memories`      | Semantic search of past conversation summaries                 |
| `get_recent_memories`  | Retrieve the most recent stored summaries                      |
| `get_relevant_context` | Get contextually relevant past conversations for current topic |

### Configuration Tools

| Tool                | Description                                                |
| ------------------- | ---------------------------------------------------------- |
| `configure`         | Update Ollama URL, summarization model, or embedding model |
| `get_database_info` | Get vector database configuration and status               |

## Example Usage

```python
# Add messages to build context
add_message(role="system", content="You are a helpful coding assistant.")
add_message(role="user", content="How do I create a Python class?")
add_message(role="assistant", content="Here's how to create a class...")

# Get the current summary
get_summary()

# Save to vector database with tags
save_to_vector_db(tags=["python", "classes", "tutorial"])

# Start a new conversation (auto-saves previous to vector DB)
new_conversation()

# Later, search for relevant past conversations
search_memories(query="Python object-oriented programming", top_k=5)

# Or get context for a specific topic
get_relevant_context(current_topic="inheritance in Python")
```

## Storage

### Vector Database

Memory summaries are stored in a Milvus Lite database at:

- Default: `~/.summarize_memory/memory.db`
- Configurable via `MEMORY_DB_PATH` environment variable

Each stored summary includes metadata:

- `conversation_id`: Unique identifier for the conversation
- `timestamp`: When the summary was saved
- `tags`: User-provided categorization tags
- `message_count`: Number of messages in the conversation

### Session Memory

Current session state (not persisted automatically):

```json
{
  "messages": [
    { "role": "user", "content": "...", "timestamp": "..." },
    { "role": "assistant", "content": "...", "timestamp": "..." }
  ],
  "summary": "A summary of the conversation...",
  "last_updated": "2024-01-18T12:00:00",
  "conversation_id": "uuid-string"
}
```

## Configuration

Configure the Ollama backend using the `configure` tool:

```python
configure(
    ollama_url="http://localhost:11434",
    model="llama3.1:8b",
    embedding_model="mxbai-embed-large",
    context_limit=40000  # Optional: override model's default context limit
)
```

### Context Limits

The server automatically handles conversations that exceed the model's context limit by chunking them into smaller pieces and summarizing incrementally. Built-in context limits are provided for common models:

| Model Family       | Context Limit (tokens) |
| ------------------ | ---------------------- |
| llama3.1, llama3.2 | 120,000                |
| qwen3              | 40,000                 |
| mistral, mixtral   | 30,000                 |
| qwen2, qwen2.5     | 30,000                 |
| deepseek-coder     | 15,000                 |
| gemma, gemma2      | 7,500                  |
| llama2, phi3:mini  | 3,500                  |

For unknown models, a conservative default of 3,500 tokens is used. You can override this with the `context_limit` parameter in `configure`.

## Testing

Run the test suite:

```bash
python test_server.py
```

Tests cover:

- Module imports
- Embeddings generation
- Vector database operations (save, search, recent retrieval)
- Ollama summarization

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    MCP Server                           │
│                  (summarize-memory)                     │
├─────────────────────────────────────────────────────────┤
│  Session Memory       │        Vector Storage           │
│  ┌─────────────────┐  │  ┌─────────────────────────────┐│
│  │ messages[]      │  │  │ Milvus Vector Database     ││
│  │ summary         │──┼──│ - Semantic embeddings      ││
│  │ conversation_id │  │  │ - Similarity search        ││
│  └─────────────────┘  │  │ - MMR diversity            ││
│                       │  └─────────────────────────────┘│
├───────────────────────┴─────────────────────────────────┤
│                     Ollama Integration                   │
│  ┌─────────────────────────────────────────────────────┐│
│  │ Summarizer (with automatic context chunking)        ││
│  │ - Estimates token count                             ││
│  │ - Chunks large conversations                        ││
│  │ - Incrementally builds rolling summary              ││
│  └─────────────────────────────────────────────────────┘│
│  ┌─────────────────┐    ┌─────────────────────────────┐ │
│  │ LLM Model       │    │ Embeddings                  │ │
│  │ (llama3.1:8b)   │    │ (mxbai-embed-large)         │ │
│  └─────────────────┘    └─────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

## License

MIT
