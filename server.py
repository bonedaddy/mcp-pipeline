#!/usr/bin/env python3
"""
MCP Server for Summarization Memory with Vector Database Storage

This server implements a summarization memory type that uses Ollama to compress
conversation history into summaries and persists them to a Milvus vector database
for semantic retrieval of relevant past context.
"""

import argparse
import asyncio
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any
import uuid

import httpx
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent
from ollama import AsyncClient
from mcp.types import Tool, TextContent

# Optional imports for HTTP transport
try:
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.responses import JSONResponse
    from starlette.types import Receive, Scope, Send
    import uvicorn
    HTTP_AVAILABLE = True
except ImportError:
    HTTP_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Default configuration
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.1:8b"
DEFAULT_EMBEDDING_MODEL = "qwen3-embedding:4b"
DEFAULT_VECTOR_DB_PATH = str(Path.home() / ".summarize_memory" / "memory.db")
# Approximate characters per token (conservative estimate)
CHARS_PER_TOKEN = 3.5

# Global state
memory_state: dict[str, Any] = {
    "messages": [],
    "summary": None,
    "last_updated": None,
    "conversation_id": None,
}

# Lazy-loaded components
_embeddings_model = None
_vector_db = None
_vector_db_path = os.environ.get("MEMORY_DB_PATH", DEFAULT_VECTOR_DB_PATH)


class OllamaSummarizer:
    """Handles summarization using Ollama API with automatic context chunking."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
    ):
        # Allow environment variables to override defaults
        self.base_url = base_url or os.environ.get("MEMORY_OLLAMA_URL", DEFAULT_OLLAMA_URL)
        self.model = model or os.environ.get("MEMORY_MODEL", DEFAULT_MODEL)

        # Check for context limit environment variable override
        env_context_limit = os.environ.get("MEMORY_CONTEXT_LIMIT")
        if env_context_limit:
            try:
                self.custom_context_limit = int(env_context_limit)
                logger.info(f"Using context limit from environment: {self.custom_context_limit} tokens")
            except ValueError:
                logger.warning(f"Invalid MEMORY_CONTEXT_LIMIT value: {env_context_limit}, ignoring")
                self.custom_context_limit = None
        else:
            self.custom_context_limit = None

    def _get_context_limit(self) -> int:
        """Get the context limit for the current model."""
        # Use custom limit if set
        if self.custom_context_limit is not None:
            return self.custom_context_limit

        # Try exact match first
        if self.model in MODEL_CONTEXT_LIMITS:
            return MODEL_CONTEXT_LIMITS[self.model]

        # Try matching base model name (without size suffix like :7b)
        base_model = self.model.split(":")[0] if ":" in self.model else self.model
        for model_key, limit in MODEL_CONTEXT_LIMITS.items():
            if model_key.startswith(base_model):
                return limit

        logger.warning(f"Unknown model '{self.model}', using default context limit of {10000} tokens")
        return 10000

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for a piece of text."""
        return int(len(text) / CHARS_PER_TOKEN)

    def _format_messages(self, messages: list[dict]) -> str:
        """Format messages into readable text for summarization."""
        formatted = []
        for msg in messages:
            role = msg.get("role", "unknown").capitalize()
            content = msg.get("content", "")
            formatted.append(f"{role}: {content}")
        return "\n".join(formatted)

    def _chunk_messages(self, messages: list[dict], max_tokens: int) -> list[list[dict]]:
        """Split messages into chunks that fit within the token limit.

        Args:
            messages: List of message dictionaries
            max_tokens: Maximum tokens per chunk (accounting for prompt overhead)

        Returns:
            List of message chunks, each fitting within the token limit
        """
        # Reserve tokens for the prompt template (approximately 150 tokens)
        prompt_overhead = 150
        available_tokens = max_tokens - prompt_overhead

        if available_tokens <= 0:
            raise ValueError(f"Context limit too small: {max_tokens} tokens")

        chunks = []
        current_chunk = []
        current_tokens = 0

        for msg in messages:
            msg_text = f"{msg.get('role', 'unknown').capitalize()}: {msg.get('content', '')}\n"
            msg_tokens = self._estimate_tokens(msg_text)

            # If a single message exceeds the limit, we need to handle it specially
            if msg_tokens > available_tokens:
                # Save current chunk if non-empty
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = []
                    current_tokens = 0

                # Split the large message content into smaller pieces
                content = msg.get("content", "")
                role = msg.get("role", "unknown")
                chunk_size = int(available_tokens * CHARS_PER_TOKEN * 0.9)  # 90% to be safe

                for i in range(0, len(content), chunk_size):
                    chunk_content = content[i:i + chunk_size]
                    part_msg = {
                        "role": role,
                        "content": chunk_content,
                        "timestamp": msg.get("timestamp", ""),
                    }
                    chunks.append([part_msg])
                continue

            # Check if adding this message would exceed the limit
            if current_tokens + msg_tokens > available_tokens:
                # Save current chunk and start a new one
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = [msg]
                current_tokens = msg_tokens
            else:
                current_chunk.append(msg)
                current_tokens += msg_tokens

        # Don't forget the last chunk
        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    async def _summarize_single(self, conversation_text: str, existing_summary: str | None = None) -> str:
        """Generate a summary for a single chunk of conversation."""
        if existing_summary:
            prompt = f"""You are a conversation summarizer. Your task is to update an existing summary with new conversation content.

Existing Summary:
{existing_summary}

New Conversation Content:
{conversation_text}

Please provide an updated, comprehensive summary that:
1. Preserves important information from the existing summary
2. Incorporates key points from the new conversation
3. Maintains chronological context where relevant
4. Is concise but complete

Updated Summary:"""
        else:
            prompt = f"""You are a conversation summarizer. Your task is to create a concise summary of the following conversation.

Conversation:
{conversation_text}

Please provide a summary that:
1. Captures the main topics discussed
2. Notes any important decisions or conclusions
3. Preserves key context for future reference
4. Is concise but complete

Summary:"""

        async with AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "num_ctx": 10000
                    },
                },
            )
            response.raise_for_status()
            result = response.json()
            return result.get("response", "").strip()

    async def summarize(self, messages: list[dict], existing_summary: str | None = None) -> str:
        """Generate a summary of the conversation messages.

        If the conversation exceeds the model's context limit, it will be
        automatically chunked and summarized incrementally.
        """
        if not messages:
            return existing_summary or ""

        context_limit = self._get_context_limit()
        conversation_text = self._format_messages(messages)
        total_tokens = self._estimate_tokens(conversation_text)

        # Account for existing summary in the context
        summary_tokens = self._estimate_tokens(existing_summary) if existing_summary else 0
        prompt_overhead = 200  # Approximate tokens for prompt template

        available_for_conversation = context_limit - summary_tokens - prompt_overhead

        # If everything fits, do a single summarization
        if total_tokens <= available_for_conversation:
            logger.debug(f"Content fits in context ({total_tokens} tokens <= {available_for_conversation} available)")
            return await self._summarize_single(conversation_text, existing_summary)

        # Need to chunk the messages
        logger.info(f"Content exceeds context limit ({total_tokens} tokens > {available_for_conversation} available), chunking...")

        # Calculate tokens available for each chunk (leave room for rolling summary)
        # Reserve ~1000 tokens for the rolling summary in subsequent chunks
        chunk_token_limit = context_limit - prompt_overhead - 1000

        chunks = self._chunk_messages(messages, chunk_token_limit)
        logger.info(f"Split into {len(chunks)} chunks for incremental summarization")

        # Start with existing summary or None
        rolling_summary = existing_summary

        # Process each chunk, building up the summary incrementally
        for i, chunk in enumerate(chunks):
            chunk_text = self._format_messages(chunk)
            chunk_tokens = self._estimate_tokens(chunk_text)
            logger.debug(f"Processing chunk {i + 1}/{len(chunks)} ({chunk_tokens} tokens, {len(chunk)} messages)")

            rolling_summary = await self._summarize_single(chunk_text, rolling_summary)

        return rolling_summary


def get_embeddings_model():
    """Lazy load the Ollama embeddings model."""
    global _embeddings_model
    if _embeddings_model is None:
        from langchain_ollama import OllamaEmbeddings

        model = os.environ.get("MEMORY_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        _embeddings_model = OllamaEmbeddings(model=model)
        logger.info(f"Initialized embeddings model: {model}")
    return _embeddings_model


def get_vector_db():
    """Lazy load the Milvus vector database."""
    global _vector_db
    if _vector_db is None:
        from langchain_milvus import Milvus

        # Ensure directory exists
        db_path = Path(_vector_db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)

        embeddings = get_embeddings_model()
        _vector_db = Milvus(
            embedding_function=embeddings,
            connection_args={"uri": str(db_path)},
            collection_name="memory_summaries",
            auto_id=True,
            index_params={"index_type": "AUTOINDEX"},
        )
        logger.info(f"Initialized vector database: {db_path}")
    return _vector_db


def parse_tags(tags_value: Any) -> list[str]:
    """Parse tags from metadata, handling both list and JSON string formats."""
    if tags_value is None:
        return []
    if isinstance(tags_value, list):
        return tags_value
    if isinstance(tags_value, str):
        try:
            parsed = json.loads(tags_value)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass
        # If not valid JSON, return as single-item list or empty
        return [tags_value] if tags_value else []
    return []


class VectorMemoryStorage:
    """Handles persistence of memory summaries to Milvus vector database."""

    def __init__(self):
        self.db_path = _vector_db_path

    def save_summary(
        self,
        summary: str,
        conversation_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Save a summary to the vector database.

        Args:
            summary: The conversation summary text
            conversation_id: Unique ID for the conversation
            metadata: Additional metadata to store

        Returns:
            The document ID
        """
        from langchain_core.documents import Document

        vector_db = get_vector_db()

        doc_metadata = {
            "conversation_id": conversation_id,
            "timestamp": datetime.now().isoformat(),
            "type": "summary",
        }
        if metadata:
            doc_metadata.update(metadata)

        # Milvus doesn't support list types in metadata, convert to JSON strings
        for key, value in doc_metadata.items():
            if isinstance(value, list):
                doc_metadata[key] = json.dumps(value)

        doc = Document(page_content=summary, metadata=doc_metadata)
        ids = vector_db.add_documents([doc])
        logger.info(f"Saved summary for conversation {conversation_id}")
        return ids[0] if ids else None

    def search_similar(
        self,
        query: str,
        top_k: int = 5,
        use_mmr: bool = False,
    ) -> list[dict]:
        """Search for similar summaries in the vector database.

        Args:
            query: Search query text
            top_k: Number of results to return
            use_mmr: Use Maximum Marginal Relevance for diversity

        Returns:
            List of matching summaries with metadata and scores
        """
        vector_db = get_vector_db()

        if use_mmr:
            docs = vector_db.max_marginal_relevance_search(
                query, k=top_k, fetch_k=top_k * 3
            )
            return [
                {
                    "summary": doc.page_content,
                    "metadata": doc.metadata,
                }
                for doc in docs
            ]
        else:
            docs_with_scores = vector_db.similarity_search_with_score(query, k=top_k)
            results = []
            for doc, score in docs_with_scores:
                similarity = 1 / (1 + score)  # Convert L2 distance to similarity
                results.append({
                    "summary": doc.page_content,
                    "metadata": doc.metadata,
                    "similarity_score": round(similarity, 4),
                })
            return results

    def get_recent_summaries(self, limit: int = 10) -> list[dict]:
        """Get the most recent summaries.

        Note: This performs a broad search since Milvus doesn't support
        direct timestamp-based queries without a search vector.
        """
        vector_db = get_vector_db()
        # Use a generic query to retrieve recent items
        docs_with_scores = vector_db.similarity_search_with_score(
            "conversation summary context", k=limit * 2
        )

        # Sort by timestamp if available
        results = []
        for doc, score in docs_with_scores:
            results.append({
                "summary": doc.page_content,
                "metadata": doc.metadata,
            })

        # Sort by timestamp descending
        results.sort(
            key=lambda x: x["metadata"].get("timestamp", ""),
            reverse=True
        )
        return results[:limit]


# Initialize components
summarizer = OllamaSummarizer()
storage = VectorMemoryStorage()

# Create MCP server
app = Server("summarize-memory")


@app.list_tools()
async def list_tools() -> list[Tool]:
    """List available memory tools."""
    return [
        Tool(
            name="add_message",
            description="Add a message to the conversation memory. The memory will be automatically summarized.",
            inputSchema={
                "type": "object",
                "properties": {
                    "role": {
                        "type": "string",
                        "description": "The role of the message sender (system, user, or assistant)",
                        "enum": ["system", "user", "assistant"],
                    },
                    "content": {
                        "type": "string",
                        "description": "The content of the message",
                    },
                },
                "required": ["role", "content"],
            },
        ),
        Tool(
            name="add_messages",
            description="Add multiple messages to the conversation memory at once. The memory will be automatically summarized.",
            inputSchema={
                "type": "object",
                "properties": {
                    "messages": {
                        "type": "array",
                        "description": "Array of messages to add",
                        "items": {
                            "type": "object",
                            "properties": {
                                "role": {
                                    "type": "string",
                                    "enum": ["system", "user", "assistant"],
                                },
                                "content": {"type": "string"},
                            },
                            "required": ["role", "content"],
                        },
                    },
                },
                "required": ["messages"],
            },
        ),
        Tool(
            name="get_summary",
            description="Get the current conversation summary from memory.",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="get_memory_state",
            description="Get the full memory state including all messages and summary.",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="clear_memory",
            description="Clear all messages and summary from current session memory (does not delete from vector database).",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="save_to_vector_db",
            description="Save the current summary to the vector database for long-term storage and semantic retrieval.",
            inputSchema={
                "type": "object",
                "properties": {
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional tags to categorize this memory",
                    },
                },
            },
        ),
        Tool(
            name="search_memories",
            description="Search past conversation summaries by semantic similarity.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query to find relevant past conversations",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (default: 5)",
                        "default": 5,
                    },
                    "use_mmr": {
                        "type": "boolean",
                        "description": "Use Maximum Marginal Relevance for diverse results (default: false)",
                        "default": False,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="get_recent_memories",
            description="Get the most recent conversation summaries from the vector database.",
            inputSchema={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Number of recent memories to retrieve (default: 10)",
                        "default": 10,
                    },
                },
            },
        ),
        Tool(
            name="get_relevant_context",
            description="Get relevant context from past conversations to help with the current conversation.",
            inputSchema={
                "type": "object",
                "properties": {
                    "current_topic": {
                        "type": "string",
                        "description": "Description of the current conversation topic",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of relevant contexts to retrieve (default: 3)",
                        "default": 3,
                    },
                },
                "required": ["current_topic"],
            },
        ),
        Tool(
            name="summarize_now",
            description="Force an immediate summarization of the current messages.",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="new_conversation",
            description="Start a new conversation session. Optionally saves the current summary to vector DB first.",
            inputSchema={
                "type": "object",
                "properties": {
                    "save_current": {
                        "type": "boolean",
                        "description": "Save the current conversation to vector DB before starting new (default: true)",
                        "default": True,
                    },
                },
            },
        ),
        Tool(
            name="configure",
            description="Configure the summarization and storage settings.",
            inputSchema={
                "type": "object",
                "properties": {
                    "ollama_url": {
                        "type": "string",
                        "description": "The Ollama API URL (default: http://localhost:11434)",
                    },
                    "model": {
                        "type": "string",
                        "description": "The Ollama model to use for summarization (default: llama3.1:8b)",
                    },
                    "embedding_model": {
                        "type": "string",
                        "description": "The Ollama model to use for embeddings (default: mxbai-embed-large)",
                    },
                    "context_limit": {
                        "type": "integer",
                        "description": "Override the context token limit for the model. If not set, uses built-in limits.",
                    },
                },
            },
        ),
        Tool(
            name="get_database_info",
            description="Get information about the vector database configuration and status.",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="ingest_file",
            description="Read a file from disk, summarize its contents, and store the summary in the vector database for later retrieval.",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The absolute or relative path to the file to read and summarize",
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional title/name for this file (defaults to filename)",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional tags to categorize this file summary",
                    },
                },
                "required": ["file_path"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    """Handle tool calls."""
    global memory_state, summarizer, storage, _embeddings_model

    try:
        if name == "add_message":
            role = arguments["role"]
            content = arguments["content"]
            message = {"role": role, "content": content, "timestamp": datetime.now().isoformat()}
            memory_state["messages"].append(message)

            # Initialize conversation ID if needed
            if not memory_state.get("conversation_id"):
                memory_state["conversation_id"] = str(uuid.uuid4())

            # Auto-summarize after adding message
            memory_state["summary"] = await summarizer.summarize(
                memory_state["messages"],
                memory_state.get("summary"),
            )
            memory_state["last_updated"] = datetime.now().isoformat()

            return [TextContent(type="text", text=f"Message added. Current summary:\n{memory_state['summary']}")]

        elif name == "add_messages":
            messages = arguments["messages"]

            # Initialize conversation ID if needed
            if not memory_state.get("conversation_id"):
                memory_state["conversation_id"] = str(uuid.uuid4())

            for msg in messages:
                message = {
                    "role": msg["role"],
                    "content": msg["content"],
                    "timestamp": datetime.now().isoformat(),
                }
                memory_state["messages"].append(message)

            # Summarize all messages
            memory_state["summary"] = await summarizer.summarize(
                memory_state["messages"],
                memory_state.get("summary"),
            )
            memory_state["last_updated"] = datetime.now().isoformat()

            return [TextContent(type="text", text=f"Added {len(messages)} messages. Current summary:\n{memory_state['summary']}")]

        elif name == "get_summary":
            summary = memory_state.get("summary")
            if summary:
                return [TextContent(type="text", text=summary)]
            return [TextContent(type="text", text="No summary available. Add messages first.")]

        elif name == "get_memory_state":
            return [TextContent(type="text", text=json.dumps(memory_state, indent=2, default=str))]

        elif name == "clear_memory":
            memory_state = {
                "messages": [],
                "summary": None,
                "last_updated": None,
                "conversation_id": None,
            }
            return [TextContent(type="text", text="Session memory cleared. Vector database entries preserved.")]

        elif name == "save_to_vector_db":
            if not memory_state.get("summary"):
                return [TextContent(type="text", text="No summary to save. Add messages first.")]

            tags = arguments.get("tags", [])
            metadata = {
                "tags": tags,
                "message_count": len(memory_state["messages"]),
            }

            doc_id = storage.save_summary(
                summary=memory_state["summary"],
                conversation_id=memory_state.get("conversation_id", str(uuid.uuid4())),
                metadata=metadata,
            )

            return [TextContent(
                type="text",
                text=f"Summary saved to vector database.\nConversation ID: {memory_state['conversation_id']}\nTags: {tags}",
            )]

        elif name == "search_memories":
            query = arguments["query"]
            top_k = arguments.get("top_k", 5)
            use_mmr = arguments.get("use_mmr", False)

            results = storage.search_similar(query, top_k=top_k, use_mmr=use_mmr)

            if not results:
                return [TextContent(type="text", text="No matching memories found.")]

            output = f"Found {len(results)} relevant memories:\n\n"
            for i, result in enumerate(results, 1):
                score_info = ""
                if "similarity_score" in result:
                    score_info = f" (similarity: {result['similarity_score']})"

                timestamp = result["metadata"].get("timestamp", "unknown")
                tags = parse_tags(result["metadata"].get("tags"))
                tags_str = f" | Tags: {', '.join(tags)}" if tags else ""

                output += f"--- Memory {i}{score_info} ---\n"
                output += f"Time: {timestamp}{tags_str}\n"
                output += f"{result['summary']}\n\n"

            return [TextContent(type="text", text=output)]

        elif name == "get_recent_memories":
            limit = arguments.get("limit", 10)
            results = storage.get_recent_summaries(limit=limit)

            if not results:
                return [TextContent(type="text", text="No memories found in database.")]

            output = f"Recent {len(results)} memories:\n\n"
            for i, result in enumerate(results, 1):
                timestamp = result["metadata"].get("timestamp", "unknown")
                tags = parse_tags(result["metadata"].get("tags"))
                tags_str = f" | Tags: {', '.join(tags)}" if tags else ""

                output += f"--- Memory {i} ---\n"
                output += f"Time: {timestamp}{tags_str}\n"
                output += f"{result['summary']}\n\n"

            return [TextContent(type="text", text=output)]

        elif name == "get_relevant_context":
            current_topic = arguments["current_topic"]
            top_k = arguments.get("top_k", 3)

            results = storage.search_similar(current_topic, top_k=top_k, use_mmr=True)

            if not results:
                return [TextContent(type="text", text="No relevant past context found.")]

            output = "Relevant context from past conversations:\n\n"
            for i, result in enumerate(results, 1):
                output += f"[Context {i}]\n{result['summary']}\n\n"

            return [TextContent(type="text", text=output)]

        elif name == "summarize_now":
            if not memory_state["messages"]:
                return [TextContent(type="text", text="No messages to summarize.")]

            memory_state["summary"] = await summarizer.summarize(
                memory_state["messages"],
                None,  # Generate fresh summary
            )
            memory_state["last_updated"] = datetime.now().isoformat()

            return [TextContent(type="text", text=f"Summary updated:\n{memory_state['summary']}")]

        elif name == "new_conversation":
            save_current = arguments.get("save_current", True)

            # Save current conversation if requested and has content
            if save_current and memory_state.get("summary"):
                storage.save_summary(
                    summary=memory_state["summary"],
                    conversation_id=memory_state.get("conversation_id", str(uuid.uuid4())),
                    metadata={"message_count": len(memory_state["messages"])},
                )
                saved_msg = "Previous conversation saved to vector database.\n"
            else:
                saved_msg = ""

            # Reset state
            new_conv_id = str(uuid.uuid4())
            memory_state = {
                "messages": [],
                "summary": None,
                "last_updated": None,
                "conversation_id": new_conv_id,
            }

            return [TextContent(
                type="text",
                text=f"{saved_msg}New conversation started.\nConversation ID: {new_conv_id}",
            )]

        elif name == "configure":
            ollama_url = arguments.get("ollama_url")
            model = arguments.get("model")
            embedding_model = arguments.get("embedding_model")
            context_limit = arguments.get("context_limit")

            if ollama_url:
                summarizer.base_url = ollama_url
            if model:
                summarizer.model = model
            if embedding_model:
                # Reset embeddings model to pick up new config
                _embeddings_model = None
                os.environ["MEMORY_EMBEDDING_MODEL"] = embedding_model
            if context_limit is not None:
                summarizer.custom_context_limit = context_limit
                logger.info(f"Custom context limit set to {context_limit} tokens")

            context_info = f"{summarizer._get_context_limit()} tokens"
            if summarizer.custom_context_limit:
                context_info += " (custom)"

            return [TextContent(
                type="text",
                text=f"Configuration updated:\n- Ollama URL: {summarizer.base_url}\n- Summarization Model: {summarizer.model}\n- Embedding Model: {os.environ.get('MEMORY_EMBEDDING_MODEL', DEFAULT_EMBEDDING_MODEL)}\n- Context Limit: {context_info}",
            )]

        elif name == "get_database_info":
            embedding_model = os.environ.get("MEMORY_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
            context_limit = summarizer._get_context_limit()
            info = {
                "database_path": _vector_db_path,
                "embedding_model": embedding_model,
                "summarization_model": summarizer.model,
                "model_context_limit_tokens": context_limit,
                "context_limit_is_custom": summarizer.custom_context_limit is not None,
                "ollama_url": summarizer.base_url,
                "current_conversation_id": memory_state.get("conversation_id"),
                "current_message_count": len(memory_state["messages"]),
                "has_current_summary": memory_state.get("summary") is not None,
            }
            return [TextContent(type="text", text=json.dumps(info, indent=2))]

        elif name == "ingest_file":
            file_path = arguments["file_path"]
            title = arguments.get("title")
            tags = arguments.get("tags", [])

            # Resolve the file path
            path = Path(file_path).expanduser().resolve()

            # Check if file exists
            if not path.exists():
                return [TextContent(type="text", text=f"Error: File not found: {path}")]

            if not path.is_file():
                return [TextContent(type="text", text=f"Error: Path is not a file: {path}")]

            # Read the file
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                return [TextContent(type="text", text=f"Error: Cannot read file as text (binary file?): {path}")]
            except Exception as e:
                return [TextContent(type="text", text=f"Error reading file: {e}")]

            if not content.strip():
                return [TextContent(type="text", text=f"Error: File is empty: {path}")]

            # Use filename as title if not provided
            if not title:
                title = path.name

            file_size = len(content)
            logger.info(f"Summarizing file: {path} ({file_size} chars)")

            # Check if content exceeds model context limit and chunk if needed
            context_limit = summarizer._get_context_limit()
            content_tokens = summarizer._estimate_tokens(content)
            prompt_overhead = 300  # Reserve tokens for prompt template
            available_tokens = context_limit - prompt_overhead

            async def summarize_text(text: str, existing_summary: str | None = None) -> str:
                """Generate summary for a piece of text, optionally incorporating existing summary."""
                if existing_summary:
                    prompt = f"""You are a document summarizer. Update the existing summary with new content from the file.

File: {title}

Existing Summary:
{existing_summary}

New Content (continuation):
{text}

Please provide an updated, comprehensive summary that:
1. Preserves important information from the existing summary
2. Incorporates key points from the new content
3. Maintains document structure and context
4. Is concise but complete

Updated Summary:"""
                else:
                    prompt = f"""You are a document summarizer. Summarize the following file content.

File: {title}
Path: {path}

Content:
{text}

Please provide a comprehensive summary that:
1. Captures the main purpose and content of the file
2. Notes any important details, functions, or sections
3. Preserves key information for future reference
4. Is concise but complete

Summary:"""

                async with httpx.AsyncClient(timeout=120.0) as client:
                    response = await client.post(
                        f"{summarizer.base_url}/api/generate",
                        json={
                            "model": summarizer.model,
                            "prompt": prompt,
                            "stream": False,
                            "optionw": {

                            }
                        },
                    )
                    response.raise_for_status()
                    result = response.json()
                    return result.get("response", "").strip()

            # Check if we need to chunk the content
            if content_tokens <= available_tokens:
                # Content fits in context, summarize directly
                logger.debug(f"File fits in context ({content_tokens} tokens <= {available_tokens} available)")
                file_summary = await summarize_text(content)
                chunks_processed = 1
            else:
                # Need to chunk the content
                logger.info(f"File exceeds context limit ({content_tokens} tokens > {available_tokens} available), chunking...")

                # Calculate chunk size (leave room for rolling summary ~1000 tokens)
                chunk_token_limit = context_limit - prompt_overhead - 1000
                chunk_char_size = int(chunk_token_limit * CHARS_PER_TOKEN * 0.9)  # 90% to be safe

                # Split content into chunks
                chunks = []
                for i in range(0, len(content), chunk_char_size):
                    chunks.append(content[i:i + chunk_char_size])

                logger.info(f"Split file into {len(chunks)} chunks for incremental summarization")

                # Process each chunk, building up the summary incrementally
                rolling_summary = None
                for i, chunk in enumerate(chunks):
                    logger.info(f"Processing chunk {i + 1}/{len(chunks)}...")
                    rolling_summary = await summarize_text(chunk, rolling_summary)

                file_summary = rolling_summary
                chunks_processed = len(chunks)

            if not file_summary:
                return [TextContent(type="text", text="Error: Failed to generate summary")]

            # Add file-specific tags
            file_tags = ["file", f"ext:{path.suffix.lstrip('.')}"] + tags

            # Create metadata
            metadata = {
                "tags": file_tags,
                "source": "file",
                "file_path": str(path),
                "file_name": path.name,
                "file_size": file_size,
                "title": title,
                "chunks_processed": chunks_processed,
            }

            # Save to vector database
            doc_id = storage.save_summary(
                summary=f"[File: {title}]\n{file_summary}",
                conversation_id=f"file:{path.name}:{uuid.uuid4().hex[:8]}",
                metadata=metadata,
            )

            chunks_info = f" (processed in {chunks_processed} chunks)" if chunks_processed > 1 else ""
            return [TextContent(
                type="text",
                text=f"File ingested successfully!{chunks_info}\n\nFile: {title}\nPath: {path}\nSize: {file_size} chars\nTags: {file_tags}\n\nSummary:\n{file_summary}",
            )]

        else:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]

    except Exception as e:
        logger.error(f"Error in tool {name}: {e}")
        return [TextContent(type="text", text=f"Error: {str(e)}")]


async def run_stdio():
    """Run the MCP server with stdio transport."""
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


def create_http_app():
    """Create the Starlette app for Streamable HTTP transport."""
    if not HTTP_AVAILABLE:
        raise RuntimeError(
            "HTTP transport requires additional dependencies. "
            "Install with: pip install starlette uvicorn sse-starlette"
        )

    from contextlib import asynccontextmanager
    from starlette.middleware import Middleware
    from starlette.middleware.cors import CORSMiddleware

    # Create session manager for streamable HTTP
    session_manager = StreamableHTTPSessionManager(
        app=app,
        json_response=True,  # Use JSON responses for simpler handling
        stateless=True,      # Stateless mode - new session per request
    )

    # ASGI handler for streamable HTTP
    class StreamableHTTPHandler:
        def __init__(self, manager: StreamableHTTPSessionManager):
            self.manager = manager

        async def __call__(self, scope: Scope, receive: Receive, send: Send):
            await self.manager.handle_request(scope, receive, send)

    streamable_handler = StreamableHTTPHandler(session_manager)

    async def health_check(request):
        return JSONResponse({"status": "ok", "server": "summarize-memory"})

    # OAuth discovery endpoints - return 404 with proper JSON to indicate no auth
    async def oauth_metadata(request):
        """Return 404 for OAuth authorization server metadata discovery."""
        return JSONResponse(
            {"error": "not_found", "error_description": "OAuth is not configured for this server"},
            status_code=404
        )

    async def protected_resource_metadata(request):
        """Return 404 for protected resource metadata discovery."""
        return JSONResponse(
            {"error": "not_found", "error_description": "OAuth is not configured for this server"},
            status_code=404
        )

    async def openid_config(request):
        """Return 404 for OpenID Connect discovery."""
        return JSONResponse(
            {"error": "not_found", "error_description": "OpenID Connect is not configured for this server"},
            status_code=404
        )

    # Custom 404 handler to return JSON instead of plain text
    async def not_found(request, exc):
        return JSONResponse(
            {"error": "not_found", "error_description": "The requested resource was not found"},
            status_code=404
        )

    # Custom exception handlers
    exception_handlers = {
        404: not_found,
    }

    # Lifespan context manager for session manager
    @asynccontextmanager
    async def lifespan(starlette_app):
        async with session_manager.run():
            yield

    starlette_app = Starlette(
        debug=False,
        routes=[
            Route("/health", health_check, methods=["GET"]),
            # OAuth discovery endpoints - return JSON 404s (must be before catch-all)
            Route("/.well-known/oauth-authorization-server", oauth_metadata, methods=["GET", "OPTIONS"]),
            Route("/.well-known/openid-configuration", openid_config, methods=["GET", "OPTIONS"]),
            Route("/.well-known/oauth-protected-resource", protected_resource_metadata, methods=["GET", "OPTIONS"]),
            Route("/.well-known/oauth-protected-resource/{path:path}", protected_resource_metadata, methods=["GET", "OPTIONS"]),
            # Streamable HTTP endpoint at root - handles POST, GET, DELETE
            Route("/", endpoint=streamable_handler),
            Route("/mcp", endpoint=streamable_handler),
            Route("/sse", endpoint=streamable_handler),

        ],
        exception_handlers=exception_handlers,
        middleware=[
            Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]),
        ],
        lifespan=lifespan,
    )

    return starlette_app


def main():
    """Run the MCP server."""
    parser = argparse.ArgumentParser(description="Summarize Memory MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default=os.environ.get("MEMORY_TRANSPORT", "stdio"),
        help="Transport type: stdio (default) or http",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("MEMORY_HTTP_HOST", "127.0.0.1"),
        help="HTTP server host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("MEMORY_HTTP_PORT", "8765")),
        help="HTTP server port (default: 8765)",
    )
    args = parser.parse_args()

    logger.info("Starting Summarize Memory MCP Server with Vector Database...")
    logger.info(f"Database path: {_vector_db_path}")
    logger.info(f"Transport: {args.transport}")

    # Initialize conversation ID
    global memory_state
    memory_state["conversation_id"] = str(uuid.uuid4())

    if args.transport == "http":
        if not HTTP_AVAILABLE:
            logger.error(
                "HTTP transport requires additional dependencies. "
                "Install with: pip install starlette uvicorn sse-starlette"
            )
            raise SystemExit(1)

        logger.info(f"HTTP server listening on http://{args.host}:{args.port}")
        logger.info(f"MCP endpoint: http://{args.host}:{args.port}/ (or /mcp)")

        http_app = create_http_app()
        uvicorn.run(http_app, host=args.host, port=args.port, log_level="info")
    else:
        asyncio.run(run_stdio())


if __name__ == "__main__":
    main()
