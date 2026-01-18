"""
Example: Using the MCP Pipeline Server programmatically.

This shows how to set up and test the pipeline server.
"""

import asyncio
from fastmcp import Client, FastMCP

# Import the pipeline server
import sys
sys.path.insert(0, '..')
from server import MCPPipelineServer


# Create some example downstream servers for testing
def create_mock_rag_server() -> FastMCP:
    """Create a mock RAG server for testing."""
    mcp = FastMCP("Mock RAG Server")

    @mcp.tool
    def similarity_search(query: str, top_k: int = 5) -> dict:
        """Search for similar documents."""
        return {
            "results": [
                {"content": f"Document about {query}", "score": 0.95},
                {"content": f"Another doc mentioning {query}", "score": 0.87},
            ],
            "query": query,
            "count": 2
        }

    @mcp.tool
    def add_documents(texts: list[str]) -> dict:
        """Add documents to the index."""
        return {"status": "success", "count": len(texts)}

    return mcp


def create_mock_llm_server() -> FastMCP:
    """Create a mock LLM server for testing."""
    mcp = FastMCP("Mock LLM Server")

    @mcp.tool
    def generate(prompt: str, max_tokens: int = 100) -> str:
        """Generate text from a prompt."""
        return f"Generated response for: {prompt[:50]}..."

    @mcp.tool
    def summarize(text: str) -> str:
        """Summarize the given text."""
        return f"Summary: {text[:100]}..."

    return mcp


async def test_pipeline():
    """Test the pipeline with mock servers."""
    # Create the pipeline server
    pipeline = MCPPipelineServer("Test Pipeline")

    # Create mock downstream servers and add them
    rag_server = create_mock_rag_server()
    llm_server = create_mock_llm_server()

    # For in-memory testing, we can pass FastMCP instances directly
    pipeline.downstream_configs["rag"] = rag_server
    pipeline.downstream_configs["llm"] = llm_server

    # Test as a client
    async with Client(pipeline.mcp) as client:
        # List available servers
        print("=== List Servers ===")
        servers = await client.call_tool("list_servers", {})
        print(servers)

        # List tools on a server
        print("\n=== List RAG Tools ===")
        rag_tools = await client.call_tool("list_server_tools", {"server": "rag"})
        print(rag_tools)

        # Call a single tool
        print("\n=== Single Tool Call ===")
        single_result = await client.call_tool("call_single", {
            "server": "rag",
            "tool": "similarity_search",
            "arguments": {"query": "machine learning"}
        })
        print(single_result)

        # Execute a pipeline
        print("\n=== Pipeline Execution ===")
        pipeline_result = await client.call_tool("pipeline", {
            "steps": [
                {
                    "id": "search",
                    "server": "rag",
                    "tool": "similarity_search",
                    "arguments": {"query": "how to process data"}
                },
                {
                    "id": "summarize",
                    "server": "llm",
                    "tool": "summarize",
                    "arguments": {"text": "$search_output"}
                }
            ]
        })
        print(pipeline_result)


if __name__ == "__main__":
    asyncio.run(test_pipeline())
