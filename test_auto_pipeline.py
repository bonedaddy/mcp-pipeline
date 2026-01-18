"""Quick test for the auto_pipeline feature."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fastmcp import Client
from server import create_pipeline_server
from config import get_server_config, get_planner_config


async def test():
    # Create the pipeline server
    servers = get_server_config()
    planner = get_planner_config()

    pipeline = create_pipeline_server(
        servers,
        planner_server=planner["server"],
        planner_model=planner["model"]
    )

    print("=" * 60)
    print("Testing MCP Pipeline Server")
    print("=" * 60)
    print(f"\nConfigured servers: {list(servers.keys())}")
    print(f"Planner: {planner['server']} / {planner['model']}")

    async with Client(pipeline.mcp) as client:
        # Test 1: Get capabilities
        print("\n" + "=" * 60)
        print("Test 1: get_capabilities")
        print("=" * 60)
        caps = await client.call_tool("get_capabilities", {})
        print(caps)

        # Test 2: Auto pipeline (plan only, don't execute)
        print("\n" + "=" * 60)
        print("Test 2: auto_pipeline (plan only)")
        print("=" * 60)
        result = await client.call_tool("auto_pipeline", {
            "task": "Generate a haiku about programming",
            "execute": False
        })
        print(result)

        # Test 3: Auto pipeline (plan and execute)
        print("\n" + "=" * 60)
        print("Test 3: auto_pipeline (plan and execute)")
        print("=" * 60)
        result = await client.call_tool("auto_pipeline", {
            "task": "Generate a short joke about Python programming",
            "execute": True
        })
        print(result)


if __name__ == "__main__":
    asyncio.run(test())
