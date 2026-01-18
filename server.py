"""
MCP Pipeline Server - Chain multiple MCP tool servers together.

This server acts as an orchestrator that connects to multiple downstream
MCP servers and provides a "pipeline" tool to chain their inputs/outputs.

Uses FastMCP for a clean, Pythonic implementation.
"""

import asyncio
import json
import re
from typing import Any
from fastmcp import FastMCP, Client
from fastmcp.client.transports import StdioTransport
from pydantic import BaseModel, Field


class PipelineStep(BaseModel):
    """A single step in the pipeline."""

    id: str = Field(
        description="Unique identifier for this step (used for variable interpolation)"
    )
    server: str = Field(description="Name of the downstream MCP server to use")
    tool: str = Field(description="Name of the tool to call on that server")
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments to pass to the tool. Use $prev_output or $<step_id>_output for interpolation",
    )


class PipelineRequest(BaseModel):
    """Request to execute a pipeline of tool calls."""

    steps: list[PipelineStep] = Field(description="List of steps to execute in order")
    stop_on_error: bool = Field(
        default=True, description="Whether to stop execution on first error"
    )


class StepResult(BaseModel):
    """Result of a single pipeline step."""

    step_id: str
    status: str  # "success" or "error"
    output: Any = None
    error: str | None = None


class PipelineResult(BaseModel):
    """Result of the entire pipeline execution."""

    success: bool
    results: list[StepResult]
    final_output: Any = None


class MCPPipelineServer:
    """
    An MCP server that orchestrates multiple downstream MCP servers,
    allowing you to chain tool calls together in a pipeline.
    """

    def __init__(
        self,
        name: str = "MCP Pipeline",
        planner_server: str = "ollama",
        planner_model: str = "llama3.1:8b",
    ):
        self.mcp = FastMCP(name)
        self.downstream_configs: dict[str, dict] = {}
        self.step_outputs: dict[str, Any] = {}
        self.planner_server = (
            planner_server  # Which server to use for auto_pipeline planning
        )
        self.planner_model = planner_model  # Which model to use for planning

        self._register_tools()

    def _register_tools(self):
        """Register all tools with the MCP server."""

        @self.mcp.tool
        async def pipeline(steps: list[dict], stop_on_error: bool = True) -> dict:
            """
            Execute a pipeline of MCP tool calls, chaining outputs from one step to the next.

            Each step can reference previous outputs using variable interpolation:
            - $prev_output: The output from the immediately previous step
            - $<step_id>_output: The output from a specific step by its ID

            Args:
                steps: List of step dicts, each with id, server, tool, and arguments
                stop_on_error: Whether to stop execution on first error (default: True)

            Example:
                pipeline(
                    steps=[
                        {"id": "search", "server": "rag", "tool": "similarity_search", "arguments": {"query": "how to process data"}},
                        {"id": "summarize", "server": "ollama", "tool": "ollama_generate", "arguments": {"prompt": "Summarize: $search_output"}}
                    ],
                    stop_on_error=True
                )

                Returns:
                {
                    "success": true,
                    "results": [
                        {"step_id": "search", "status": "success", "output": "Document about data processing..."},
                        {"step_id": "summarize", "status": "success", "output": "This document explains..."}
                    ],
                    "final_output": "This document explains..."
                }
            """
            request = PipelineRequest(
                steps=[PipelineStep(**s) for s in steps], stop_on_error=stop_on_error
            )
            result = await self.execute_pipeline(request)
            return result.model_dump()

        @self.mcp.tool
        async def list_servers() -> dict:
            """
            List all configured downstream MCP servers.

            Returns a list of server names and their configurations (with sensitive info redacted).

            Example:
                list_servers()

                Returns:
                {
                    "servers": ["ollama", "rag", "weather"],
                    "configs": {
                        "ollama": {"command": "python", "args": ["-m", "ollama_mcp"]},
                        "rag": {"path": "rag_server.py"},
                        "weather": {"url": "https://weather.example.com/mcp"}
                    }
                }
            """
            return {
                "servers": list(self.downstream_configs.keys()),
                "configs": {
                    name: self._safe_config(cfg)
                    for name, cfg in self.downstream_configs.items()
                },
            }

        @self.mcp.tool
        async def list_server_tools(server: str) -> dict:
            """
            List all tools available on a specific downstream server.

            Args:
                server: Name of the downstream server to query

            Example:
                list_server_tools(server="ollama")

                Returns:
                {
                    "server": "ollama",
                    "tools": [
                        {"name": "ollama_generate", "description": "Generate text using Ollama"},
                        {"name": "ollama_chat", "description": "Chat with an Ollama model"}
                    ]
                }
            """
            if server not in self.downstream_configs:
                return {"error": f"Server '{server}' not configured"}

            try:
                transport = self._make_transport(self.downstream_configs[server])
                async with Client(transport) as client:
                    tools = await client.list_tools()
                    return {
                        "server": server,
                        "tools": [
                            {"name": t.name, "description": t.description}
                            for t in tools
                        ],
                    }
            except Exception as e:
                return {"error": str(e)}

        @self.mcp.tool
        async def call_single(
            server: str, tool: str, arguments: dict | None = None
        ) -> dict:
            """
            Call a single tool on a downstream server.
            Useful for testing individual tools before building pipelines.

            Args:
                server: Name of the downstream server
                tool: Name of the tool to call on that server
                arguments: Optional dict of arguments to pass to the tool

            Example:
                call_single(
                    server="ollama",
                    tool="ollama_generate",
                    arguments={"prompt": "Hello, world!", "model": "llama3.1:8b"}
                )

                Returns:
                {
                    "status": "success",
                    "output": "Hello! How can I help you today?"
                }
            """
            if server not in self.downstream_configs:
                return {"error": f"Server '{server}' not configured"}

            try:
                transport = self._make_transport(self.downstream_configs[server])
                async with Client(transport) as client:
                    result = await client.call_tool(tool, arguments or {})
                    return {
                        "status": "success",
                        "output": self._extract_content(result),
                    }
            except Exception as e:
                return {"status": "error", "error": str(e)}

        @self.mcp.tool
        async def auto_pipeline(
            task: str, model: str | None = None, execute: bool = True
        ) -> dict:
            """
            Automatically construct and optionally execute a pipeline using an LLM.

            This tool:
            1. Gathers all available servers and their tools
            2. Asks an LLM to design a pipeline for your task
            3. Optionally executes the generated pipeline

            Args:
                task: Natural language description of what you want to accomplish
                model: Override the default planner model (e.g., "llama3.1:8b")
                execute: If True, execute the pipeline. If False, just return the plan.

            Example:
                auto_pipeline(
                    task="Search for information about error handling and summarize it",
                    model="llama3.1:8b",
                    execute=True
                )

                Returns:
                {
                    "task": "Search for information about error handling and summarize it",
                    "planned_steps": [
                        {"id": "search", "server": "rag", "tool": "similarity_search", "arguments": {"query": "error handling"}},
                        {"id": "summarize", "server": "ollama", "tool": "ollama_generate", "arguments": {"prompt": "Summarize: $search_output"}}
                    ],
                    "execution": {
                        "success": true,
                        "results": [...],
                        "final_output": "Error handling involves..."
                    }
                }
            """
            return await self._auto_pipeline(task, model, execute)

        @self.mcp.tool
        async def get_capabilities() -> dict:
            """
            Get a summary of all available servers and their tools.
            Useful for understanding what the pipeline can do.

            Example:
                get_capabilities()

                Returns:
                {
                    "ollama": {
                        "tools": [
                            {
                                "name": "ollama_generate",
                                "description": "Generate text using Ollama",
                                "parameters": {"properties": {"prompt": {"type": "string"}}}
                            }
                        ]
                    },
                    "rag": {
                        "tools": [
                            {
                                "name": "similarity_search",
                                "description": "Search for similar documents",
                                "parameters": {"properties": {"query": {"type": "string"}}}
                            }
                        ]
                    }
                }
            """
            return await self._gather_capabilities()

    def _safe_config(self, config: Any) -> dict:
        """Return a config dict with sensitive info redacted."""
        if isinstance(config, str):
            return {"path": config}
        if not isinstance(config, dict):
            return {"type": str(type(config))}
        safe = {}
        for key, value in config.items():
            if key.lower() in ("password", "secret", "token", "api_key"):
                safe[key] = "***REDACTED***"
            else:
                safe[key] = value
        return safe

    def _make_transport(self, config: Any) -> Any:
        """Convert a config to a transport that FastMCP Client can use."""
        if isinstance(config, str):
            # It's a script path or URL
            if config.startswith("http://") or config.startswith("https://"):
                return config  # HTTP URL, Client handles this directly
            else:
                # Python script path
                return StdioTransport(command="python", args=[config])
        elif isinstance(config, dict):
            # Command-based config
            if "command" in config:
                return StdioTransport(
                    command=config["command"],
                    args=config.get("args", []),
                    env=config.get("env"),
                    cwd=config.get("cwd"),
                )
            elif "url" in config:
                return config["url"]
        # Return as-is (might be a FastMCP instance or Transport)
        return config

    def add_server(self, name: str, config: dict):
        """
        Add a downstream MCP server configuration.

        Config can be:
        - {"url": "https://example.com/mcp"} for HTTP servers
        - {"command": "python", "args": ["server.py"]} for stdio servers
        - {"command": "npx", "args": ["-y", "some-mcp-server"]} for npx servers
        """
        self.downstream_configs[name] = config

    def add_server_script(self, name: str, script_path: str):
        """Add a downstream server that runs as a Python script."""
        self.downstream_configs[name] = script_path

    def add_server_url(self, name: str, url: str):
        """Add a downstream server accessible via HTTP."""
        self.downstream_configs[name] = url

    def add_server_command(
        self, name: str, command: str, args: list[str] | None = None
    ):
        """Add a downstream server that runs via a command."""
        self.downstream_configs[name] = {"command": command, "args": args or []}

    def interpolate_value(self, value: Any) -> Any:
        """
        Recursively interpolate variables in a value.

        Supports:
        - $prev_output: Output from the previous step
        - $<step_id>_output: Output from a specific step
        """
        if isinstance(value, str):
            # Handle $prev_output
            if "$prev_output" in value:
                prev = self.step_outputs.get("_prev", "")
                if value == "$prev_output":
                    return prev
                value = value.replace("$prev_output", self._stringify(prev))

            # Handle $<step_id>_output patterns
            pattern = r"\$(\w+)_output"
            matches = list(re.finditer(pattern, value))
            for match in matches:
                step_id = match.group(1)
                if step_id in self.step_outputs:
                    output = self.step_outputs[step_id]
                    placeholder = f"${step_id}_output"
                    if value == placeholder:
                        return output
                    value = value.replace(placeholder, self._stringify(output))

            return value

        elif isinstance(value, dict):
            return {k: self.interpolate_value(v) for k, v in value.items()}

        elif isinstance(value, list):
            return [self.interpolate_value(v) for v in value]

        return value

    def _stringify(self, value: Any) -> str:
        """Convert a value to string for interpolation."""
        if isinstance(value, str):
            return value
        return json.dumps(value)

    def _extract_content(self, result: Any) -> Any:
        """Extract content from an MCP tool result."""
        if hasattr(result, "content") and result.content:
            contents = []
            for item in result.content:
                if hasattr(item, "text"):
                    contents.append(item.text)
                elif hasattr(item, "data"):
                    contents.append(item.data)
                else:
                    contents.append(str(item))
            return contents[0] if len(contents) == 1 else contents
        return str(result)

    async def execute_pipeline(self, request: PipelineRequest) -> PipelineResult:
        """Execute a pipeline of tool calls."""
        self.step_outputs = {}
        results: list[StepResult] = []
        final_output = None
        success = True

        for step in request.steps:
            step_result = await self._execute_step(step)
            results.append(step_result)

            if step_result.status == "success":
                self.step_outputs[step.id] = step_result.output
                self.step_outputs["_prev"] = step_result.output
                final_output = step_result.output
            else:
                success = False
                if request.stop_on_error:
                    break

        return PipelineResult(
            success=success, results=results, final_output=final_output
        )

    async def _execute_step(self, step: PipelineStep) -> StepResult:
        """Execute a single pipeline step."""
        if step.server not in self.downstream_configs:
            return StepResult(
                step_id=step.id,
                status="error",
                error=f"Server '{step.server}' not configured",
            )

        try:
            # Interpolate variables in arguments
            interpolated_args = self.interpolate_value(step.arguments)

            config = self.downstream_configs[step.server]
            transport = self._make_transport(config)
            async with Client(transport) as client:
                result = await client.call_tool(step.tool, interpolated_args)
                output = self._extract_content(result)

                return StepResult(step_id=step.id, status="success", output=output)

        except Exception as e:
            return StepResult(step_id=step.id, status="error", error=str(e))

    async def _gather_capabilities(self) -> dict:
        """Gather all available servers and their tools."""
        capabilities = {}

        for server_name, config in self.downstream_configs.items():
            try:
                transport = self._make_transport(config)
                async with Client(transport) as client:
                    tools = await client.list_tools()
                    capabilities[server_name] = {
                        "tools": [
                            {
                                "name": t.name,
                                "description": t.description or "No description",
                                "parameters": (
                                    t.inputSchema if hasattr(t, "inputSchema") else {}
                                ),
                            }
                            for t in tools
                        ]
                    }
            except Exception as e:
                capabilities[server_name] = {"error": str(e)}

        return capabilities

    async def _auto_pipeline(
        self, task: str, model: str | None = None, execute: bool = True
    ) -> dict:
        """
        Use an LLM to construct a pipeline for the given task.
        """
        # Check if planner server is configured
        if self.planner_server not in self.downstream_configs:
            return {
                "error": f"Planner server '{self.planner_server}' not configured. "
                f"Available servers: {list(self.downstream_configs.keys())}"
            }

        # Gather capabilities from all servers
        capabilities = await self._gather_capabilities()

        # Build the prompt for the LLM
        prompt = self._build_planner_prompt(task, capabilities)

        # Call the planner LLM
        try:
            planner_model = model or self.planner_model
            config = self.downstream_configs[self.planner_server]
            transport = self._make_transport(config)

            async with Client(transport) as client:
                # Try ollama_generate first, fall back to generate
                try:
                    result = await client.call_tool(
                        "ollama_generate",
                        {"prompt": prompt, "model": planner_model, "context": 8192},
                    )
                except Exception:
                    # Try generic generate tool
                    result = await client.call_tool(
                        "generate", {"prompt": prompt, "model": planner_model}
                    )

                llm_response = self._extract_content(result)

        except Exception as e:
            return {"error": f"Failed to call planner LLM: {str(e)}"}

        # Parse the pipeline from the LLM response
        try:
            pipeline_steps = self._parse_pipeline_from_response(llm_response)
        except Exception as e:
            return {
                "error": f"Failed to parse pipeline from LLM response: {str(e)}",
                "llm_response": llm_response,
            }

        result = {
            "task": task,
            "planned_steps": pipeline_steps,
            "llm_response": llm_response,
        }

        # Execute if requested
        if execute and pipeline_steps:
            request = PipelineRequest(
                steps=[PipelineStep(**s) for s in pipeline_steps], stop_on_error=True
            )
            execution_result = await self.execute_pipeline(request)
            result["execution"] = execution_result.model_dump()

        return result

    def _build_planner_prompt(self, task: str, capabilities: dict) -> str:
        """Build the prompt for the planner LLM."""
        # Format capabilities nicely
        caps_text = ""
        for server_name, server_caps in capabilities.items():
            if "error" in server_caps:
                caps_text += (
                    f"\n## Server: {server_name}\nError: {server_caps['error']}\n"
                )
            else:
                caps_text += f"\n## Server: {server_name}\nTools:\n"
                for tool in server_caps.get("tools", []):
                    caps_text += f"  - {tool['name']}: {tool['description']}\n"
                    if tool.get("parameters"):
                        params = tool["parameters"]
                        if isinstance(params, dict) and "properties" in params:
                            for param_name, param_info in params["properties"].items():
                                param_desc = param_info.get("description", "")
                                param_type = param_info.get("type", "any")
                                caps_text += f"      - {param_name} ({param_type}): {param_desc}\n"

        return f"""You are a pipeline orchestrator. Your job is to create a pipeline of tool calls to accomplish a task.

AVAILABLE SERVERS AND TOOLS:
{caps_text}

TASK: {task}

Create a pipeline to accomplish this task. You MUST respond with a valid JSON array of steps.
Each step must have:
- "id": A unique identifier for the step (used for variable references)
- "server": The server name to use
- "tool": The tool name to call
- "arguments": An object with the tool's arguments

You can reference outputs from previous steps using:
- $prev_output: The output from the immediately previous step
- $<step_id>_output: The output from a specific step by its ID

IMPORTANT: Respond ONLY with a JSON array. No explanation, no markdown, just the JSON.

Example response format:
[
  {{"id": "step1", "server": "rag", "tool": "similarity_search", "arguments": {{"query": "example"}}}},
  {{"id": "step2", "server": "ollama", "tool": "ollama_generate", "arguments": {{"prompt": "Analyze: $step1_output"}}}}
]

Your pipeline JSON:"""

    def _parse_pipeline_from_response(self, response: Any) -> list[dict]:
        """Parse the pipeline JSON from the LLM response."""
        # Handle response that might be wrapped in a dict
        if isinstance(response, dict):
            if "response" in response:
                response = response["response"]
            else:
                response = json.dumps(response)

        # If it's a string that looks like JSON object, try to parse and extract "response"
        if isinstance(response, str):
            response = response.strip()
            if response.startswith("{"):
                try:
                    parsed_obj = json.loads(response)
                    if isinstance(parsed_obj, dict) and "response" in parsed_obj:
                        response = parsed_obj["response"]
                except json.JSONDecodeError:
                    pass

        # Now response should be a string containing the actual pipeline JSON
        if isinstance(response, str):
            response = response.strip()

        # Try direct parse first
        try:
            parsed = json.loads(response)
            if isinstance(parsed, list):
                return parsed
            elif isinstance(parsed, dict) and "steps" in parsed:
                return parsed["steps"]
        except json.JSONDecodeError:
            pass

        # Try to extract JSON array from markdown code blocks
        import re

        json_match = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", response)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # Try to find a JSON array anywhere in the response
        array_match = re.search(r"\[[\s\S]*\]", response)
        if array_match:
            try:
                return json.loads(array_match.group(0))
            except json.JSONDecodeError:
                pass

        raise ValueError(
            f"Could not parse JSON pipeline from response: {response[:500]}..."
        )

    def run(self):
        """Run the MCP server."""
        self.mcp.run()


# Default instance for simple usage
def create_pipeline_server(
    servers: dict[str, Any] | None = None,
    planner_server: str = "ollama",
    planner_model: str = "llama3.1:8b",
) -> MCPPipelineServer:
    """
    Create a pipeline server with optional pre-configured downstream servers.

    Args:
        servers: Dict mapping server names to their configurations.
                 Values can be URLs, script paths, or config dicts.
        planner_server: Name of the server to use for auto_pipeline planning.
        planner_model: Model to use for planning (default: llama3.1:8b).

    Example:
        server = create_pipeline_server({
            "rag": "rag_server.py",
            "ollama": {"command": "python", "args": ["-m", "ollama_mcp"]},
            "weather": "https://weather.example.com/mcp"
        })
        server.run()
    """
    pipeline = MCPPipelineServer(
        planner_server=planner_server, planner_model=planner_model
    )

    if servers:
        for name, config in servers.items():
            if isinstance(config, str):
                if config.startswith("http://") or config.startswith("https://"):
                    pipeline.add_server_url(name, config)
                else:
                    pipeline.add_server_script(name, config)
            elif isinstance(config, dict):
                pipeline.add_server(name, config)

    return pipeline


def main():
    """CLI entry point for the MCP Pipeline Server."""
    import argparse

    parser = argparse.ArgumentParser(
        description="MCP Pipeline Server - Chain multiple MCP servers together"
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default=None,
        help="Model for the planner, e.g., 'llama3.1:8b', 'mistral:7b' (default: from config)",
    )

    args = parser.parse_args()

    # Load config
    from config import get_server_config, get_planner_config

    servers = get_server_config()
    print("Loaded server configurations:", list(servers.keys()))
    planner_config = get_planner_config()

    planner_server = planner_config.get("server", "ollama")
    planner_model = args.model or planner_config.get("model", "llama3.1:8b")

    # Create and run server
    pipeline = create_pipeline_server(
        servers=servers, planner_server=planner_server, planner_model=planner_model
    )

    print(f"MCP Pipeline Server | Planner: {planner_model}")
    pipeline.run()


if __name__ == "__main__":
    main()
