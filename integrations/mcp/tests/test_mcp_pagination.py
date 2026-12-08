# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

# Tool discovery against an MCP server that returns its tool listing across several pages (`tools/list` with
# `nextCursor`). The server runs in a subprocess on the real Streamable HTTP transport and is checked independently
# with the plain MCP SDK, so failures in the Haystack tests point at Haystack, not at the server or the SDK.

import json
import socket
import subprocess
import sys
import time
from typing import Any

import anyio
import pytest
from mcp import ClientSession, types
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel

from haystack_integrations.tools.mcp import MCPTool, MCPToolset, StreamableHttpServerInfo

pytestmark = pytest.mark.integration

ALL_TOOLS = ["add", "subtract", "multiply", "divide"]
SDK_TIMEOUT_SECONDS = 30

# A calculator MCP server with four tools, started as `python server.py PORT PAGE_SIZE`. With PAGE_SIZE > 0 it pages
# `tools/list`: page 1 holds add and subtract with cursor "page2", page 2 holds multiply and divide with no cursor.
# With PAGE_SIZE == 0 it returns one page. Only the listing is paged; tools are registered and called through the
# SDK's regular high-level server.
_PAGINATED_SERVER = """
import sys

from mcp import types

PORT, PAGE_SIZE = int(sys.argv[1]), int(sys.argv[2])
# Pages follow this order, not the order in which the SDK happens to list registered tools.
TOOL_ORDER = ("add", "subtract", "multiply", "divide")


def _page(tools, cursor):
    tools = sorted(tools, key=lambda tool: TOOL_ORDER.index(tool.name))
    if PAGE_SIZE == 0:
        return tools, None
    page = int(cursor.removeprefix("page")) if cursor else 1
    start = (page - 1) * PAGE_SIZE
    next_cursor = f"page{page + 1}" if start + PAGE_SIZE < len(tools) else None
    return tools[start : start + PAGE_SIZE], next_cursor


try:
    from mcp.server import MCPServer  # mcp v2
except ImportError:
    MCPServer = None

if MCPServer is not None:
    # v2: page the result of the regular `tools/list` handler in public request middleware.
    async def paginate_tool_listing(ctx, call_next):
        result = await call_next(ctx)
        if ctx.method != "tools/list":
            return result
        # The handler's result may already be serialized to a dict by the time it reaches middleware.
        listing = types.ListToolsResult.model_validate(result) if isinstance(result, dict) else result
        tools, next_cursor = _page(listing.tools, (ctx.params or {}).get("cursor"))
        return types.ListToolsResult(tools=tools, next_cursor=next_cursor)

    mcp = MCPServer("Paginated Calculator", middleware=[paginate_tool_listing])
    run_kwargs = {"host": "127.0.0.1", "port": PORT}
else:
    from mcp.server.fastmcp import FastMCP  # mcp v1

    mcp = FastMCP("Paginated Calculator", host="127.0.0.1", port=PORT)
    run_kwargs = {}


@mcp.tool()
def add(a: int, b: int) -> int:
    \"\"\"Add two numbers\"\"\"
    return a + b


@mcp.tool()
def subtract(a: int, b: int) -> int:
    \"\"\"Subtract b from a\"\"\"
    return a - b


@mcp.tool()
def multiply(a: int, b: int) -> int:
    \"\"\"Multiply two numbers\"\"\"
    return a * b


@mcp.tool()
def divide(a: int, b: int) -> float:
    \"\"\"Divide a by b\"\"\"
    return a / b


if MCPServer is None:
    # v1's FastMCP has no public hook for paging, and its low-level `list_tools` decorator cannot return a cursor,
    # so replace the registered `tools/list` handler through the private `_mcp_server` attribute.
    async def _list_tools(request):
        # Before a tool call, v1 also runs this handler with `request=None` to refresh its tool cache; answer that
        # internal call with every tool, so tools on later pages are found and validated like the others.
        if request is None:
            return types.ServerResult(types.ListToolsResult(tools=await mcp.list_tools()))
        tools, next_cursor = _page(await mcp.list_tools(), request.params.cursor if request.params else None)
        return types.ServerResult(types.ListToolsResult(tools=tools, nextCursor=next_cursor))

    mcp._mcp_server.request_handlers[types.ListToolsRequest] = _list_tools

mcp.run(transport="streamable-http", **run_kwargs)
"""


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


@pytest.fixture
def paginated_mcp_server(tmp_path):
    """
    Factory fixture that starts the calculator server in a subprocess and returns its Streamable HTTP URL.

    Call it with the number of tools per `tools/list` page; 0 disables pagination. Server output goes to a log file
    in `tmp_path` and is included in the error when the server fails to start.
    """
    script_path = tmp_path / "paginated_server.py"
    script_path.write_text(_PAGINATED_SERVER, encoding="utf-8")
    servers: list[subprocess.Popen] = []

    def _start(page_size: int = 2) -> str:
        # The port can still be taken before the server binds it; the calculator fixture in conftest.py accepts the
        # same race.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        log_path = tmp_path / f"server_{len(servers)}.log"
        # The subprocess keeps its own descriptor for the log, so the parent can close it right away.
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, str(script_path), str(port), str(page_size)], stdout=log, stderr=subprocess.STDOUT
            )
        servers.append(process)

        deadline = time.monotonic() + 30
        while True:
            if process.poll() is not None:
                output = log_path.read_text(encoding="utf-8")
                message = f"Paginated MCP server process exited early (code {process.returncode}):\n{output}"
                raise RuntimeError(message)
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    break
            except OSError as e:
                if time.monotonic() > deadline:
                    output = log_path.read_text(encoding="utf-8")
                    message = f"Paginated MCP server did not start listening on port {port} within 30s:\n{output}"
                    raise TimeoutError(message) from e
                time.sleep(0.2)

        return f"http://127.0.0.1:{port}/mcp"

    yield _start

    # Stop every server even if stopping one fails, then report the first failure.
    errors: list[Exception] = []
    for process in servers:
        try:
            _stop(process)
        except (OSError, subprocess.SubprocessError) as e:
            errors.append(e)
    if errors:
        raise errors[0]


@pytest.fixture
def closing(paginated_mcp_server):  # noqa: ARG001
    """
    Registers MCP tools and toolsets to close after the test.

    Depends on `paginated_mcp_server` so that pytest always closes Haystack's connections before it stops the servers,
    whatever order a test lists its fixtures in.
    """
    components: list[MCPTool | MCPToolset] = []

    def _register(component):
        components.append(component)
        return component

    yield _register

    for component in components:
        component.close()


def _wire(model: BaseModel) -> dict[str, Any]:
    """Protocol field names (`nextCursor`, `isError`) are the same in SDK v1 and v2, unlike the attribute names."""
    return model.model_dump(by_alias=True)


async def _with_sdk_session(url: str, operation):
    """Runs `operation(session)` on an initialized plain-SDK session, bounded so a misbehaving server cannot hang."""
    with anyio.fail_after(SDK_TIMEOUT_SECONDS):
        async with streamable_http_client(url) as (read, write, *_):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await operation(session)


async def _list_both_pages(session: ClientSession) -> tuple[types.ListToolsResult, types.ListToolsResult]:
    first_page = await session.list_tools()
    cursor = _wire(first_page)["nextCursor"]

    assert cursor == "page2"

    second_page = await session.list_tools(params=types.PaginatedRequestParams(cursor=cursor))
    return first_page, second_page


def _invoke(tool: MCPTool, **kwargs) -> str:
    result = json.loads(tool.invoke(**kwargs))
    assert not result["isError"]
    return result["content"][0]["text"]


class TestPaginatedToolDiscovery:
    def test_sdk_retrieves_paginated_tools(self, paginated_mcp_server):
        """Control: the server pages its tool listing correctly and the plain SDK can follow the cursor."""
        url = paginated_mcp_server(page_size=2)

        first_page, second_page = anyio.run(_with_sdk_session, url, _list_both_pages)

        assert [tool.name for tool in first_page.tools] == ["add", "subtract"]
        assert _wire(first_page)["nextCursor"] == "page2"
        assert [tool.name for tool in second_page.tools] == ["multiply", "divide"]
        assert _wire(second_page)["nextCursor"] is None

    def test_sdk_invokes_tool_from_second_page(self, paginated_mcp_server):
        """Control: a tool listed only on the second page works when called directly through the SDK."""
        url = paginated_mcp_server(page_size=2)

        async def discover_and_call(session: ClientSession) -> types.CallToolResult:
            _, second_page = await _list_both_pages(session)
            assert "multiply" in [tool.name for tool in second_page.tools]
            return await session.call_tool("multiply", arguments={"a": 6, "b": 7})

        result = _wire(anyio.run(_with_sdk_session, url, discover_and_call))

        assert not result["isError"]
        assert result["content"][0]["text"] == "42"

    def test_toolset_discovers_all_paginated_tools(self, paginated_mcp_server, closing):
        url = paginated_mcp_server(page_size=2)
        toolset = closing(MCPToolset(server_info=StreamableHttpServerInfo(url=url), eager_connect=False))

        toolset.warm_up()

        # Sorted lists rather than sets, so a page fetched twice shows up as duplicate tools.
        assert sorted(tool.name for tool in toolset) == sorted(ALL_TOOLS)

    @pytest.mark.parametrize(
        "tool_names",
        [
            pytest.param(["add"], id="first-page"),
            pytest.param(["multiply"], id="second-page"),
            pytest.param(["add", "divide"], id="across-pages"),
        ],
    )
    def test_toolset_filters_paginated_tools(self, paginated_mcp_server, closing, tool_names):
        url = paginated_mcp_server(page_size=2)
        toolset = closing(
            MCPToolset(server_info=StreamableHttpServerInfo(url=url), tool_names=tool_names, eager_connect=False)
        )

        toolset.warm_up()

        assert sorted(tool.name for tool in toolset) == sorted(tool_names)

    @pytest.mark.parametrize(
        ("tool_name", "expected"),
        [
            pytest.param("add", "13", id="first-page"),
            pytest.param("multiply", "42", id="second-page"),
        ],
    )
    def test_paginated_tool_initializes_and_runs(self, paginated_mcp_server, closing, tool_name, expected):
        url = paginated_mcp_server(page_size=2)
        tool = closing(MCPTool(name=tool_name, server_info=StreamableHttpServerInfo(url=url), eager_connect=False))

        tool.warm_up()

        assert _invoke(tool, a=6, b=7) == expected

    def test_toolset_discovers_non_paginated_tools(self, paginated_mcp_server, closing):
        url = paginated_mcp_server(page_size=0)
        toolset = closing(MCPToolset(server_info=StreamableHttpServerInfo(url=url), eager_connect=False))

        toolset.warm_up()

        assert sorted(tool.name for tool in toolset) == sorted(ALL_TOOLS)
