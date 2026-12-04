"""Call the local rehabilitation server through its selected MCP transport."""

import logging
import sys
from pathlib import Path

import anyio
import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client

from rehab_tools import SSE_URL

TOOL_NAMES = {"list_rehab_scales", "score_mrs", "score_rmi", "explain_shrm"}
logger = logging.getLogger(__name__)


class ObservedStream:
    """Record JSON-RPC envelopes at the MCP session boundary."""

    def __init__(self, stream, direction, trace):
        self.stream = stream
        self.direction = direction
        self.trace = trace

    async def __aenter__(self):
        await self.stream.__aenter__()
        return self

    async def __aexit__(self, *args):
        return await self.stream.__aexit__(*args)

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self.stream.__anext__()
        self.record(message)
        return message

    async def send(self, message):
        self.record(message)
        await self.stream.send(message)

    def record(self, message):
        if not isinstance(message, Exception) and len(self.trace) < 20:
            self.trace.append({
                "direction": self.direction,
                "message": message.message.model_dump(mode="json", by_alias=True, exclude_unset=True),
            })


def loopback_http_client(**options):
    return httpx.AsyncClient(trust_env=False, **options)


async def call_rehab(transport, tool, arguments):
    if transport == "stdio":
        command = StdioServerParameters(
            command=sys.executable, args=["-X", "utf8", str(Path(__file__).with_name("rehab_tools.py"))],
        )
        connection = stdio_client(command)
    else:
        connection = sse_client(SSE_URL, httpx_client_factory=loopback_http_client)

    trace = []
    try:
        with anyio.fail_after(12):
            async with connection as (read, write):
                async with ClientSession(
                    ObservedStream(read, "response", trace), ObservedStream(write, "request", trace),
                ) as session:
                    await session.initialize()
                    if tool == "list_rehab_scales":
                        listed = {item.name for item in (await session.list_tools()).tools}
                        if not TOOL_NAMES <= listed:
                            raise RuntimeError("The rehabilitation server returned an incomplete tool list")
                    result = await session.call_tool(tool, arguments)
        if result.isError:
            return {"status": "invalid", "message": "MCP-сервер отклонил параметры.", "trace": trace}
        if isinstance(result.structuredContent, dict):
            return {"status": "ok", "data": result.structuredContent, "trace": trace}
    except Exception:
        logger.warning("Local rehabilitation MCP call failed (%s, %s)", transport, tool, exc_info=True)
    return {"status": "unavailable", "message": "Локальный MCP-сервер недоступен.", "trace": trace}
