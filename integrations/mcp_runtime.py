import asyncio
import httpx

from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import (
    create_connected_server_and_client_session
)

from integrations.financial_mcp.backend import FinancialBackend


def create_mcp_server(gateway_app):
    server = FastMCP("Financial Research Tools")

    def open_client():
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway_app),
            base_url="http://financial-gateway"
        )

    @server.tool()
    async def list_filings() -> dict:
        """List supported companies and fiscal years."""
        async with open_client() as client:
            return await FinancialBackend(client).list_filings()

    @server.tool()
    async def financial_query(
        question: str,
        tickers: list[str],
        years: list[int]
    ) -> dict:
        """Research SEC filings with supporting evidence."""
        async with open_client() as client:
            return await FinancialBackend(client).financial_query(
                question, tickers, years
            )

    return server


async def invoke_tool(gateway_app, tool_name, arguments):
    server = create_mcp_server(gateway_app)

    async with create_connected_server_and_client_session(
        server
    ) as session:

        tools = await session.list_tools()

        available = [tool.name for tool in tools.tools]

        if tool_name not in available:
            raise ValueError("Unknown MCP tool")

        result = await session.call_tool(
            tool_name,
            arguments=arguments
        )

        return {
            "discovered_tools": available,
            "response": result.model_dump(mode="json")
        }


def execute_tool(gateway_app, tool_name, arguments):
    return asyncio.run(
        invoke_tool(gateway_app, tool_name, arguments)
    )
