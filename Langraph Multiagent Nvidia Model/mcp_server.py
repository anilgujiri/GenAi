import json
from mcp.server.fastmcp import FastMCP
from tools import search_tool, weather_tool, webscrape_tool

mcp = FastMCP("Tools Server")


@mcp.tool()
def search(query: str) -> str:
    """Search the internet for recent information."""
    results = search_tool(query)
    return json.dumps(results)          # list of dicts → string


@mcp.tool()
def weather(city: str) -> str:
    """Get current weather for a city."""
    result = weather_tool(city)
    return json.dumps(result)           # dict → string


@mcp.tool()
def scrape(url: str) -> str:
    """Scrape text content from a webpage."""
    return webscrape_tool(url)          # already returns string


if __name__ == "__main__":
    print("MCP tool server started")
    mcp.run(transport="sse")            # use SSE for HTTP-based clients