"""An MCP server, so an AI assistant can ask the same three questions: school-no2-mcp"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import __version__, tool

server = MCPServer(
    "school-no2-england",
    version=__version__,
    instructions="Modelled nitrogen dioxide at schools in England for 2024, from open data. It is an estimate with a range, not a "
    "measurement: always give the range, and say a diffusion tube is needed to be sure. Never guess a school or a location.",
)


def _ask(question, *args) -> dict:
    """Pass the reason on, so the assistant can put it right instead of guessing."""
    try:
        return question(*args)
    except tool.NotFound as e:
        raise ToolError(str(e)) from e


@server.tool()
def school_no2(query: str, council: str | None = None) -> dict:
    """NO2 at one school in England, by name, postcode or URN, with the likely range and how much comes from nearby main roads."""
    return _ask(tool.school, query, council)


@server.tool()
def council_schools_no2(council: str, top: int = 10) -> dict:
    """The schools in an English council area with the highest NO2, and how many are likely above the WHO and legal limits."""
    return _ask(tool.council, council, top)


@server.tool()
def place_no2(x: float, y: float) -> dict:
    """NO2 at any spot in England (easting and northing, or latitude and longitude) and how it falls away from the nearest main road."""
    return _ask(tool.place, x, y)


def main():
    server.run()


if __name__ == "__main__":
    main()
