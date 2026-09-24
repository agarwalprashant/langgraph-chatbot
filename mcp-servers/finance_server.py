"""A local stdio MCP server for market data tools."""

import os
from collections.abc import Callable
from pathlib import Path

import requests
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP


load_dotenv(Path(__file__).resolve().parents[1] / ".env")

mcp = FastMCP("Finance Server")


def fetch_stock_price(
    symbol: str,
    api_key: str | None = None,
    request_get: Callable = requests.get,
) -> dict:
    """Fetch one Alpha Vantage GLOBAL_QUOTE response. Kept separate for tests."""
    api_key = api_key or os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        return {
            "error": (
                "Stock prices are unavailable because ALPHA_VANTAGE_API_KEY is not set. "
                "Add it to the project's .env file and restart Streamlit."
            )
        }

    try:
        response = request_get(
            "https://www.alphavantage.co/query",
            params={
                "function": "GLOBAL_QUOTE",
                "symbol": symbol.upper().strip(),
                "apikey": api_key,
            },
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as error:
        return {"error": f"Stock-price request failed: {error}"}

    quote = payload.get("Global Quote", {})
    if not quote:
        return {
            "error": payload.get("Note")
            or payload.get("Information")
            or payload.get("Error Message")
            or "No quote was returned for that ticker."
        }

    return {
        "symbol": quote.get("01. symbol", symbol.upper().strip()),
        "open": quote.get("02. open"),
        "high": quote.get("03. high"),
        "low": quote.get("04. low"),
        "price": quote.get("05. price"),
        "volume": quote.get("06. volume"),
        "latest_trading_day": quote.get("07. latest trading day"),
        "previous_close": quote.get("08. previous close"),
        "change": quote.get("09. change"),
        "change_percent": quote.get("10. change percent"),
        "source": "Alpha Vantage GLOBAL_QUOTE",
    }


@mcp.tool()
def get_stock_price(symbol: str) -> dict:
    """Get the latest available quote for one stock ticker. This is informational, not financial advice."""
    return fetch_stock_price(symbol)


if __name__ == "__main__":
    mcp.run(transport="stdio")
