import argparse
import json
import os
from typing import Any, Dict, Optional

import httpx
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP


load_dotenv()

BASE_URL = "https://www.alphavantage.co/query"
ALPHA_VANTAGE_API_KEY = "ALPHA_VANTAGE_API_KEY"

mcp = FastMCP("alpha-vantage")


def _get_api_key() -> str:
    api_key = os.getenv(ALPHA_VANTAGE_API_KEY)
    if not api_key:
        raise ValueError(f"{ALPHA_VANTAGE_API_KEY} is not set")
    return api_key


def _request(params: Dict[str, Any]) -> Dict[str, Any]:
    request_params = {**params, "apikey": _get_api_key()}

    with httpx.Client(timeout=30.0) as client:
        response = client.get(BASE_URL, params=request_params)
        response.raise_for_status()
        data = response.json()

    if "Error Message" in data:
        raise ValueError(data["Error Message"])
    if "Information" in data:
        raise ValueError(data["Information"])
    if "Note" in data:
        raise ValueError(data["Note"])

    return data


def _compact_statement(data: Dict[str, Any], limit: int = 4) -> Dict[str, Any]:
    return {
        "symbol": data.get("symbol"),
        "annualReports": data.get("annualReports", [])[:limit],
        "quarterlyReports": data.get("quarterlyReports", [])[:limit],
    }


@mcp.tool()
def company_overview(symbol: str) -> Dict[str, Any]:
    """Get company overview, valuation, dividend, profitability, and analyst metrics."""
    return _request({
        "function": "OVERVIEW",
        "symbol": symbol.upper(),
    })


@mcp.tool()
def income_statement(symbol: str, limit: int = 4) -> Dict[str, Any]:
    """Get annual and quarterly income statements for a stock symbol."""
    data = _request({
        "function": "INCOME_STATEMENT",
        "symbol": symbol.upper(),
    })
    return _compact_statement(data, limit)


@mcp.tool()
def balance_sheet(symbol: str, limit: int = 4) -> Dict[str, Any]:
    """Get annual and quarterly balance sheets for a stock symbol."""
    data = _request({
        "function": "BALANCE_SHEET",
        "symbol": symbol.upper(),
    })
    return _compact_statement(data, limit)


@mcp.tool()
def cash_flow(symbol: str, limit: int = 4) -> Dict[str, Any]:
    """Get annual and quarterly cash flow statements for a stock symbol."""
    data = _request({
        "function": "CASH_FLOW",
        "symbol": symbol.upper(),
    })
    return _compact_statement(data, limit)


@mcp.tool()
def daily_prices(symbol: str, outputsize: str = "compact") -> Dict[str, Any]:
    """Get daily adjusted historical prices for a stock symbol."""
    if outputsize not in {"compact", "full"}:
        raise ValueError("outputsize must be 'compact' or 'full'")

    return _request({
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": symbol.upper(),
        "outputsize": outputsize,
    })


@mcp.tool()
def news_sentiment(
    symbol: str,
    limit: int = 10,
    topics: Optional[str] = None,
) -> Dict[str, Any]:
    """Get recent ticker-related news and sentiment."""
    params = {
        "function": "NEWS_SENTIMENT",
        "tickers": symbol.upper(),
        "limit": max(1, min(limit, 50)),
        "sort": "LATEST",
    }

    if topics:
        params["topics"] = topics

    data = _request(params)
    return {
        "items": data.get("items"),
        "sentiment_score_definition": data.get("sentiment_score_definition"),
        "relevance_score_definition": data.get("relevance_score_definition"),
        "feed": data.get("feed", [])[:limit],
    }


def smoke_test(symbol: str) -> None:
    data = company_overview(symbol)
    preview = {
        "Symbol": data.get("Symbol"),
        "Name": data.get("Name"),
        "Sector": data.get("Sector"),
        "MarketCapitalization": data.get("MarketCapitalization"),
        "PERatio": data.get("PERatio"),
        "ProfitMargin": data.get("ProfitMargin"),
    }
    print(json.dumps(preview, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Alpha Vantage MCP server")
    parser.add_argument(
        "--smoke-test",
        metavar="SYMBOL",
        help="Call Alpha Vantage directly for one symbol and print a small response preview.",
    )
    args = parser.parse_args()

    if args.smoke_test:
        smoke_test(args.smoke_test)
        return

    mcp.run()


if __name__ == "__main__":
    main()
