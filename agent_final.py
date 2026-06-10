import asyncio
import json
import os
import sqlite3
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import TypedDict, List, Dict, Any, Optional

import pandas as pd
import requests
import yfinance as yf
import ta
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END


load_dotenv()

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

groq_api_key = os.getenv("GROQ_API_KEY")
llm = None

if groq_api_key:
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.2,
        api_key=groq_api_key,
    )
else:
    logger.warning("GROQ_API_KEY is not set. Final report will use a local fallback summary.")


DB_NAME = "stock_recommendations.db"


class StockAgentState(TypedDict):
    user_request: str
    preferences: Dict[str, Any]
    universe: List[str]
    market_data: Dict[str, Any]
    scored_stocks: Dict[str, Any]
    mcp_enrichment: Dict[str, Any]
    final_report: str


DEFAULT_WEIGHTS = {
    "fundamental": 0.50,
    "technical": 0.30,
    "news": 0.20,
}


SECTOR_ALIASES = {
    "Technology": ["technology", "tech", "software", "ai", "semiconductor", "chip", "cloud"],
    "Healthcare": ["healthcare", "health care", "pharma", "biotech", "medical"],
    "Financial Services": ["financial", "finance", "bank", "banks", "insurance"],
    "Consumer Defensive": ["defensive", "staples", "consumer staples"],
    "Consumer Cyclical": ["consumer", "retail", "ecommerce", "e-commerce"],
    "Energy": ["energy", "oil", "gas"],
    "Industrials": ["industrial", "industrials", "manufacturing"],
    "Utilities": ["utility", "utilities"],
    "Real Estate": ["real estate", "reit", "reits"],
    "Communication Services": ["communication", "media", "telecom"],
}


def init_db():
    logger.info("Initializing SQLite DB: %s", DB_NAME)
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_date TEXT,
            user_request TEXT,
            ticker TEXT,
            company_name TEXT,
            sector TEXT,
            industry TEXT,
            final_score REAL,
            fundamental_score REAL,
            technical_score REAL,
            news_score REAL,
            rating TEXT,
            current_price REAL,
            pe_ratio REAL,
            profit_margin REAL,
            return_on_equity REAL,
            revenue_growth REAL,
            debt_to_equity REAL,
            focus TEXT,
            headlines TEXT,
            notes TEXT
        )
    """)

    existing_columns = {
        row[1]
        for row in cur.execute("PRAGMA table_info(recommendations)").fetchall()
    }
    migrations = {
        "user_request": "TEXT",
        "sector": "TEXT",
        "industry": "TEXT",
        "fundamental_score": "REAL",
        "technical_score": "REAL",
        "news_score": "REAL",
        "pe_ratio": "REAL",
        "profit_margin": "REAL",
        "return_on_equity": "REAL",
        "revenue_growth": "REAL",
        "debt_to_equity": "REAL",
        "focus": "TEXT",
        "headlines": "TEXT",
    }

    for column, column_type in migrations.items():
        if column not in existing_columns:
            cur.execute(f"ALTER TABLE recommendations ADD COLUMN {column} {column_type}")

    conn.commit()
    conn.close()


def save_recommendations(scored_stocks, user_request=""):
    logger.info("Saving %d recommendations to DB", len(scored_stocks))
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    for ticker, data in scored_stocks.items():
        cur.execute("""
            INSERT INTO recommendations (
                run_date,
                user_request,
                ticker,
                company_name,
                sector,
                industry,
                final_score,
                fundamental_score,
                technical_score,
                news_score,
                rating,
                current_price,
                pe_ratio,
                profit_margin,
                return_on_equity,
                revenue_growth,
                debt_to_equity,
                focus,
                headlines,
                notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(),
            user_request,
            ticker,
            data.get("name"),
            data.get("sector"),
            data.get("industry"),
            data.get("final_score"),
            data.get("fundamental_score"),
            data.get("technical_score"),
            data.get("news_score"),
            data.get("rating"),
            data.get("current_price"),
            data.get("pe_ratio"),
            data.get("profit_margin"),
            data.get("return_on_equity"),
            data.get("revenue_growth"),
            data.get("debt_to_equity"),
            data.get("focus"),
            " | ".join(data.get("headlines", [])),
            data.get("summary")
        ))

    conn.commit()
    conn.close()


def parse_user_preferences(user_request: str) -> Dict[str, Any]:
    request = user_request.lower()
    weights = DEFAULT_WEIGHTS.copy()
    filters = {
        "sectors": [],
        "profitable_only": False,
        "low_debt": False,
        "reasonable_valuation": False,
        "positive_growth": False,
        "large_cap_only": False,
    }
    focus = []

    if any(term in request for term in ["growth", "growing", "revenue growth", "fast growing"]):
        focus.append("growth")
        filters["positive_growth"] = True
        weights.update({"fundamental": 0.55, "technical": 0.25, "news": 0.20})

    if any(term in request for term in ["value", "undervalued", "cheap", "low pe", "low p/e"]):
        focus.append("value")
        filters["reasonable_valuation"] = True
        weights.update({"fundamental": 0.60, "technical": 0.25, "news": 0.15})

    if any(term in request for term in ["profitable", "profitability", "high margin", "margin"]):
        focus.append("profitability")
        filters["profitable_only"] = True
        weights.update({"fundamental": 0.65, "technical": 0.20, "news": 0.15})

    if any(term in request for term in ["low debt", "low risk", "safer", "safe", "stable"]):
        focus.append("quality")
        filters["low_debt"] = True
        weights.update({"fundamental": 0.65, "technical": 0.25, "news": 0.10})

    if any(term in request for term in ["momentum", "technical", "trend", "trending"]):
        focus.append("momentum")
        weights.update({"fundamental": 0.35, "technical": 0.45, "news": 0.20})

    if any(term in request for term in ["news", "sentiment", "headline", "headlines"]):
        focus.append("sentiment")
        weights.update({"fundamental": 0.40, "technical": 0.25, "news": 0.35})

    if any(term in request for term in ["large cap", "blue chip", "blue-chip", "mega cap", "megacap"]):
        focus.append("large_cap")
        filters["large_cap_only"] = True

    for sector, aliases in SECTOR_ALIASES.items():
        if any(alias in request for alias in aliases):
            filters["sectors"].append(sector)

    # Normalize after updates in case future edits make the weights drift.
    total_weight = sum(weights.values())
    weights = {key: round(value / total_weight, 2) for key, value in weights.items()}

    preferences = {
        "focus": focus or ["balanced"],
        "filters": filters,
        "weights": weights,
    }

    logger.info("Parsed user preferences: %s", preferences)
    return preferences


@lru_cache(maxsize=1)
def get_sp500_tickers():
    # Prepare metadata for logging in case of failure
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    page_title = None
    status = None
    txt_len = 0

    # Use requests with a browser user-agent to avoid simple bot blocks (HTTP 403)
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
    }

    try:
        logger.info("Fetching S&P 500 tickers from Wikipedia")

        try:
            resp = requests.get(url, headers=headers, timeout=10)
        except requests.RequestException as e:
            logger.exception("Request to %s failed", url)
            raise

        # Log status and short metadata only
        status = getattr(resp, "status_code", None)
        txt_len = len(resp.text) if resp.text is not None else 0

        try:
            resp.raise_for_status()
        except requests.HTTPError as e:
            # Avoid logging HTML content; log status code and reason
            logger.warning("HTTP error fetching %s: status=%s, resp_len=%d", url, status, txt_len)
            raise

        # Extract page title for logging (avoid logging full HTML)
        import re
        m = re.search(r"<title>(.*?)</title>", resp.text, re.I | re.S)
        page_title = m.group(1).strip() if m else "(no title)"

        # Verify parser availability before parsing
        try:
            import lxml.etree  # type: ignore
        except Exception:
            logger.warning("Missing HTML parser 'lxml' required by pandas.read_html. URL: %s | title: %s", url, page_title)
            raise

        try:
            table = pd.read_html(resp.text)[0]
        except Exception as e:
            # Provide parse error details without dumping HTML
            logger.exception("pandas.read_html failed for %s | title: %s | resp_len=%d: %s", url, page_title, txt_len, str(e))
            raise

        tickers = table["Symbol"].tolist()
        tickers = [ticker.replace(".", "-") for ticker in tickers]

        logger.info("Fetched tickers from %s | title: %s | count: %d", url, page_title, len(tickers))
        return tickers

    except Exception:
        # Log the exception with contextual metadata (no HTML content)
        logger.exception(
            "Failed to fetch or parse S&P500 page; using fallback list | url=%s | title=%s | status=%s | resp_len=%s",
            url,
            page_title,
            status,
            txt_len,
        )
        # Fallback list contains 15 tickers; that's why you see 15 by default.
        return [
            "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN",
            "META", "JPM", "V", "MA", "PG",
            "XOM", "UNH", "HD", "COST", "NFLX"
        ]


def universe_agent(state: StockAgentState):
    user_request = state["user_request"].lower()
    preferences = parse_user_preferences(user_request)
    tickers = get_sp500_tickers()

    # Keep it fast for testing.
    # You can increase this later.
    tickers = tickers[:80]

    logger.info("Universe agent built universe for request '%s' with %d tickers", user_request, len(tickers))

    return {"universe": tickers, "preferences": preferences}


def fetch_single_ticker_data(ticker: str) -> Optional[Dict[str, Any]]:
    try:
        logger.debug("Fetching data for %s", ticker)
        stock = yf.Ticker(ticker)
        info = stock.info
        history = stock.history(period="1y")

        if history.empty:
            logger.debug("No history for %s; skipping", ticker)
            return None

        current_price = info.get("currentPrice") or float(history["Close"].iloc[-1])

        return {
            "ticker": ticker,
            "name": info.get("longName"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "current_price": current_price,
            "market_cap": info.get("marketCap"),
            "pe_ratio": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "profit_margin": info.get("profitMargins"),
            "return_on_equity": info.get("returnOnEquity"),
            "revenue_growth": info.get("revenueGrowth"),
            "debt_to_equity": info.get("debtToEquity"),
            "history": history
        }

    except Exception:
        logger.exception("Error fetching data for %s; skipping", ticker)
        return None


def matches_preferences(data: Dict[str, Any], preferences: Dict[str, Any]) -> bool:
    filters = preferences.get("filters", {})
    sectors = filters.get("sectors") or []

    if sectors and data.get("sector") not in sectors:
        return False

    if filters.get("profitable_only") and (data.get("profit_margin") is None or data.get("profit_margin") <= 0):
        return False

    if filters.get("positive_growth") and (data.get("revenue_growth") is None or data.get("revenue_growth") <= 0):
        return False

    debt_to_equity = data.get("debt_to_equity")
    if filters.get("low_debt") and debt_to_equity is not None and debt_to_equity >= 100:
        return False

    pe_ratio = data.get("pe_ratio")
    if filters.get("reasonable_valuation") and pe_ratio is not None and pe_ratio >= 45:
        return False

    market_cap = data.get("market_cap")
    if filters.get("large_cap_only") and (market_cap is None or market_cap < 10_000_000_000):
        return False

    return True


def market_data_agent(state: StockAgentState):
    results = {}

    tickers = state.get("universe", [])
    preferences = state.get("preferences", {})
    logger.info("Fetching market data for %d tickers", len(tickers))

    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_ticker = {
            executor.submit(fetch_single_ticker_data, ticker): ticker
            for ticker in tickers
        }

        for future in as_completed(future_to_ticker):
            ticker = future_to_ticker[future]
            data = future.result()

            if not data:
                continue

            if matches_preferences(data, preferences):
                results[ticker] = data

    logger.info("Fetched market data for %d tickers (usable: %d)", len(tickers), len(results))
    return {"market_data": results}


def calculate_technical_score(history):
    try:
        df = history.copy()

        df["rsi"] = ta.momentum.RSIIndicator(df["Close"]).rsi()
        df["sma50"] = df["Close"].rolling(50).mean()
        df["sma200"] = df["Close"].rolling(200).mean()

        latest = df.iloc[-1]

        score = 0

        rsi = latest["rsi"]
        close = latest["Close"]
        sma50 = latest["sma50"]
        sma200 = latest["sma200"]

        if 45 <= rsi <= 65:
            score += 30
        elif 35 <= rsi < 45:
            score += 20
        elif 65 < rsi <= 75:
            score += 15

        if close > sma50:
            score += 30

        if sma50 > sma200:
            score += 40

        logger.debug("Technical score calculated: %s", score)
        return min(score, 100)

    except Exception:
        return 0


def calculate_fundamental_score(data):
    score = 0

    revenue_growth = data.get("revenue_growth")
    profit_margin = data.get("profit_margin")
    roe = data.get("return_on_equity")
    debt_to_equity = data.get("debt_to_equity")
    pe_ratio = data.get("pe_ratio")

    if revenue_growth is not None:
        if revenue_growth > 0.15:
            score += 25
        elif revenue_growth > 0.05:
            score += 15

    if profit_margin is not None:
        if profit_margin > 0.25:
            score += 25
        elif profit_margin > 0.10:
            score += 15

    if roe is not None:
        if roe > 0.20:
            score += 20
        elif roe > 0.10:
            score += 10

    if debt_to_equity is not None:
        if debt_to_equity < 50:
            score += 15
        elif debt_to_equity < 100:
            score += 8
    else:
        score += 5

    if pe_ratio is not None:
        if pe_ratio < 25:
            score += 15
        elif pe_ratio < 40:
            score += 8

    logger.debug("Fundamental score calculated: %s", score)
    return min(score, 100)


def calculate_news_score(ticker):
    analyzer = SentimentIntensityAnalyzer()

    try:
        logger.debug("Fetching news for %s", ticker)
        stock = yf.Ticker(ticker)
        news_items = stock.news or []

        if not news_items:
            logger.debug("No news items for %s", ticker)
            return 50, []

        scores = []
        headlines = []

        for item in news_items[:5]:
            content = item.get("content", {})
            title = content.get("title") or item.get("title")

            if not title:
                continue

            sentiment = analyzer.polarity_scores(title)["compound"]
            scores.append(sentiment)
            headlines.append(title)

        if not scores:
            return 50, []

        avg = sum(scores) / len(scores)

        news_score = round((avg + 1) * 50, 2)

        logger.debug("News score for %s: %s", ticker, news_score)
        return news_score, headlines

    except Exception:
        logger.exception("Error calculating news score for %s", ticker)
        return 50, []


def rating_from_score(score):
    if score >= 80:
        return "Strong Watch"
    if score >= 65:
        return "Watch"
    if score >= 50:
        return "Neutral"
    if score >= 35:
        return "High Risk"
    return "Avoid for now"


def score_single_stock(ticker: str, data: Dict[str, Any], preferences: Dict[str, Any]) -> Dict[str, Any]:
    weights = preferences.get("weights", DEFAULT_WEIGHTS)

    fundamental_score = calculate_fundamental_score(data)
    technical_score = calculate_technical_score(data["history"])
    news_score, headlines = calculate_news_score(ticker)

    final_score = round(
        fundamental_score * weights.get("fundamental", DEFAULT_WEIGHTS["fundamental"]) +
        technical_score * weights.get("technical", DEFAULT_WEIGHTS["technical"]) +
        news_score * weights.get("news", DEFAULT_WEIGHTS["news"]),
        2
    )

    rating = rating_from_score(final_score)

    return {
        "ticker": ticker,
        "name": data.get("name"),
        "sector": data.get("sector"),
        "industry": data.get("industry"),
        "current_price": data.get("current_price"),
        "fundamental_score": fundamental_score,
        "technical_score": technical_score,
        "news_score": news_score,
        "final_score": final_score,
        "rating": rating,
        "pe_ratio": data.get("pe_ratio"),
        "profit_margin": data.get("profit_margin"),
        "return_on_equity": data.get("return_on_equity"),
        "revenue_growth": data.get("revenue_growth"),
        "debt_to_equity": data.get("debt_to_equity"),
        "headlines": headlines,
        "focus": ", ".join(preferences.get("focus", ["balanced"])),
        "score_weights": weights,
        "summary": f"{rating} with final score {final_score}"
    }


def scoring_agent(state: StockAgentState):
    scored = {}
    preferences = state.get("preferences", {})
    weights = preferences.get("weights", DEFAULT_WEIGHTS)

    logger.info("Scoring stocks: %d candidates", len(state.get("market_data", {})))
    logger.info("Scoring weights: %s", weights)

    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_ticker = {
            executor.submit(score_single_stock, ticker, data, preferences): ticker
            for ticker, data in state["market_data"].items()
        }

        for future in as_completed(future_to_ticker):
            ticker = future_to_ticker[future]
            try:
                scored[ticker] = future.result()
            except Exception:
                logger.exception("Error scoring %s; skipping", ticker)

    top_stocks = dict(
        sorted(
            scored.items(),
            key=lambda item: item[1]["final_score"],
            reverse=True
        )[:10]
    )

    logger.info("Top %d stocks selected", len(top_stocks))
    logger.info("Top tickers: %s", list(top_stocks.keys()))

    save_recommendations(top_stocks, state.get("user_request", ""))
    logger.info("Top stocks saved to DB")

    return {"scored_stocks": top_stocks}


def run_async(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(lambda: asyncio.run(coro)).result()


def parse_mcp_tool_result(result) -> Dict[str, Any]:
    structured = (
        getattr(result, "structuredContent", None)
        or getattr(result, "structured_content", None)
    )
    if structured:
        return structured

    content = getattr(result, "content", [])
    for item in content:
        text = getattr(item, "text", None)
        if not text:
            continue

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"text": text}

    return {}


async def call_alpha_vantage_mcp(scored_stocks: Dict[str, Any]) -> Dict[str, Any]:
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError:
        logger.warning("MCP package is not installed. Run: pip install -r requirements.txt")
        return {}

    if not os.getenv("ALPHA_VANTAGE_API_KEY"):
        logger.info("ALPHA_VANTAGE_API_KEY is not set. Skipping Alpha Vantage MCP enrichment.")
        return {}

    top_n = int(os.getenv("ALPHA_VANTAGE_MCP_TOP_N", "3"))
    top_n = max(1, min(top_n, 10))
    tickers = list(scored_stocks.keys())[:top_n]

    server_path = Path(__file__).with_name("alpha_vantage_mcp.py")
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_path)],
        env=dict(os.environ),
    )

    enrichment = {}

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            for ticker in tickers:
                ticker_enrichment = {}

                try:
                    overview = await session.call_tool(
                        "company_overview",
                        {"symbol": ticker},
                    )
                    ticker_enrichment["company_overview"] = parse_mcp_tool_result(overview)
                except Exception:
                    logger.exception("Alpha Vantage MCP company_overview failed for %s", ticker)

                try:
                    news = await session.call_tool(
                        "news_sentiment",
                        {"symbol": ticker, "limit": 5},
                    )
                    ticker_enrichment["news_sentiment"] = parse_mcp_tool_result(news)
                except Exception:
                    logger.exception("Alpha Vantage MCP news_sentiment failed for %s", ticker)

                if ticker_enrichment:
                    enrichment[ticker] = ticker_enrichment

    return enrichment


def summarize_alpha_vantage_enrichment(enrichment: Dict[str, Any]) -> Dict[str, Any]:
    overview = enrichment.get("company_overview", {})
    news = enrichment.get("news_sentiment", {})
    feed = news.get("feed", []) if isinstance(news, dict) else []

    return {
        "market_cap": overview.get("MarketCapitalization"),
        "ebitda": overview.get("EBITDA"),
        "pe_ratio": overview.get("PERatio"),
        "peg_ratio": overview.get("PEGRatio"),
        "dividend_yield": overview.get("DividendYield"),
        "profit_margin": overview.get("ProfitMargin"),
        "return_on_equity": overview.get("ReturnOnEquityTTM"),
        "analyst_target_price": overview.get("AnalystTargetPrice"),
        "latest_news_titles": [
            item.get("title")
            for item in feed[:3]
            if isinstance(item, dict) and item.get("title")
        ],
    }


def build_llm_stock_context(scored_stocks: Dict[str, Any]) -> List[Dict[str, Any]]:
    compact_stocks = []

    for ticker, stock in scored_stocks.items():
        alpha_vantage = stock.get("alpha_vantage") or {}
        compact_stocks.append({
            "ticker": ticker,
            "name": stock.get("name"),
            "sector": stock.get("sector"),
            "industry": stock.get("industry"),
            "current_price": stock.get("current_price"),
            "rating": stock.get("rating"),
            "final_score": stock.get("final_score"),
            "fundamental_score": stock.get("fundamental_score"),
            "technical_score": stock.get("technical_score"),
            "news_score": stock.get("news_score"),
            "pe_ratio": stock.get("pe_ratio"),
            "profit_margin": stock.get("profit_margin"),
            "return_on_equity": stock.get("return_on_equity"),
            "revenue_growth": stock.get("revenue_growth"),
            "debt_to_equity": stock.get("debt_to_equity"),
            "headlines": stock.get("headlines", [])[:3],
            "alpha_vantage": alpha_vantage,
        })

    return compact_stocks


def build_llm_mcp_context(mcp_enrichment: Dict[str, Any]) -> Dict[str, Any]:
    compact = {}

    for ticker, enrichment in mcp_enrichment.items():
        compact[ticker] = summarize_alpha_vantage_enrichment(enrichment)

    return compact


def alpha_vantage_mcp_agent(state: StockAgentState):
    logger.info("Starting Alpha Vantage MCP enrichment")

    scored_stocks = state.get("scored_stocks", {})
    if not scored_stocks:
        return {"mcp_enrichment": {}}

    try:
        enrichment = run_async(call_alpha_vantage_mcp(scored_stocks))
    except Exception:
        logger.exception("Alpha Vantage MCP enrichment failed")
        return {"mcp_enrichment": {}}

    if not enrichment:
        logger.info("No Alpha Vantage MCP enrichment returned")
        return {"mcp_enrichment": {}}

    enriched_stocks = dict(scored_stocks)
    for ticker, ticker_enrichment in enrichment.items():
        if ticker not in enriched_stocks:
            continue

        enriched_stocks[ticker] = {
            **enriched_stocks[ticker],
            "alpha_vantage": summarize_alpha_vantage_enrichment(ticker_enrichment),
            "alpha_vantage_raw": ticker_enrichment,
        }

    logger.info("Alpha Vantage MCP enriched %d tickers", len(enrichment))
    return {
        "scored_stocks": enriched_stocks,
        "mcp_enrichment": enrichment,
    }


def build_fallback_report(state: StockAgentState) -> str:
    scored = list(state.get("scored_stocks", {}).values())
    preferences = state.get("preferences", {})

    if not scored:
        return (
            "No stocks matched the current filters. This is educational research, "
            "not financial advice. Try broadening the request or removing strict filters."
        )

    top = scored[0]
    high_risk = [stock for stock in scored if stock.get("rating") in ["High Risk", "Avoid for now"]]
    avoided = [stock for stock in scored if stock.get("rating") == "Avoid for now"]
    weights = preferences.get("weights", DEFAULT_WEIGHTS)

    lines = [
        "Educational research only, not financial advice.",
        "",
        "1. Top ranked stocks",
    ]

    for stock in scored:
        lines.append(
            f"- {stock.get('ticker')}: {stock.get('rating')} with final score "
            f"{stock.get('final_score')}."
        )

    lines.extend([
        "",
        f"2. Best overall candidate: {top.get('ticker')} based on the highest final score.",
        f"3. Best long-term watchlist candidate: {top.get('ticker')} based on the available fundamentals and trend data.",
        f"4. Highest risk candidate: {(high_risk[0].get('ticker') if high_risk else scored[-1].get('ticker'))}.",
        f"5. Stocks to avoid for now: {', '.join(stock.get('ticker') for stock in avoided) or 'None in the top results.'}",
        "",
        "6. Why these stocks were ranked this way",
        (
            "The request was interpreted with focus areas "
            f"{', '.join(preferences.get('focus', ['balanced']))}. "
            f"Scores used weights: fundamentals {weights.get('fundamental')}, "
            f"technical {weights.get('technical')}, news {weights.get('news')}."
        ),
        "",
        "7. Data limitations",
        "This uses Yahoo Finance data, headline sentiment, and simple rules. Data may be delayed, missing, or unsuitable for investment decisions."
    ])

    return "\n".join(lines)


def explanation_agent(state: StockAgentState):
    preferences = state.get("preferences", {})
    stock_context = build_llm_stock_context(state.get("scored_stocks", {}))
    mcp_context = build_llm_mcp_context(state.get("mcp_enrichment", {}))
    prompt = f"""
You are a stock research assistant, not a financial advisor.

User request:
{state["user_request"]}

Detected research preferences:
{preferences}

Compact scored stock context:
{stock_context}

Compact Alpha Vantage MCP enrichment:
{mcp_context}

Create a clear research report.

Use this structure:

1. Top ranked stocks
2. Best overall candidate
3. Best long-term watchlist candidate
4. Highest risk candidate
5. Stocks to avoid for now
6. Why these stocks were ranked this way
7. Data limitations

Important rules:
- Do not say "buy".
- Do not say "sell".
- Do not say "guaranteed".
- Use only these labels:
  Strong Watch, Watch, Neutral, High Risk, Avoid for now.
- Explain that this is educational research, not financial advice.
- Explain the user-request filters and scoring weights in plain English.
- If Alpha Vantage MCP enrichment is available, use it as supporting context and mention it separately from Yahoo Finance data.
"""

    logger.info("Invoking LLM to generate final report")
    logger.info("LLM prompt length: %d characters", len(prompt))
    if llm is None:
        logger.warning("Skipping LLM call because GROQ_API_KEY is not configured")
        return {"final_report": build_fallback_report(state)}

    try:
        response = llm.invoke(prompt)
    except Exception:
        logger.exception("LLM report generation failed; using fallback report")
        return {"final_report": build_fallback_report(state)}

    logger.info("LLM response received")
    return {"final_report": response.content}


workflow = StateGraph(StockAgentState)

workflow.add_node("universe_agent", universe_agent)
workflow.add_node("market_data_agent", market_data_agent)
workflow.add_node("scoring_agent", scoring_agent)
workflow.add_node("alpha_vantage_mcp_agent", alpha_vantage_mcp_agent)
workflow.add_node("explanation_agent", explanation_agent)

workflow.set_entry_point("universe_agent")

workflow.add_edge("universe_agent", "market_data_agent")
workflow.add_edge("market_data_agent", "scoring_agent")
workflow.add_edge("scoring_agent", "alpha_vantage_mcp_agent")
workflow.add_edge("alpha_vantage_mcp_agent", "explanation_agent")
workflow.add_edge("explanation_agent", END)

app = workflow.compile()


def run():
    logger.info("Starting agent run")
    init_db()

    user_request = input("What kind of US stocks are you looking for? ")
    logger.info("User request: %s", user_request)

    result = app.invoke({
        "user_request": user_request,
        "preferences": {},
        "universe": [],
        "market_data": {},
        "scored_stocks": {},
        "mcp_enrichment": {},
        "final_report": ""
    })

    print("\nTop scored stocks:\n")

    for ticker, data in result["scored_stocks"].items():
        print(
            ticker,
            "|",
            data["name"],
            "| Score:",
            data["final_score"],
            "| Rating:",
            data["rating"]
        )

    print("\nFinal Report:\n")
    print(result["final_report"])

    logger.info("Run complete. Saved results to %s", DB_NAME)
    print("\nSaved to SQLite database:")
    print(DB_NAME)


if __name__ == "__main__":
    run()
