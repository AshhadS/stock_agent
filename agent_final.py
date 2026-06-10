import os
import sqlite3
import logging
from datetime import datetime
from typing import TypedDict, List, Dict, Any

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

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.2,
    api_key=os.getenv("GROQ_API_KEY"),
)


DB_NAME = "stock_recommendations.db"


class StockAgentState(TypedDict):
    user_request: str
    universe: List[str]
    market_data: Dict[str, Any]
    scored_stocks: Dict[str, Any]
    final_report: str


def init_db():
    logger.info("Initializing SQLite DB: %s", DB_NAME)
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_date TEXT,
            ticker TEXT,
            company_name TEXT,
            final_score REAL,
            rating TEXT,
            current_price REAL,
            notes TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_recommendations(scored_stocks):
    logger.info("Saving %d recommendations to DB", len(scored_stocks))
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    for ticker, data in scored_stocks.items():
        cur.execute("""
            INSERT INTO recommendations (
                run_date,
                ticker,
                company_name,
                final_score,
                rating,
                current_price,
                notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(),
            ticker,
            data.get("name"),
            data.get("final_score"),
            data.get("rating"),
            data.get("current_price"),
            data.get("summary")
        ))

    conn.commit()
    conn.close()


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
    tickers = get_sp500_tickers()

    # Keep it fast for testing.
    # You can increase this later.
    tickers = tickers[:80]

    logger.info("Universe agent built universe for request '%s' with %d tickers", user_request, len(tickers))

    return {"universe": tickers}


def market_data_agent(state: StockAgentState):
    results = {}

    tickers = state.get("universe", [])
    logger.info("Fetching market data for %d tickers", len(tickers))

    for ticker in tickers:
        try:
            logger.debug("Fetching data for %s", ticker)
            stock = yf.Ticker(ticker)
            info = stock.info
            history = stock.history(period="1y")

            if history.empty:
                logger.debug("No history for %s; skipping", ticker)
                continue

            current_price = info.get("currentPrice") or float(history["Close"].iloc[-1])

            results[ticker] = {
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
            continue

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


def scoring_agent(state: StockAgentState):
    scored = {}

    logger.info("Scoring stocks: %d candidates", len(state.get("market_data", {})))

    for ticker, data in state["market_data"].items():
        fundamental_score = calculate_fundamental_score(data)
        technical_score = calculate_technical_score(data["history"])
        news_score, headlines = calculate_news_score(ticker)

        final_score = round(
            fundamental_score * 0.50 +
            technical_score * 0.30 +
            news_score * 0.20,
            2
        )

        rating = rating_from_score(final_score)

        scored[ticker] = {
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
            "summary": f"{rating} with final score {final_score}"
        }

    top_stocks = dict(
        sorted(
            scored.items(),
            key=lambda item: item[1]["final_score"],
            reverse=True
        )[:10]
    )

    logger.info("Top %d stocks selected", len(top_stocks))
    logger.info("Top tickers: %s", list(top_stocks.keys()))

    save_recommendations(top_stocks)
    logger.info("Top stocks saved to DB")

    return {"scored_stocks": top_stocks}


def explanation_agent(state: StockAgentState):
    prompt = f"""
You are a stock research assistant, not a financial advisor.

User request:
{state["user_request"]}

Scored stocks:
{state["scored_stocks"]}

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
"""

    logger.info("Invoking LLM to generate final report")
    logger.debug("LLM prompt length: %d", len(prompt))
    response = llm.invoke(prompt)

    logger.info("LLM response received")
    return {"final_report": response.content}


workflow = StateGraph(StockAgentState)

workflow.add_node("universe_agent", universe_agent)
workflow.add_node("market_data_agent", market_data_agent)
workflow.add_node("scoring_agent", scoring_agent)
workflow.add_node("explanation_agent", explanation_agent)

workflow.set_entry_point("universe_agent")

workflow.add_edge("universe_agent", "market_data_agent")
workflow.add_edge("market_data_agent", "scoring_agent")
workflow.add_edge("scoring_agent", "explanation_agent")
workflow.add_edge("explanation_agent", END)

app = workflow.compile()


def run():
    logger.info("Starting agent run")
    init_db()

    user_request = input("What kind of US stocks are you looking for? ")
    logger.info("User request: %s", user_request)

    result = app.invoke({
        "user_request": user_request,
        "universe": [],
        "market_data": {},
        "scored_stocks": {},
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