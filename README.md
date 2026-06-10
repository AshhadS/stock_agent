# Stock Research Agent

A Streamlit app and LangGraph-based stock research agent for ranking US stocks from the S&P 500. The app fetches market data from Yahoo Finance, calculates fundamental, technical, and headline-sentiment scores, stores the top results in SQLite, and generates an educational research report with Groq.

This project is for educational research only. It is not financial advice.

## Features

- Scrapes the S&P 500 ticker universe from Wikipedia, with a fallback list.
- Interprets the user request into simple preferences such as growth, value, profitability, low debt, momentum, sentiment, sector, or large-cap focus.
- Fetches price history and company metrics with `yfinance`.
- Scores stocks using:
  - Fundamental data: revenue growth, profit margin, ROE, debt/equity, PE.
  - Technical data: RSI, 50-day SMA, 200-day SMA.
  - News sentiment: VADER sentiment over recent Yahoo Finance headlines.
- Uses dynamic score weights based on the user request.
- Saves top recommendations to `stock_recommendations.db`.
- Shows a Streamlit table, score breakdowns, metrics, headlines, and final report.

## Install

1. Create and activate a virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies.

```powershell
pip install -r requirements.txt
```

3. Create a `.env` file with your Groq API key.

```env
GROQ_API_KEY=your_groq_api_key_here
```

The app can still run without `GROQ_API_KEY`, but the final report will use a local fallback summary instead of an LLM-generated report.

## Run The App

Start the Streamlit app:

```powershell
streamlit run streamlit_app.py
```

Then open the local URL shown by Streamlit, usually:

```text
http://localhost:8501
```

You can also run the CLI version:

```powershell
python agent_final.py
```

## How It Works

The main agent code lives in `agent_final.py`. The Streamlit interface lives in `streamlit_app.py`.

At a high level, the app runs this pipeline:

1. User enters a stock research request.
2. The agent parses that request into filters and scoring weights.
3. The agent builds a stock universe from S&P 500 tickers.
4. The agent fetches market data and price history.
5. Stocks that do not match the request filters are removed.
6. Remaining stocks are scored.
7. The top 10 stocks are saved to SQLite.
8. A final educational research report is generated.
9. Streamlit displays the ranked stocks and score details.

## Architecture

The core workflow uses LangGraph:

```text
universe_agent
    -> market_data_agent
    -> scoring_agent
    -> explanation_agent
    -> END
```

### State

The workflow passes a shared `StockAgentState` dictionary through each node:

- `user_request`: the original prompt from the user.
- `preferences`: parsed focus areas, filters, and scoring weights.
- `universe`: ticker symbols to analyze.
- `market_data`: fetched company metrics and price history.
- `scored_stocks`: top ranked results.
- `final_report`: final research explanation.

### `universe_agent`

This node:

- Parses the user request into preferences.
- Fetches S&P 500 tickers from Wikipedia.
- Limits the universe to the first 80 tickers for faster runs.

The ticker fetch is cached during the Python process to reduce repeated requests.

### `market_data_agent`

This node fetches data for each ticker using `yfinance`.

It collects:

- Company name
- Sector and industry
- Current price
- Market cap
- PE and forward PE
- Profit margin
- Return on equity
- Revenue growth
- Debt to equity
- One year of price history

Data fetching is parallelized with `ThreadPoolExecutor` to make the app faster. After fetching, the agent applies request-based filters such as sector, profitable-only, low debt, positive growth, reasonable valuation, or large-cap-only.

### `scoring_agent`

This node scores each remaining ticker using three scoring functions:

- `calculate_fundamental_score`
- `calculate_technical_score`
- `calculate_news_score`

The final score is a weighted average:

```text
final_score = fundamental_score * fundamental_weight
            + technical_score * technical_weight
            + news_score * news_weight
```

Weights change based on the user request. For example, a momentum-focused request gives more weight to technical score, while a profitability or low-debt request gives more weight to fundamentals.

The top 10 stocks are saved to `stock_recommendations.db`.

### `explanation_agent`

This node creates the final research report.

If `GROQ_API_KEY` is available, it sends the scored stocks and detected preferences to Groq through LangChain. If the key is missing or the LLM call fails, the app builds a simple local fallback report.

### Streamlit UI

`streamlit_app.py` provides the web interface:

- Text input for the user request.
- Run button.
- Ranked stock table.
- CSV download.
- Expandable score details per ticker.
- Final report.

## Data Storage

Results are stored in SQLite at:

```text
stock_recommendations.db
```

The `recommendations` table stores the run date, user request, ticker, company metadata, score breakdowns, rating, metrics, focus, headlines, and notes.

## Limitations

- Yahoo Finance data may be delayed, missing, or inconsistent.
- News sentiment is based only on recent headlines, not full articles.
- Scoring rules are simple heuristics, not a professional valuation model.
- Sector-aware scoring is limited.
- The S&P 500 universe is truncated to 80 tickers for faster testing.
- The app should not be used as financial advice.

## Possible Improvements

- Add persistent market-data caching by date.
- Analyze all S&P 500 tickers instead of only the first 80.
- Add sector-specific scoring rules.
- Add dividend and volatility metrics.
- Add a run-history page from SQLite.
- Add tests for scoring and preference parsing.
