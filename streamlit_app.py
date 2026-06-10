import streamlit as st
import pandas as pd

from agent_final import app, init_db, DB_NAME

st.set_page_config(page_title="Stock Agent", layout="wide")

st.title("Stock Research Agent")

user_request = st.text_input("What kind of US stocks are you looking for?", "high profitable stocks")
run = st.button("Run Analysis")

if run:
    init_db()
    with st.spinner("Running analysis (this may take a few minutes)..."):
        result = app.invoke({
            "user_request": user_request,
            "preferences": {},
            "universe": [],
            "market_data": {},
            "scored_stocks": {},
            "mcp_enrichment": {},
            "final_report": ""
        })

    scored = result.get("scored_stocks", {})

    if not scored:
        st.warning("No scored stocks returned.")
    else:
        df = pd.DataFrame.from_dict(scored, orient="index")
        display_cols = [
            "ticker",
            "name",
            "sector",
            "industry",
            "current_price",
            "final_score",
            "fundamental_score",
            "technical_score",
            "news_score",
            "rating",
            "focus",
        ]
        cols = [c for c in display_cols if c in df.columns]
        st.subheader("Top Scored Stocks")
        st.dataframe(df[cols].sort_values("final_score", ascending=False))

        csv = df[cols].to_csv(index=False)
        st.download_button("Download CSV", csv, file_name="top_stocks.csv")

        st.subheader("Score Details")
        for _, row in df[cols].sort_values("final_score", ascending=False).iterrows():
            title = f"{row.get('ticker', '')} | {row.get('name', '')} | {row.get('rating', '')}"
            with st.expander(title):
                metric_cols = st.columns(4)
                metric_cols[0].metric("Final", row.get("final_score", "n/a"))
                metric_cols[1].metric("Fundamental", row.get("fundamental_score", "n/a"))
                metric_cols[2].metric("Technical", row.get("technical_score", "n/a"))
                metric_cols[3].metric("News", row.get("news_score", "n/a"))

                raw = scored.get(row.get("ticker"), {})
                detail_cols = [
                    "pe_ratio",
                    "profit_margin",
                    "return_on_equity",
                    "revenue_growth",
                    "debt_to_equity",
                ]
                detail = {col: raw.get(col) for col in detail_cols}
                st.write(detail)

                headlines = raw.get("headlines", [])
                if headlines:
                    st.write("Recent headlines")
                    for headline in headlines:
                        st.write(f"- {headline}")

                alpha_vantage = raw.get("alpha_vantage")
                if alpha_vantage:
                    st.write("Alpha Vantage MCP enrichment")
                    st.write(alpha_vantage)

    st.markdown("## Final Report")
    st.write(result.get("final_report", "(no report returned)"))

    st.markdown("---")
    st.write("Results saved to SQLite database:", DB_NAME)
