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
            "universe": [],
            "market_data": {},
            "scored_stocks": {},
            "final_report": ""
        })

    scored = result.get("scored_stocks", {})

    if not scored:
        st.warning("No scored stocks returned.")
    else:
        df = pd.DataFrame.from_dict(scored, orient="index")
        # Ensure simple display columns
        cols = [c for c in ["ticker", "name", "sector", "industry", "current_price", "final_score", "rating"] if c in df.columns]
        st.subheader("Top Scored Stocks")
        st.dataframe(df[cols].sort_values("final_score", ascending=False))

        csv = df[cols].to_csv(index=False)
        st.download_button("Download CSV", csv, file_name="top_stocks.csv")

    st.markdown("## Final Report")
    st.write(result.get("final_report", "(no report returned)"))

    st.markdown("---")
    st.write("Results saved to SQLite database:", DB_NAME)
