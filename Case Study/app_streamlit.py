# file: app_streamlit.py
import streamlit as st
import joblib
import sqlite3
import pandas as pd
from recommend_api import predict_like, recommend_top_n

# --------------------------
# Load data once
# --------------------------
@st.cache_data
def load_books():
    conn = sqlite3.connect("recommender.db")
    df = pd.read_sql("SELECT book_id, title, authors FROM books", conn)
    conn.close()
    return df

books_df = load_books()

# --------------------------
# Streamlit UI
# --------------------------
st.set_page_config(page_title="Goodreads-style Recommender", layout="centered")
st.title("📚 Goodreads-style Hybrid Recommender (Logistic Regression)")

user_id = st.text_input("Enter user_id (example: 12345)", "")

if user_id:
    st.write(f"Generating top recommendations for user: `{user_id}`")

    # Candidate books — limit to first 200 for demo
    candidate_book_ids = books_df["book_id"].tolist()[:200]

    with st.spinner("Scoring candidates..."):
        topk = recommend_top_n(user_id, candidate_book_ids, k=10)

    st.subheader("Top Recommendations")
    recs = []
    for bid, score in topk:
        row = books_df.loc[books_df["book_id"] == bid]
        if not row.empty:
            title = row.iloc[0]["title"]
            authors = row.iloc[0]["authors"]
        else:
            title = str(bid)
            authors = ""
        recs.append({"Book ID": bid, "Title": title, "Authors": authors, "Predicted Like Probability": round(score, 3)})

    st.table(pd.DataFrame(recs))

    # Sidebar — predict a single book
    st.sidebar.subheader("Predict One Book")
    book_input = st.sidebar.text_input("Enter book_id to predict", "")
    if book_input:
        proba = predict_like(user_id, book_input)
        st.sidebar.write(f"Predicted like probability: {proba:.3f}")
