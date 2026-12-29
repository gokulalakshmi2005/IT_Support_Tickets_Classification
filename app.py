"""AI-Powered Smart IT Support Ticket Management System."""
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from utils import TEAMS, clean_text, get_priority

# Paths are relative to this file, so the app works from any folder
ROOT = Path(__file__).parent
DB = ROOT / "history.db"
LEVELS = ["Low", "Medium", "High", "Critical"]

st.set_page_config(page_title="Smart IT Support Desk", page_icon="🎫", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "ticket_model.pkl")

@st.cache_data
def load_tickets():
    df = pd.read_csv(ROOT / "dataset" / "tickets.csv")
    df["clean"] = df["description"].apply(clean_text)
    df = df.drop_duplicates("clean").reset_index(drop=True)
    df["priority"] = df["description"].apply(get_priority)
    return df

def run_sql(query, params=()):
    """Run one SQLite statement and return any rows."""
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute("""CREATE TABLE IF NOT EXISTS history (time TEXT, ticket TEXT,
                    category TEXT, priority TEXT, confidence REAL, team TEXT)""")
        return con.execute(query, params).fetchall()

def predict(text, model, df):
    cleaned = clean_text(text)
    vector = model.named_steps["tfidf"].transform([cleaned])
    if vector.nnz == 0:  # no word is known to the model
        return None
    probs = model.predict_proba([cleaned])[0]
    best = probs.argmax()
    category = model.classes_[best]
    scores = cosine_similarity(vector, model.named_steps["tfidf"].transform(df["clean"]))[0]
    similar = df.assign(similarity=scores).nlargest(3, "similarity")
    return {"category": category, "confidence": float(probs[best]),
            "priority": get_priority(text), "team": TEAMS[category],
            "similar": similar[similar["similarity"] > 0]}

st.title("🎫 Smart IT Support Desk")
st.write("Describe an IT problem to get its category, priority, support team and related tickets.")

try:
    model, df = load_model(), load_tickets()
except Exception as error:
    st.error(f"Could not load the model or dataset. Run the notebook first. Details: {error}")
    st.stop()

new_tab, dash_tab, hist_tab = st.tabs(["New ticket", "Analytics dashboard", "Prediction history"])

with new_tab:
    text = st.text_area("Your support ticket", max_chars=1000,
                        placeholder="Example: Unable to connect to office Wi-Fi")
    if st.button("Predict Category", type="primary"):
        if not clean_text(text):
            st.warning("Type a description of the problem first.")
        else:
            try:
                result = predict(text, model, df)
                if result is None:
                    st.warning("No familiar words found. Please describe the problem in English with more detail.")
                else:
                    run_sql("INSERT INTO history VALUES (?,?,?,?,?,?)",
                            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), text.strip(), result["category"],
                             result["priority"], round(result["confidence"], 3), result["team"]))
                    a, b, c = st.columns(3)
                    a.metric("Predicted category (ML)", result["category"])
                    b.metric("Priority (rule-based)", result["priority"])
                    c.metric("Confidence (ML)", f"{result['confidence']:.0%}")
                    st.success(f"Assigned team (rule-based): {result['team']}")
                    if result["confidence"] < 0.4:
                        st.warning("Low confidence. A person should check this category.")
                    st.subheader("Similar tickets (TF-IDF cosine similarity)")
                    if result["similar"].empty:
                        st.info("No similar tickets found.")
                    else:
                        table = result["similar"][["description", "category", "similarity"]].copy()
                        table["similarity"] = table["similarity"].map("{:.0%}".format)
                        st.dataframe(table, hide_index=True)
            except Exception as error:
                st.error(f"Something went wrong: {error}")

with dash_tab:
    a, b, c = st.columns(3)
    a.metric("Dataset tickets", len(df))
    b.metric("Categories", df["category"].nunique())
    c.metric("Tickets submitted here", run_sql("SELECT COUNT(*) FROM history")[0][0])
    left, right = st.columns(2)
    left.subheader("Tickets by category")
    left.bar_chart(df["category"].value_counts(), color="#0B6E69")
    right.subheader("Tickets by priority (rules)")
    counts = df["priority"].value_counts().reindex(LEVELS, fill_value=0)
    counts.index = pd.CategoricalIndex(counts.index, categories=LEVELS, ordered=True)
    right.bar_chart(counts, color="#C2641F")
    results = ROOT / "models" / "evaluation_results.csv"
    if results.exists():
        st.subheader("Model comparison")
        st.dataframe(pd.read_csv(results), hide_index=True)

with hist_tab:
    rows = run_sql("SELECT * FROM history ORDER BY rowid DESC")
    if not rows:
        st.info("No predictions yet. Submit a ticket in the New ticket tab.")
    else:
        history = pd.DataFrame(rows, columns=["Time", "Ticket", "Category", "Priority", "Confidence", "Team"])
        st.dataframe(history, hide_index=True)
        st.download_button("Download history as CSV", history.to_csv(index=False), "history.csv")
