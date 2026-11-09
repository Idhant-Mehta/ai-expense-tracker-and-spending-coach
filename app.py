from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from analytics import TRAINING_EXAMPLES, analyze_transactions, build_classifier, prepare_transactions, read_uploaded_csv

st.set_page_config(page_title="Goodbean | Spending, with clarity", page_icon="🌿", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
.stApp{background:#f7f8f5}.block-container{max-width:1280px;padding-top:1.6rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid #e7ebe5}
h1,h2,h3{font-family:'Manrope',sans-serif!important;letter-spacing:-.04em}
.hero{background:#edf3ee;border:1px solid #e1ebe2;border-radius:16px;padding:1.4rem 1.7rem;margin:.6rem 0 1.2rem}
.eyebrow{font-size:.68rem;letter-spacing:.13em;font-weight:700;color:#69806c;margin-bottom:.45rem}
.hero p{color:#69776b;margin:.15rem 0 0;font-size:.92rem}
[data-testid="stMetric"]{background:white;border:1px solid #e7ebe5;border-radius:12px;padding:1rem;box-shadow:0 3px 16px #20302008}
.coach{background:#355640;border-radius:14px;padding:1.2rem 1.4rem;color:white;margin:.5rem 0 1.2rem}
.coach b{color:#d9e8d5}.coach p{color:#eff5ed;margin:.35rem 0 0}
.stButton>button,.stDownloadButton>button{border-radius:8px;border:1px solid #dfe7df;color:#43674c}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model(feedback: tuple[tuple[str, str], ...] = ()):
    return build_classifier(feedback)


@st.cache_data
def evaluate_starter_model() -> tuple[float, float]:
    merchants = [merchant for rows in TRAINING_EXAMPLES.values() for merchant in rows]
    labels = [category for category, rows in TRAINING_EXAMPLES.items() for _ in rows]
    x_train, x_test, y_train, y_test = train_test_split(merchants, labels, test_size=0.2, random_state=42, stratify=labels)
    model = build_classifier().fit(x_train, y_train)
    predictions = model.predict(x_test)
    return accuracy_score(y_test, predictions), f1_score(y_test, predictions, average="macro")


def load_sample() -> pd.DataFrame:
    raw = pd.read_csv(Path(__file__).parent / "sample_transactions.csv")
    clean, _ = prepare_transactions(raw, get_model())
    return analyze_transactions(clean)


if "transactions" not in st.session_state:
    st.session_state.transactions = load_sample()
    st.session_state.source_signature = "sample"
    st.session_state.feedback = {}

with st.sidebar:
    st.markdown("## 🌿 goodbean")
    st.caption("AI expense tracker & spending coach")
    st.markdown("---")
    st.markdown("### Bring your transactions")
    upload_key = f"bank_statement_{st.session_state.get('upload_version', 0)}"
    uploaded = st.file_uploader("Choose a bank statement CSV", type=["csv"], help="Run locally for private, on-device statement processing.", key=upload_key)
    if uploaded:
        signature = hashlib.sha256(uploaded.getvalue()).hexdigest()
        if signature != st.session_state.source_signature:
            try:
                raw = read_uploaded_csv(uploaded)
                clean, rejected = prepare_transactions(raw, get_model())
                if clean.empty:
                    st.error("No valid transactions found. Check dates, descriptions, and non-zero amounts.")
                else:
                    st.session_state.transactions = analyze_transactions(clean)
                    st.session_state.source_signature = signature
                    st.session_state.rejected_rows = rejected
            except (ValueError, pd.errors.EmptyDataError) as error:
                st.error(str(error))
    if st.button("↻  Load sample data", use_container_width=True):
        st.session_state.transactions = load_sample()
        st.session_state.source_signature = "sample"
        st.session_state.feedback = {}
        st.session_state.upload_version = st.session_state.get("upload_version", 0) + 1
        st.session_state.pop("rejected_rows", None)
        st.session_state.pop("transaction_editor", None)
    st.markdown("---")
    st.markdown("**Private by design**")
    st.caption("No bank connection or external AI calls. Run locally to keep statements on your device.")
    st.markdown("---")
    st.caption("Prototype · Streamlit, Pandas & scikit-learn")

st.markdown('<div class="hero"><div class="eyebrow">YOUR MONEY, A LITTLE CLEARER</div><h1 style="margin:0">A calmer view of your spending</h1><p>Understand the patterns. Catch the surprises. Make your next money move with confidence.</p></div>', unsafe_allow_html=True)
transactions = st.session_state.transactions.copy()
if transactions.empty:
    st.info("Upload a transaction CSV or load sample data to get started.")
    st.stop()

transactions["date"] = pd.to_datetime(transactions["date"])
month_period = transactions["date"].dt.to_period("M")
selected_month = st.selectbox("Month", sorted(month_period.unique(), reverse=True), format_func=lambda month: month.strftime("%B %Y"))
month_data = transactions.loc[month_period.eq(selected_month)]
expenses = month_data.loc[month_data["type"].eq("Expense")]
income = month_data.loc[month_data["type"].eq("Income"), "amount"].sum()
spent = expenses["amount"].sum()
anomaly_count = int(expenses["anomaly"].sum())
recurring_count = int(expenses.loc[expenses["recurring"], "merchant"].nunique())

metrics = st.columns(4)
metrics[0].metric("Income", f"₹{income:,.0f}")
metrics[1].metric("Spent", f"₹{spent:,.0f}")
metrics[2].metric("Cash flow", f"₹{income-spent:,.0f}", delta="income − spending")
metrics[3].metric("Anomalies to review", anomaly_count, delta="MAD flags", delta_color="off")

coach_copy = (f"{anomaly_count} transaction{'s' if anomaly_count != 1 else ''} stand out against typical spending in their category. Take a look before deciding whether anything needs attention."
              if anomaly_count else f"No unusually large purchases were flagged. You have {recurring_count} recurring payment{'s' if recurring_count != 1 else ''} identified to help you plan ahead.")
st.markdown(f'<div class="coach"><b>✳ Your spending coach</b><p>{coach_copy}</p></div>', unsafe_allow_html=True)

left, right = st.columns([1.12, 0.88], gap="large")
with left:
    st.subheader("Where it goes")
    category_spend = expenses.groupby("category")["amount"].sum().sort_values(ascending=True)
    if not category_spend.empty:
        st.bar_chart(category_spend, horizontal=True, color="#71977a")
    else:
        st.caption("No expense rows in this month yet.")
with right:
    st.subheader("Spending over time")
    daily_spend = expenses.groupby(expenses["date"].dt.date)["amount"].sum().rename("Daily spending")
    if not daily_spend.empty:
        st.area_chart(daily_spend, color="#71977a")
    st.subheader("Patterns worth a look")
    if recurring_count:
        recurring_rows = expenses.loc[expenses["recurring"]].groupby("merchant").agg(amount=("amount", "median"), payments=("date", "count"))
        st.write("**Recurring payments**")
        for merchant, row in recurring_rows.iterrows():
            st.write(f"• {merchant.title()} · about ₹{row['amount']:,.0f} · {int(row['payments'])} payments")
    if anomaly_count:
        st.write("**Unusually large transactions**")
        for _, row in expenses.loc[expenses["anomaly"]].iterrows():
            st.write(f"• {row['description']} · ₹{row['amount']:,.0f} in {row['category']}")

st.subheader("Transaction review")
st.caption("The model suggests a category and confidence. Correct a category to reinforce future predictions for that merchant during this session.")
display = month_data[["date", "description", "amount", "type", "category", "confidence", "recurring", "anomaly"]].copy()
edited = st.data_editor(
    display, hide_index=True, use_container_width=True, height=350, key="transaction_editor",
    column_config={
        "date": st.column_config.DateColumn("Date", format="DD MMM YYYY", disabled=True),
        "description": st.column_config.TextColumn("Description", disabled=True),
        "amount": st.column_config.NumberColumn("Amount (₹)", format="₹%.2f", disabled=True),
        "type": st.column_config.TextColumn("Type", disabled=True),
        "category": st.column_config.SelectboxColumn("Category", options=["Food & drink", "Transport", "Shopping", "Bills & home", "Health", "Entertainment", "Income", "Other"]),
        "confidence": st.column_config.ProgressColumn("Model confidence", min_value=0, max_value=1, format="%.0%%"),
        "recurring": st.column_config.CheckboxColumn("Recurring", disabled=True),
        "anomaly": st.column_config.CheckboxColumn("MAD flag", disabled=True),
    },
)
if edited["category"].astype(str).tolist() != display["category"].astype(str).tolist():
    feedback = st.session_state.setdefault("feedback", {})
    for row, category in zip(month_data.itertuples(), edited["category"].values):
        if row.category != category:
            feedback[row.merchant] = category
    transactions.loc[month_data.index, "category"] = edited["category"].values
    if feedback:
        model = get_model(tuple(sorted(feedback.items())))
        transactions["category"] = model.predict(transactions["merchant"])
        transactions["confidence"] = model.predict_proba(transactions["merchant"]).max(axis=1)
        for merchant, category in feedback.items():
            transactions.loc[transactions["merchant"].eq(merchant), "category"] = category
    st.session_state.transactions = analyze_transactions(transactions)
    st.rerun()

st.download_button("↓  Export processed transactions as CSV", transactions.to_csv(index=False).encode("utf-8-sig"), "goodbean-processed-transactions.csv", "text/csv")
rejected = st.session_state.get("rejected_rows", 0)
st.caption(f"{len(transactions):,} clean transactions · {rejected:,} rows skipped for missing or invalid data")

with st.expander("How the ML and anomaly detection work"):
    accuracy, macro_f1 = evaluate_starter_model()
    st.markdown("""
    **Merchant categorization:** a scikit-learn pipeline turns merchant text into character n-gram TF-IDF features and classifies it with logistic regression. It starts with a small hand-labeled merchant seed set. Corrections reinforce later predictions for the same merchant during the current session.

    **Anomaly detection:** non-recurring expenses are grouped by predicted category. Values above the category median plus a robust MAD-based threshold are flagged. Categories with fewer than five observations are not flagged. A flag is a prompt to review, not a fraud claim.

    **Recurring payments:** normalized merchant names are checked for regular weekly or monthly intervals and stable amounts.
    """)
    st.metric("Held-out seed-set accuracy", f"{accuracy:.0%}", help="Stratified split of synthetic merchant examples; real performance depends on merchant coverage.")
    st.metric("Held-out seed-set macro F1", f"{macro_f1:.2f}", help="Macro F1 averages F1 equally across all eight starter classes.")
