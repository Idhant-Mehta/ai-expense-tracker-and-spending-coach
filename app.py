from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from analytics import CATEGORIES, export_csv, TRAINING_EXAMPLES, analyze_transactions, build_classifier, prepare_transactions, read_uploaded_csv

st.set_page_config(page_title="Goodbean · Spending overview", page_icon="🌿", layout="wide")
st.markdown("""
<style>
.block-container{max-width:1320px;padding-top:2.5rem}
[data-testid="stSidebar"]{border-right:1px solid #dce4dc}
h1,h2,h3{letter-spacing:-.04em}
.statement{position:relative;overflow:hidden;border-radius:20px;background:#0e302a;color:white;padding:clamp(1.4rem,3vw,2.8rem);margin:.4rem 0 1.3rem}
.statement h1{color:white;font-size:clamp(2.4rem,5vw,4.6rem);line-height:1.04;padding:.42rem 0;letter-spacing:-.06em}
.statement p{color:#d0e7d9;margin:0}.statement .period{color:#c5ed88;font-size:.8rem;letter-spacing:.14em;text-transform:uppercase;font-weight:700}
.statement section{position:relative;z-index:1}.statement:after{content:"";position:absolute;width:51%;height:300%;right:-13%;top:-92%;border-radius:50%;background:repeating-radial-gradient(ellipse,#b9e98570 0 1px,transparent 2px 12px);transform:rotate(-25deg);pointer-events:none}
[data-testid="stMetric"]{background:white;border:1px solid #d7dfd7;border-radius:14px;padding:1rem}
[data-testid="stMetricValue"]{font-variant-numeric:tabular-nums}
@media(max-width:650px){.statement:after{right:-30%;opacity:.6}.block-container{padding-top:1.2rem}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return build_classifier()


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


def reset_sample():
    st.session_state.transactions = load_sample()
    st.session_state.source_signature = "sample"
    st.session_state.feedback = {}
    st.session_state.rejected_rows = 0
    st.session_state.upload_version = st.session_state.get("upload_version", 0) + 1


if "transactions" not in st.session_state:
    reset_sample()

with st.sidebar:
    st.title("🌿 Goodbean")
    st.caption("Expense tracker & spending coach")
    uploaded = st.file_uploader("Import a bank statement", type=["csv"],
                                key=f"upload_{st.session_state.upload_version}",
                                help="UTF-8 CSV · 5 MiB · up to 25,000 rows")
    st.button("Load sample statement", on_click=reset_sample)
    if uploaded is None and st.session_state.source_signature != "sample":
        reset_sample()
        st.rerun()
    if uploaded is not None:
        signature = hashlib.sha256(uploaded.getbuffer()).hexdigest()
        if signature != st.session_state.source_signature:
            try:
                uploaded.seek(0)
                raw = read_uploaded_csv(uploaded)
                clean, rejected = prepare_transactions(raw, get_model())
                if clean.empty:
                    raise ValueError("The file contains no valid transactions.")
                clean["category"] = clean["merchant"].map(st.session_state.feedback).fillna(clean["category"])
                st.session_state.transactions = analyze_transactions(clean)
                st.session_state.source_signature = signature
                st.session_state.rejected_rows = rejected
            except ValueError as error:
                st.error(str(error))
                st.stop()
    st.caption("Synthetic sample statement" if st.session_state.source_signature == "sample" else "Uploaded statement")
    st.caption(f"{len(st.session_state.transactions):,} transactions · {st.session_state.rejected_rows:,} rows skipped")
    transactions = st.session_state.transactions
    periods = transactions["date"].dt.to_period("M")
    month = st.selectbox("Statement month", sorted(periods.unique(), reverse=True),
                         format_func=lambda period: period.strftime("%B %Y"))

monthly = transactions.loc[periods.eq(month)]
expenses = monthly.loc[monthly["type"].eq("Expense")]
income = monthly.loc[monthly["type"].eq("Income"), "amount"].sum()
spent = expenses["amount"].sum()
flags = expenses.loc[expenses["anomaly"]]
prior = transactions.loc[periods.eq(month - 1)]
previous_spend = prior.loc[prior["type"].eq("Expense"), "amount"].sum()
st.markdown(
    f'<header class="statement"><section><p class="period">{month.strftime("%B %Y")} · Monthly statement</p>'
    f'<h1>Spending overview</h1><p>{len(monthly):,} transactions · '
    f'{expenses["merchant"].nunique():,} spending merchants · INR</p></section></header>',
    unsafe_allow_html=True,
)
cards = st.columns(4)
cards[0].metric("Income", f"₹{income:,.2f}")
cards[1].metric("Spent", f"₹{spent:,.2f}", delta=f"{spent / previous_spend - 1:+.0%} vs last month" if previous_spend else None, delta_color="inverse")
cards[2].metric("Net cash flow", f"₹{income - spent:,.2f}")
cards[3].metric("Flagged expenses", len(flags))

overview, ledger, coach = st.tabs(["Overview", "Transaction ledger", "Spending coach"])
with overview:
    left, right = st.columns([1, 1.2])
    with left.container(border=True):
        st.subheader("Spending by category")
        categories = expenses.groupby("category")["amount"].sum().sort_values()
        if categories.empty:
            st.info("No expenses in this month.")
        else:
            st.bar_chart(categories.rename("Spend (₹)"), horizontal=True, color="#337661")
    with right.container(border=True):
        st.subheader("Daily spending")
        days = pd.date_range(month.start_time, month.end_time, freq="D")
        daily = expenses.groupby(expenses["date"].dt.normalize())["amount"].sum().reindex(days, fill_value=0)
        st.area_chart(daily.rename("Spend (₹)"), color="#36876c")

with ledger:
    first, second = st.columns([2, 1])
    query = first.text_input("Find a transaction", placeholder="Search merchant or description")
    chosen = second.multiselect("Categories", sorted(monthly["category"].unique()))
    matches = monthly["description"].str.contains(query.strip(), case=False, regex=False)
    if chosen:
        matches &= monthly["category"].isin(chosen)
    filtered = monthly.loc[matches].sort_values("date", ascending=False)
    st.caption(f"{len(filtered):,} matching transactions · Edit a category to update that merchant throughout the session.")
    fields = ["date", "description", "amount", "type", "category", "confidence", "recurring", "anomaly"]
    view = filtered[fields]
    selection = hashlib.sha256(str(tuple(view.index)).encode()).hexdigest()
    edited = st.data_editor(view, hide_index=True, use_container_width=True,
        key=f"review_{st.session_state.source_signature}_{selection}_{st.session_state.get('revision', 0)}",
        disabled=[field for field in fields if field != "category"],
        column_config={
            "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
            "description": "Merchant / description",
            "amount": st.column_config.NumberColumn("Amount", format="₹%.2f"),
            "category": st.column_config.SelectboxColumn("Category", options=CATEGORIES, required=True),
            "confidence": st.column_config.ProgressColumn("Model confidence", min_value=0, max_value=1, format="%.2f"),
            "anomaly": "Flagged", "recurring": "Recurring",
        })
    changes = edited.loc[edited["category"].ne(view["category"]), "category"]
    if not changes.empty:
        for index, category in changes.items():
            st.session_state.feedback[transactions.at[index, "merchant"]] = category
        revised = transactions.copy()
        revised["category"] = revised["merchant"].map(st.session_state.feedback).fillna(revised["category"])
        st.session_state.transactions = analyze_transactions(revised)
        st.session_state.revision = st.session_state.get("revision", 0) + 1
        st.rerun()
    st.download_button("Export full statement", export_csv(transactions), "goodbean-statement.csv", "text/csv")

with coach:
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Monthly budget")
        budget = st.number_input("Spending limit (₹)", min_value=0, step=500,
                                 key=f"budget_{st.session_state.source_signature}_{month}")
        if budget:
            remaining = budget - spent
            status = "remaining" if remaining >= 0 else "over budget"
            st.progress(min(float(spent / budget), 1.0), text=f"₹{abs(remaining):,.2f} {status} · {spent / budget:.0%} used")
        else:
            st.caption("Enter a limit to track this month’s spending.")
    with right.container(border=True):
        st.subheader("Recurring payments")
        recurring = expenses.loc[expenses["recurring"]]
        if recurring.empty:
            st.caption("No recurring payments detected this month.")
        else:
            summary = recurring.groupby("merchant")["amount"].sum().sort_values(ascending=False)
            st.dataframe(summary.rename("Paid this month (₹)"), use_container_width=True)
    st.subheader("Expenses to review")
    if flags.empty:
        st.caption("No unusually large expenses flagged this month.")
    else:
        st.dataframe(flags[["date", "description", "amount", "anomaly_threshold"]], hide_index=True,
                     column_config={"amount": "Charged (₹)", "anomaly_threshold": "Review threshold (₹)"})
    with st.expander("How the model works"):
        accuracy, macro_f1 = evaluate_starter_model()
        st.write(f"Merchant categories use TF-IDF and logistic regression. On a held-out split of synthetic examples, accuracy is {accuracy:.0%} and macro F1 is {macro_f1:.2f}.")
        st.write("Recurring bills use amount and timing consistency. Unusual expenses are flagged against a median absolute deviation threshold.")
