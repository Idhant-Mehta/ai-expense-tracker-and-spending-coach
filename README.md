# Goodbean — AI Expense Tracker & Spending Coach

Goodbean is a Python and Streamlit prototype for turning bank statement CSVs into a clear spending picture. It cleans transaction data, predicts merchant categories with a scikit-learn model, detects recurring payments, and flags unusually large expenses with a robust statistical method.

## What it does

- Imports common bank CSV layouts with dates, descriptions, amounts, or debit and credit columns.
- Cleans currency values, standardizes merchants, skips invalid rows, and reports how many rows were skipped.
- Predicts one of eight transaction categories with a character n-gram TF-IDF and logistic regression pipeline.
- Shows model confidence and lets you correct category predictions. Corrections reinforce predictions for that merchant during the current app session.
- Detects likely weekly and monthly payments from merchant, interval, and amount consistency.
- Flags unusually large, non-recurring expenses using a category-level median absolute deviation (MAD) threshold. Categories with fewer than five observations are not scored.
- Summarizes income and expenses by month, shows category and daily spending charts, and exports cleaned transactions to CSV.
- Includes a synthetic multi-month sample statement so the app is useful before you upload your own data.

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies and start Streamlit:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit opens the app in your browser. Choose a bank statement CSV in the sidebar or explore the included sample data. No API key or bank login is needed.

## Machine learning approach

Merchant names are normalized to remove common payment prefixes and transaction reference numbers. A TF-IDF vectorizer with character n-grams feeds a logistic regression classifier trained on a small, hand-labeled starter set of merchant examples. Character features help the model handle spelling variations and unfamiliar merchant strings. The interface reports confidence and allows corrections that reinforce future predictions for that merchant within the session.

The app reports held-out accuracy and macro F1 for a stratified split of the starter examples. These numbers measure only that small synthetic seed set; they are not a claim of bank-wide accuracy. A production model should be evaluated on a larger, representative, privacy-reviewed dataset and should keep uncertain predictions easy to correct.

## Anomaly and recurring payment logic

For categories with at least five non-recurring expense observations, the app calculates the median and median absolute deviation (MAD). Merchants with five or more observations are compared against their own typical amounts; one-off merchants are compared with other one-off purchases in that category. It flags amounts above a robust MAD-scaled threshold with a floor to reduce small false alarms. An anomaly is a review prompt, not a fraud determination.

Recurring payment detection groups normalized merchant names, then looks for repeated charges with roughly weekly or monthly intervals and amounts that vary by no more than 10%. It is a transparent heuristic and can miss changed merchant names or irregular billing dates.

## Privacy

There is no bank integration, external AI API, or cloud database. When run locally, CSV processing and transaction storage stay in the local Streamlit app session. Do not upload real statements to a public hosted demo; bank statements contain sensitive financial data. Exported CSV files contain the cleaned transaction details you imported.

The spending coach uses the app's computed totals and statistical flags. It does not use a generative AI model and does not provide financial advice.

## Project files

```text
app.py                    Streamlit interface
analytics.py              CSV cleaning, classifier, recurring and MAD analysis
sample_transactions.csv   Synthetic example statement
tests/test_analytics.py   Focused tests for data cleaning and analytics
```

## Resume summary

**AI Expense Tracker and Spending Coach** · *Python, Streamlit, Pandas, scikit-learn, CSV Processing, Statistical Anomaly Detection*

- Built an application to clean bank statement CSV files, categorize transactions, summarize monthly expenses, and export processed records.
- Trained a TF-IDF and logistic regression pipeline to classify merchants, with confidence scores and correction feedback.
- Detected recurring payments from merchant, date interval, and amount consistency.
- Applied category-level median absolute deviation (MAD) to flag unusually large transactions for review.
