# Goodbean — AI Expense Tracker & Spending Coach

Goodbean is a local-first Streamlit application for turning bank statement CSVs into a clear spending picture. It cleans transaction data, predicts merchant categories with a scikit-learn model, detects recurring payments, and flags unusually large expenses with a robust statistical method.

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

Use Python 3.13 for the tested dependency set.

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

## Presentation walkthrough

1. Open the included May 2026 statement. Show income, net cash flow, the category breakdown, and the daily spending spike.
2. In **Transaction ledger**, search for Swiggy, filter categories, and correct a category. Matching normalized merchants update throughout the session. The export contains all months.
3. In **Spending coach**, enter ₹35,000 as the May spending limit. Show the remaining budget, recurring bills, and the amount and threshold for each flagged purchase.
4. Choose another month to see how the totals change. **Load sample statement** restores the original sample transactions.

## Statement format

Import one INR statement at a time. Use UTF-8 with commas, semicolons, or tabs. Limits are 5 MiB, 25,000 rows, 64 columns, and 2,048 characters per field. Ambiguous dates are day first. Debit and credit columns take precedence. Rows with amounts on both sides are skipped. Signed amounts use negative for expense and positive for income. For positive-only exports, include an explicit Debit/Credit type column to avoid relying on merchant-based direction estimates.

## Deployment

```sh
docker build -t goodbean .
docker run --rm -p 127.0.0.1:8501:8501 goodbean
```

Open http://localhost:8501. The container uses an unprivileged account and exposes a health check at `/_stcore/health`. For shared hosting, put the app behind authenticated HTTPS with WebSocket support. On a hosted instance, uploads are processed in server memory. A restart or disconnected session can clear transactions and corrections. Budgets are session inputs. Financial data is never required to demonstrate the app.

## Tests

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```
