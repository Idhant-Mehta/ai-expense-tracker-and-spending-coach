"""Local transaction cleaning and interpretable spending analytics."""

from __future__ import annotations

import re
from typing import BinaryIO

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

CATEGORIES = ("Food & drink", "Transport", "Shopping", "Bills & home", "Health", "Entertainment", "Income", "Other")

# Small, transparent starter corpus; users can review and correct predictions in the table.
TRAINING_EXAMPLES = {
    "Food & drink": ["swiggy", "zomato", "dominos", "mcdonalds", "starbucks", "cafe coffee day", "blinkit", "zepto", "bigbasket", "local grocery", "restaurant", "food order", "bakery", "pizza hut", "dunzo", "instamart", "food delivery", "restaurant bill", "grocery store", "supermarket food", "lunch cafe", "dining out", "canteen meal", "fresh vegetables", "coffee shop", "food court", "meal order", "grocery delivery", "restaurant purchase", "cafe order", "pizza order", "bakery purchase", "supermarket grocery", "meal payment", "coffee order", "takeaway dinner", "food market", "dinner restaurant", "snack purchase", "grocery shopping", "tea shop"],
    "Transport": ["uber", "ola cabs", "rapido", "indigo airlines", "air india", "irctc", "metro card", "dmrc", "petrol pump", "shell fuel", "parking fee", "fastag", "bus ticket", "redbus", "cab ride", "bike taxi", "uber trip", "ola ride", "auto rickshaw", "train ticket", "flight ticket", "fuel station", "taxi fare", "metro fare", "airport cab", "car service", "toll payment", "bus fare", "taxi ride", "car ride", "flight booking", "train fare", "fuel payment", "parking charge", "ride share", "highway toll", "local bus", "airline booking", "vehicle repair", "cab booking"],
    "Shopping": ["amazon", "flipkart", "myntra", "ajio", "meesho", "croma", "reliance digital", "ikea", "decathlon", "mall store", "online order", "nykaa", "electronics shop", "clothing store", "shopping", "marketplace", "retail purchase", "online shopping", "home furnishing", "fashion store", "shoe store", "phone accessory", "gift shop", "book store", "furniture store", "gadget purchase", "department store", "product order", "online store purchase", "clothing purchase", "electronics purchase", "retail shopping", "furniture purchase", "bookstore purchase", "fashion order", "marketplace order", "shoe purchase", "household product", "shopping mall", "computer purchase"],
    "Bills & home": ["electricity bill", "water bill", "broadband", "jio fiber", "airtel postpaid", "rent payment", "maintenance fee", "gas bill", "piped gas", "house rent", "insurance premium", "home supplies", "society charges", "internet bill", "mobile recharge", "utility bill", "monthly rent", "apartment maintenance", "home internet", "phone bill", "power bill", "water service", "home repair", "cylinder delivery", "cable bill", "building fee", "household bill", "property rent", "electricity payment", "internet service bill", "monthly apartment rent", "home utility payment", "insurance payment", "water utility", "mobile phone bill", "gas service", "cable subscription", "rental expense", "household repair", "broadband connection"],
    "Health": ["apollo pharmacy", "pharmacy", "doctor consultation", "hospital", "medplus", "netmeds", "pharmeasy", "health checkup", "dental clinic", "lab test", "medical store", "clinic visit", "medicine", "wellness center", "practo", "diagnostics", "hospital bill", "doctor visit", "dentist appointment", "medical clinic", "healthcare service", "blood test", "prescription medicine", "eye clinic", "health insurance", "surgery center", "medical lab", "patient care", "doctor appointment", "pharmacy purchase", "clinic bill", "medical treatment", "dental visit", "health screening", "prescription refill", "eye examination", "urgent care visit", "laboratory test", "medical consultation"],
    "Entertainment": ["netflix", "spotify", "prime video", "hotstar", "bookmyshow", "pvr cinemas", "movie ticket", "steam games", "youtube premium", "concert ticket", "theatre", "gaming subscription", "disney plus", "apple music", "music subscription", "cinema", "movie night", "streaming service", "live show", "video subscription", "game purchase", "music app", "amusement park", "event tickets", "film booking", "sports match ticket", "entertainment venue", "online gaming", "movie streaming", "music membership", "cinema booking", "show tickets", "event admission", "video game", "live performance", "film screening", "concert booking", "recreation center", "sports event ticket"],
    "Income": ["salary credited", "monthly salary", "payroll credit", "freelance payment", "client payment", "interest credit", "dividend payout", "cashback received", "refund credited", "stipend", "bonus credited", "reimbursement", "bank interest", "income", "deposit received", "consulting fee", "salary deposit", "monthly paycheck", "employer payroll", "freelance income", "client invoice paid", "cashback credit", "tax refund", "investment dividend", "interest earned", "work bonus", "contract payment", "consulting income", "salary payment", "paycheck deposit", "payroll deposit", "freelance deposit", "bonus payment", "refund received", "interest income", "client invoice payment", "monthly earnings", "work stipend", "cashback refund", "investment payout"],
    "Other": ["atm cash withdrawal", "bank fee", "service charge", "charity donation", "gift", "miscellaneous", "cash withdrawal", "account fee", "unknown merchant", "other payment", "transfer", "upi payment", "merchant payment", "transaction", "fee charged", "general expense", "annual bank fee", "account maintenance fee", "bank service fee", "charitable gift", "cash machine withdrawal", "donation payment", "money transfer", "processing charge", "miscellaneous expense", "one time fee", "account charge", "other transaction", "cash machine fee", "bank account fee", "transaction processing charge", "charity contribution", "wire transfer", "service fee payment", "unknown charge", "account service fee", "cash withdrawal fee", "money sent", "general transaction"],
}

ALIASES = {
    "date": ("date", "transaction date", "posted date", "posting date", "value date"),
    "description": ("description", "merchant", "merchant name", "name", "narration", "details", "payee", "particulars", "transaction details"),
    "amount": ("amount", "transaction amount", "amount inr", "amount (inr)", "value"),
    "debit": ("debit", "withdrawal", "withdrawals", "debit amount"),
    "credit": ("credit", "deposit", "deposits", "credit amount"),
    "type": ("type", "transaction type", "dr cr", "debit credit"),
}


def normalize_merchant(description: str) -> str:
    """Remove common payment prefixes and transfer IDs while retaining merchant words."""
    value = str(description).lower().replace("_", " ")
    value = re.sub(r"\b(?:upi|pos|neft|imps|rtgs|txn|transaction|payment|card|ref|reference|id)\b", " ", value)
    value = re.sub(r"\b\d{4,}\b|[^a-z\s&'-]", " ", value)
    return re.sub(r"\s+", " ", value).strip(" -") or "unknown merchant"


def build_classifier(feedback: tuple[tuple[str, str], ...] = ()) -> Pipeline:
    """Fit a character n-gram TF-IDF + logistic regression merchant classifier."""
    merchants = [merchant for examples in TRAINING_EXAMPLES.values() for merchant in examples]
    labels = [category for category, examples in TRAINING_EXAMPLES.items() for _ in examples]
    merchants.extend(merchant for merchant, _ in feedback)
    labels.extend(category for _, category in feedback)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    return model.fit(merchants, labels)


def _column_map(columns) -> dict[str, object]:
    normalized = {re.sub(r"[^a-z0-9]+", " ", str(column).lower()).strip(): column for column in columns}
    found = {}
    for field, aliases in ALIASES.items():
        for alias in aliases:
            if alias in normalized:
                found[field] = normalized[alias]
                break
    return found


def _number(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip()
    negative = text.str.match(r"^\(.*\)$", na=False)
    cleaned = text.str.replace(r"[₹$,\s]|\bINR\b", "", regex=True).str.replace(r"[()]", "", regex=True)
    numbers = pd.to_numeric(cleaned, errors="coerce")
    return numbers.where(~negative, -numbers)


def prepare_transactions(raw: pd.DataFrame, model: Pipeline | None = None) -> tuple[pd.DataFrame, int]:
    """Map common bank CSV columns to one clean transaction schema."""
    columns = _column_map(raw.columns)
    if "date" not in columns or "description" not in columns:
        raise ValueError("Could not find a date and merchant/description column. Rename those headers and try again.")
    if "amount" not in columns and not ({"debit", "credit"} <= columns.keys()):
        raise ValueError("Could not find an amount column or both debit and credit columns.")

    data = pd.DataFrame(index=raw.index)
    data["date"] = pd.to_datetime(raw[columns["date"]], errors="coerce", format="mixed", dayfirst=True)
    data["description"] = raw[columns["description"]].astype("string").str.strip()
    if {"debit", "credit"} <= columns.keys():
        debit = _number(raw[columns["debit"]]).fillna(0).abs()
        credit = _number(raw[columns["credit"]]).fillna(0).abs()
        data["amount"] = debit.where(debit.gt(0), credit)
        data["type"] = credit.gt(0).map({True: "Income", False: "Expense"})
    else:
        signed = _number(raw[columns["amount"]])
        data["amount"] = signed.abs()
        data["type"] = signed.lt(0).map({True: "Expense", False: "Income"})
        if "type" in columns:
            types = raw[columns["type"]].astype("string").str.lower()
            explicit = types.str.contains(r"debit|withdraw|expense|purchase|dr\b", regex=True, na=False)
            data.loc[explicit, "type"] = "Expense"
            data.loc[types.str.contains(r"credit|deposit|income|salary|cr\b", regex=True, na=False), "type"] = "Income"

    valid = data["date"].notna() & data["description"].notna() & data["description"].ne("") & data["amount"].notna() & data["amount"].gt(0)
    rejected = int((~valid).sum())
    data = data.loc[valid].copy()
    data["merchant"] = data["description"].map(normalize_merchant)
    classifier = model or build_classifier()
    data["category"] = classifier.predict(data["merchant"])
    data["confidence"] = classifier.predict_proba(data["merchant"]).max(axis=1)
    if "amount" in columns and "type" not in columns and not {"debit", "credit"} <= columns.keys():
        # Positive-only bank exports commonly contain expenses; use the text model to spot income rows.
        data.loc[data["type"].eq("Income") & data["category"].ne("Income"), "type"] = "Expense"
    return data.reset_index(drop=True), rejected


def mark_recurring(transactions: pd.DataFrame) -> pd.Series:
    """Flag likely weekly or monthly expenses with stable amount and cadence."""
    recurring = pd.Series(False, index=transactions.index)
    expenses = transactions.loc[
        transactions["type"].eq("Expense") & transactions["category"].isin({"Bills & home", "Entertainment"})
    ]
    for _, group in expenses.groupby("merchant"):
        group = group.sort_values("date")
        if len(group) < 2 or group["amount"].mean() == 0:
            continue
        intervals = group["date"].diff().dt.days.dropna()
        median_days = intervals.median()
        regular = 6 <= median_days <= 8 or 26 <= median_days <= 35
        stable_amount = group["amount"].std(ddof=0) / group["amount"].mean() <= 0.10
        if regular and stable_amount:
            recurring.loc[group.index] = True
    return recurring


def flag_anomalies(transactions: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Use robust MAD thresholds, comparing frequent merchants with themselves."""
    flags = pd.Series(False, index=transactions.index)
    thresholds = pd.Series(index=transactions.index, dtype="float64")
    candidates = transactions.loc[transactions["type"].eq("Expense") & ~transactions["recurring"]]
    for _, group in candidates.groupby("category"):
        if len(group) < 5:
            continue
        merchant_counts = group.groupby("merchant")["amount"].transform("size")
        for _, merchant_group in group.loc[merchant_counts.ge(5)].groupby("merchant"):
            median = merchant_group["amount"].median()
            mad = (merchant_group["amount"] - median).abs().median()
            threshold = median + max(3 * 1.4826 * mad, median * 2)
            thresholds.loc[merchant_group.index] = threshold
            flags.loc[merchant_group.index] = merchant_group["amount"].gt(threshold)
        one_offs = group.loc[merchant_counts.eq(1)]
        if len(one_offs) >= 5:
            median = one_offs["amount"].median()
            mad = (one_offs["amount"] - median).abs().median()
            threshold = median + max(3 * 1.4826 * mad, median * 2)
            thresholds.loc[one_offs.index] = threshold
            flags.loc[one_offs.index] = one_offs["amount"].gt(threshold)
    return flags, thresholds


def analyze_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    """Apply recurring and robust anomaly flags to cleaned transactions."""
    result = transactions.copy()
    result["recurring"] = mark_recurring(result)
    result["anomaly"], result["anomaly_threshold"] = flag_anomalies(result)
    return result


def read_uploaded_csv(file: BinaryIO) -> pd.DataFrame:
    """Read a bank statement CSV, tolerating UTF-8 BOM and common delimiter issues."""
    try:
        return pd.read_csv(file, encoding="utf-8-sig", sep=None, engine="python")
    except (UnicodeDecodeError, pd.errors.ParserError) as error:
        raise ValueError(f"Could not read this CSV file: {error}") from error
