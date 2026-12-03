from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from analytics import analyze_transactions, export_csv, prepare_transactions, read_uploaded_csv


def test_signed_credit_and_formula_export():
    frame = read_uploaded_csv(BytesIO(b"date;description;amount\n2026-05-01;Uber;-20\n2026-05-02;=Refund;40"))
    result, skipped = prepare_transactions(frame)
    assert skipped == 0 and result["type"].tolist() == ["Expense", "Income"]
    exported = pd.read_csv(BytesIO(export_csv(result)))
    assert exported.loc[1, "description"] == "'=Refund"


def test_ambiguous_or_invalid_amounts():
    frame = pd.DataFrame({"date": ["2026-05-01"] * 3, "description": ["shop"] * 3,
                          "debit": ["10", "bad", ""], "credit": ["20", "20", "inf"]})
    result, skipped = prepare_transactions(frame)
    assert result.empty and skipped == 3


@pytest.mark.parametrize("payload", [b"", b"a,b\n1,2,3", b"a,a\n", b"a,b\nx,\xff", b"a,b\nx," + b"x" * 2049])
def test_malformed_upload(payload):
    with pytest.raises(ValueError):
        read_uploaded_csv(BytesIO(payload))


def test_sample_recurring_and_outliers():
    source = Path(__file__).resolve().parents[1] / "sample_transactions.csv"
    rows, skipped = prepare_transactions(pd.read_csv(source))
    result = analyze_transactions(rows)
    assert skipped == 0 and result["recurring"].any() and result["anomaly"].any()


def test_interactive_statement():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=45).run()
    assert not app.exception
    app.text_input[0].set_value("swiggy").run()
    assert any("2 matching transactions" in item.value for item in app.caption)
    app.number_input[0].set_value(35000).run()
    assert not app.exception
    app.file_uploader[0].upload("ok.csv", b"date,description,amount\n2026-03-01,Uber,-99").run()
    assert app.metric[1].value == "₹99.00"
    app.file_uploader[0].clear().run()
    assert app.session_state["source_signature"] == "sample"
    app.file_uploader[0].upload("bad.csv", b"date,description,amount\ninvalid,,0").run()
    assert app.error and not app.metric
    app.button[0].click().run()
    assert app.metric and not app.exception and not app.error
