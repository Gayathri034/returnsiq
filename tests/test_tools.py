import sqlite3

import pytest

from returnsiq.tools import ReturnsDB, check_restocking_fee

ROWS = [
    # customer_id, invoice, is_return, line_value
    ("10001", "A1", 0, 100.0),
    ("10001", "A2", 0, 100.0),
    ("10001", "A3", 0, 100.0),
    ("10001", "R1", 1, -75.0),
    ("10002", "B1", 0, 100.0),
    ("10002", "B2", 0, 100.0),
    ("10002", "R2", 1, -50.0),
    ("10003", "C1", 0, 100.0),
    ("10003", "R3", 1, -30.0),
    ("10003", "C2", 0, 100.0),
    ("10003", "C3", 0, 100.0),
]


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "test.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE transactions (customer_id TEXT, invoice TEXT, is_return INTEGER, line_value REAL)")
    con.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?)", ROWS)
    con.commit()
    con.close()
    return ReturnsDB(path)


def test_fee_applies_at_25_percent_with_3_orders(db):
    result = check_restocking_fee(db, "10001")
    assert "WOULD apply" in result["summary"]


def test_no_fee_with_only_2_orders(db):
    result = check_restocking_fee(db, "10002")
    assert "would NOT apply" in result["summary"]
    assert "fewer than 3 orders" in result["summary"]

def test_no_fee_when_return_rate_is_low(db):
    result = check_restocking_fee(db, "10003")
    assert "would NOT apply" in result["summary"]
    assert "below 20%" in result["summary"]