import pytest

from pglast import parse_sql

from app.services.sql_guard import (
    prepare_sql,
    SQLValidationError,
    MAX_RESULT_ROWS,
)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT customer_id FROM customers",
        "SELECT COUNT(*) FROM customers",
        "SELECT SUM(balance) FROM accounts",
        """
        SELECT c.full_name, a.balance
        FROM customers c
        JOIN accounts a
            ON c.customer_id = a.customer_id
        """,
        """
        WITH active_accounts AS (
            SELECT account_id
            FROM accounts
            WHERE status = 'ACTIVE'
        )
        SELECT COUNT(*) FROM active_accounts
        """,
    ]
)
def test_valid_sql(sql):
    result = prepare_sql(sql)

    assert isinstance(result, str)
    assert result


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "   ",
        "SELECT FROM",
        "DELETE FROM customers",
        "UPDATE accounts SET balance = 0",
        "INSERT INTO customers DEFAULT VALUES",
        "DROP TABLE customers",
        "TRUNCATE TABLE accounts",
        "ALTER TABLE customers ADD COLUMN test TEXT",
        "SELECT 1; SELECT 2;",
        "SELECT * INTO new_table FROM customers",
        "SELECT * FROM accounts FOR UPDATE",
        "SELECT pg_sleep(100)",
        "SELECT * FROM pg_catalog.pg_tables",
        """
        WITH deleted AS (
            DELETE FROM customers
            RETURNING customer_id
        )
        SELECT * FROM deleted
        """,
        "SELECT * FROM customers LIMIT ALL",
        "SELECT * FROM customers LIMIT 10 + 10",
        "SELECT * FROM customers LIMIT -1",
        """
        SELECT customer_id FROM customers
        ORDER BY customer_id
        FETCH FIRST 10 ROWS WITH TIES
        """,
    ]
)
def test_invalid_sql(sql):
    with pytest.raises(SQLValidationError):
        prepare_sql(sql)


@pytest.mark.parametrize(
    "sql, expected_limit",
    [
        (
            "SELECT customer_id FROM customers",
            MAX_RESULT_ROWS
        ),
        (
            "SELECT customer_id FROM customers LIMIT 10",
            10
        ),
        (
            "SELECT customer_id FROM customers LIMIT 1000",
            MAX_RESULT_ROWS
        ),
        (
            "SELECT customer_id FROM customers LIMIT 0",
            0
        ),
    ]
)
def test_sql_limit(sql, expected_limit):
    prepared = prepare_sql(sql)

    statement = parse_sql(prepared)[0].stmt

    assert statement.limitCount.val.ival == expected_limit


def test_sql_max_length():
    sql = "SELECT '" + ("a" * 11000) + "'"

    with pytest.raises(SQLValidationError):
        prepare_sql(sql)