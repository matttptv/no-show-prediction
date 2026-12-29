"""These tests need PostgreSQL and are skipped when it is not running."""

import pandas as pd
import psycopg
import pytest

from noshow import db
from noshow.data import load
from noshow.features import FEATURES, SENSITIVE, TARGET, build


@pytest.fixture(scope="module")
def conn():
    """Work in a separate schema, so the tests never touch the real tables."""
    try:
        connection = db.connect()
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL is not running")
    connection.autocommit = True
    connection.execute("DROP SCHEMA IF EXISTS noshow_test CASCADE")
    connection.execute("CREATE SCHEMA noshow_test")
    connection.execute("SET search_path TO noshow_test")
    db.build(connection)
    yield connection
    connection.execute("DROP SCHEMA noshow_test CASCADE")
    connection.close()


def test_impossible_rows_are_removed(conn):
    counts = db.query(
        conn,
        "SELECT (SELECT count(*) FROM raw_appointments) AS raw, (SELECT count(*) FROM appointments) AS clean",
    )
    assert counts.loc[0, "raw"] - counts.loc[0, "clean"] == 6


def test_database_refuses_bad_data(conn):
    with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
        conn.execute(
            "UPDATE appointments SET age = -1 "
            "WHERE appointment_id = (SELECT min(appointment_id) FROM appointments)"
        )


def test_sql_and_pandas_give_the_same_features(conn):
    """Two independent versions of the same logic must agree on all 71,959 visits."""
    columns = ["appointment_id", *FEATURES, *SENSITIVE, TARGET]
    sql = db.read_features(conn)[columns].sort_values("appointment_id", ignore_index=True)
    py = build(load())[columns].sort_values("appointment_id", ignore_index=True)
    pd.testing.assert_frame_equal(sql, py, check_dtype=False)
