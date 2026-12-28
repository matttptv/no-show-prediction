"""Load the data into PostgreSQL and build the features with SQL.

Run:  python -m noshow.db                     load, clean and build features
      python -m noshow.db sms_effect          run one query from sql/analysis
"""
from __future__ import annotations

import os
import sys

import pandas as pd
import psycopg

from .data import RENAME, ROOT, download

SQL = ROOT / "sql"
DEFAULT_URL = "postgresql://noshow:noshow@localhost:5433/noshow"


def connect() -> psycopg.Connection:
    """Use DATABASE_URL when it is set (server, CI) and the local Docker database otherwise."""
    return psycopg.connect(os.environ.get("DATABASE_URL", DEFAULT_URL), connect_timeout=5)


def run_file(conn: psycopg.Connection, name: str) -> None:
    conn.execute((SQL / name).read_text(encoding="utf-8"))


def query(conn: psycopg.Connection, sql: str) -> pd.DataFrame:
    cur = conn.execute(sql)
    return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


def load_raw(conn: psycopg.Connection) -> None:
    """Copy the CSV into raw_appointments. COPY is far faster than one INSERT per row."""
    run_file(conn, "01_raw.sql")
    raw = pd.read_csv(download(), dtype=str).rename(columns=RENAME)[list(RENAME.values())]
    columns = ", ".join(raw.columns)
    with conn.cursor().copy(f"COPY raw_appointments ({columns}) FROM STDIN") as copy:
        for row in raw.itertuples(index=False):
            copy.write_row(row)


def build(conn: psycopg.Connection) -> None:
    """Run the whole load in one transaction: either everything works or nothing changes."""
    with conn.transaction():
        load_raw(conn)
        run_file(conn, "02_clean.sql")
        run_file(conn, "03_features.sql")


def read_features(conn: psycopg.Connection) -> pd.DataFrame:
    df = query(conn, "SELECT * FROM features ORDER BY day, appointment_id")
    df["day"] = pd.to_datetime(df["day"])
    return df


def main() -> None:
    try:
        conn = connect()
    except psycopg.OperationalError as error:
        sys.exit(f"Could not reach the database. Is Docker running? Try: docker compose up -d\n\n{error}")
    with conn:
        if len(sys.argv) > 1:
            path = SQL / "analysis" / f"{sys.argv[1]}.sql"
            if not path.exists():
                sys.exit("Queries available: " + ", ".join(sorted(p.stem for p in path.parent.glob("*.sql"))))
            print(query(conn, path.read_text(encoding="utf-8")).to_string(index=False))
            return
        build(conn)
        for table in ("raw_appointments", "appointments", "features"):
            print(f"{table:18}", query(conn, f"SELECT count(*) AS n FROM {table}")["n"][0], "rows")


if __name__ == "__main__":
    main()
