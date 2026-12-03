import duckdb, pathlib

RAW = pathlib.Path("data/raw")
OUT = pathlib.Path("data/parquet")
OUT.mkdir(parents=True, exist_ok=True)

tables = ["application_train", "application_test", "bureau", "bureau_balance",
          "previous_application", "POS_CASH_balance",
          "installments_payments", "credit_card_balance"]

con = duckdb.connect()
for t in tables:
    csv = (RAW / f"{t}.csv").as_posix()
    pq = (OUT / f"{t}.parquet").as_posix()
    con.execute(f"COPY (SELECT * FROM read_csv_auto('{csv}', sample_size=-1)) "
                f"TO '{pq}' (FORMAT PARQUET)")
    n = con.execute(f"SELECT COUNT(*) FROM '{pq}'").fetchone()[0]
    print(t, n)