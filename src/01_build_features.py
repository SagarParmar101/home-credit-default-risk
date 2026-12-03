import duckdb, pathlib

P = pathlib.Path("data/parquet")
OUT = pathlib.Path("data/features.parquet").as_posix()
TABLES = ["application_train", "application_test", "bureau", "bureau_balance",
          "previous_application", "POS_CASH_balance",
          "installments_payments", "credit_card_balance"]

con = duckdb.connect()
for t in TABLES:
    pq = (P / f"{t}.parquet").as_posix()
    con.execute(f"CREATE OR REPLACE VIEW {t} AS SELECT * FROM '{pq}'")

con.execute("""CREATE OR REPLACE TABLE f_bureau AS
SELECT SK_ID_CURR, COUNT(*) bureau_loans,
  SUM(CASE WHEN CREDIT_ACTIVE='Active' THEN 1 ELSE 0 END) bureau_active,
  SUM(AMT_CREDIT_SUM_DEBT) bureau_debt_sum,
  MAX(CREDIT_DAY_OVERDUE) bureau_max_days_overdue,
  AVG(DAYS_CREDIT) bureau_avg_days_credit
FROM bureau GROUP BY SK_ID_CURR""")

con.execute("""CREATE OR REPLACE TABLE f_bb AS
WITH bb AS (
  SELECT SK_ID_BUREAU, COUNT(*) AS n_months,
    AVG(CASE WHEN STATUS IN ('1','2','3','4','5') THEN 1.0 ELSE 0 END) AS late_share
  FROM bureau_balance GROUP BY SK_ID_BUREAU)
SELECT b.SK_ID_CURR, AVG(bb.late_share) AS bb_late_share_avg,
  MAX(bb.late_share) AS bb_late_share_max, SUM(bb.n_months) AS bb_months
FROM bureau b JOIN bb ON b.SK_ID_BUREAU = bb.SK_ID_BUREAU
GROUP BY b.SK_ID_CURR""")

con.execute("""CREATE OR REPLACE TABLE f_inst AS
SELECT SK_ID_CURR, COUNT(*) inst_n,
  AVG(CASE WHEN DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT THEN 1.0 ELSE 0 END) inst_late_share,
  AVG(GREATEST(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT, 0)) inst_avg_days_late,
  AVG(AMT_PAYMENT / NULLIF(AMT_INSTALMENT,0)) inst_pay_ratio
FROM installments_payments WHERE DAYS_ENTRY_PAYMENT IS NOT NULL
GROUP BY SK_ID_CURR""")

con.execute("""CREATE OR REPLACE TABLE f_prev AS
SELECT SK_ID_CURR, COUNT(*) prev_apps,
  SUM(CASE WHEN NAME_CONTRACT_STATUS='Refused' THEN 1 ELSE 0 END) prev_refused,
  AVG(CASE WHEN NAME_CONTRACT_STATUS='Refused' THEN 1.0 ELSE 0 END) prev_refused_share
FROM previous_application GROUP BY SK_ID_CURR""")

con.execute("""CREATE OR REPLACE TABLE f_cc AS
SELECT SK_ID_CURR,
  AVG(AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL,0)) cc_util_avg,
  MAX(SK_DPD) cc_max_dpd
FROM credit_card_balance GROUP BY SK_ID_CURR""")

con.execute("""CREATE OR REPLACE TABLE f_pos AS
SELECT SK_ID_CURR, COUNT(*) pos_n, MAX(SK_DPD) pos_max_dpd,
  AVG(CASE WHEN SK_DPD > 0 THEN 1.0 ELSE 0 END) pos_dpd_share
FROM POS_CASH_balance GROUP BY SK_ID_CURR""")

con.execute("""CREATE OR REPLACE TABLE features AS
SELECT a.*,
  (b.SK_ID_CURR  IS NOT NULL)::INT has_bureau, b.* EXCLUDE (SK_ID_CURR),
  (g.SK_ID_CURR  IS NOT NULL)::INT has_bb,     g.* EXCLUDE (SK_ID_CURR),
  (i.SK_ID_CURR  IS NOT NULL)::INT has_inst,   i.* EXCLUDE (SK_ID_CURR),
  (p.SK_ID_CURR  IS NOT NULL)::INT has_prev,   p.* EXCLUDE (SK_ID_CURR),
  (c.SK_ID_CURR  IS NOT NULL)::INT has_cc,     c.* EXCLUDE (SK_ID_CURR),
  (s.SK_ID_CURR  IS NOT NULL)::INT has_pos,    s.* EXCLUDE (SK_ID_CURR)
FROM (SELECT * FROM application_train
      UNION ALL BY NAME SELECT * FROM application_test) a
LEFT JOIN f_bureau b ON a.SK_ID_CURR = b.SK_ID_CURR
LEFT JOIN f_bb     g ON a.SK_ID_CURR = g.SK_ID_CURR
LEFT JOIN f_inst   i ON a.SK_ID_CURR = i.SK_ID_CURR
LEFT JOIN f_prev   p ON a.SK_ID_CURR = p.SK_ID_CURR
LEFT JOIN f_cc     c ON a.SK_ID_CURR = c.SK_ID_CURR
LEFT JOIN f_pos    s ON a.SK_ID_CURR = s.SK_ID_CURR""")

n, u = con.execute("SELECT COUNT(*), COUNT(DISTINCT SK_ID_CURR) FROM features").fetchone()
expected = con.execute("""SELECT (SELECT COUNT(*) FROM application_train)
                               + (SELECT COUNT(*) FROM application_test)""").fetchone()[0]
assert n == u == expected, f"Row explosion! {n} / {u} / {expected}"

con.execute(f"COPY features TO '{OUT}' (FORMAT PARQUET)")
print("features rows:", n, "| columns:", len(con.execute("SELECT * FROM features LIMIT 1").df().columns))