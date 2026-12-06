import sys, json, pathlib, joblib, duckdb
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.prep import add_features

art = joblib.load("models/lgbm_credit_risk.joblib")
feats, cat_feats = art["features"], art["cat_feats"]
df = add_features(duckdb.connect().execute(
    "SELECT * FROM 'data/features.parquet' WHERE TARGET IS NOT NULL").df())

ref = {}
for c in feats:
    s = df[c].dropna()
    if s.empty:
        ref[c] = None
    elif c in cat_feats:
        ref[c] = str(s.mode().iloc[0])
    else:
        ref[c] = float(s.median())
pathlib.Path("models/reference_profile.json").write_text(json.dumps(ref, indent=1))
print(len(ref), "features written")