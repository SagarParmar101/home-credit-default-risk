import sys, pathlib, joblib, duckdb, pandas as pd, lightgbm as lgb
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.prep import add_features, cast_categories

art = joblib.load("models/lgbm_credit_risk.joblib")
feats, params = art["features"], art["model"].get_params()

raw = duckdb.connect().execute("SELECT * FROM 'data/features.parquet'").df()
raw = cast_categories(add_features(raw))
train, test = raw[raw.TARGET.notna()], raw[raw.TARGET.isna()]

# Final model: same spec as the hold-out model, refit on ALL labelled rows
model = lgb.LGBMClassifier(**params)
model.fit(train[feats], train["TARGET"].astype(int))

sub = pd.DataFrame({"SK_ID_CURR": test["SK_ID_CURR"].astype(int).values,
                    "TARGET": model.predict_proba(test[feats])[:, 1]})
ss = pd.read_csv("data/raw/sample_submission.csv")
sub = ss[["SK_ID_CURR"]].merge(sub, on="SK_ID_CURR", how="left")
assert len(sub) == len(ss) == len(test) and sub.TARGET.notna().all()
pathlib.Path("data/processed").mkdir(parents=True, exist_ok=True)
sub.to_csv("data/processed/submission.csv", index=False)
print(sub.shape, sub.TARGET.describe().round(4).to_dict())