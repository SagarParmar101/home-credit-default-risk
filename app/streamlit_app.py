import sys
from pathlib import Path
import joblib, numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.prep import add_features          # identical feature logic to training

st.set_page_config(page_title="Credit Default Risk Lab", layout="wide")
DATA = ROOT / "reports" / "dashboard_data"

@st.cache_data
def load_csv(name):
    return pd.read_csv(DATA / name)

@st.cache_resource
def load_model():
    art = joblib.load(ROOT / "models" / "lgbm_credit_risk.joblib")
    return art["model"], art["features"], art["cat_feats"]

def build_row(feats, cat_feats, **values):
    row = {c: np.nan for c in feats}
    row.update(values)
    X = add_features(pd.DataFrame([row])).reindex(columns=feats)
    for c in feats:
        X[c] = X[c].astype("category") if c in cat_feats else pd.to_numeric(X[c], errors="coerce")
    return X

def band(p):
    for hi, name in [(0.03, "A (<3%)"), (0.06, "B (3-6%)"), (0.10, "C (6-10%)"), (0.15, "D (10-15%)")]:
        if p < hi:
            return name
    return "E (15%+)"

st.title("Credit Default Risk Lab")
st.caption("Home Credit Default Risk data (public, anonymised) | LightGBM + DuckDB feature layer | "
           "[Code and reports on GitHub](https://github.com/SagarParmar101/home-credit-default-risk)")
st.info("Portfolio demo on public data. Profit assumptions are illustrative. This is not a real credit decision tool.")

tab1, tab2, tab3 = st.tabs(["Policy simulator", "Risk bands", "Score an applicant"])

# ---------------- Tab 1: policy simulator ----------------
with tab1:
    tc = load_csv("threshold_components.csv")
    left, right = st.columns([1, 2])
    margin = left.slider("Net margin on repaid loans (% of credit)", 2, 25, 10) / 100
    lgd = left.slider("Loss given default (% of credit)", 20, 100, 60) / 100
    tc["profit"] = margin * tc.credit_good - lgd * tc.credit_bad
    base = tc[tc.threshold > 1].iloc[0]
    best = tc.loc[tc.profit.idxmax()]
    good_total = best.total_applicants - best.total_defaults
    good_appr = best.approved - best.approved_defaults
    left.metric("Break-even PD (margin / (margin + LGD))", f"{margin / (margin + lgd):.3f}")
    left.metric("Best approval cutoff (max PD)", f"{best.threshold:.2f}")
    left.metric("Approval rate", f"{100 * best.approved / best.total_applicants:.1f}%")
    left.metric("Default rate among approved", f"{100 * best.approved_defaults / best.approved:.2f}%")
    left.metric("Defaults avoided", f"{100 * (1 - best.approved_defaults / best.total_defaults):.1f}%")
    left.metric("Good customers rejected", f"{100 * (1 - good_appr / good_total):.1f}%")
    left.metric("Profit gain vs approve-all", f"{100 * (best.profit - base.profit) / best.total_credit:.2f}% of credit requested")
    c = tc[tc.threshold <= 0.4]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(c.threshold, c.profit / 1e6, "o-")
    ax.axhline(base.profit / 1e6, ls=":", color="gray", label="Approve everyone")
    ax.axvline(best.threshold, ls="--", color="tab:red", label="Best cutoff")
    ax.set_xlabel("Approval cutoff (max predicted PD)"); ax.set_ylabel("Profit (millions, dataset currency)")
    ax.legend(); right.pyplot(fig)

# ---------------- Tab 2: risk bands ----------------
with tab2:
    rb = load_csv("risk_bands.csv")
    st.dataframe(rb, use_container_width=True, hide_index=True)
    st.bar_chart(rb.set_index("band")[["avg_pd_%", "observed_default_%"]])
    st.caption("Predicted and observed default rates on the untouched 20% hold-out set (61,503 applications).")

# ---------------- Tab 3: applicant scorer ----------------
with tab3:
    model, feats, cat_feats = load_model()
    with st.form("applicant"):
        a, b, c = st.columns(3)
        age = a.slider("Age (years)", 20, 69, 38)
        employed = a.slider("Years in current job", 0, 40, 5)
        education = a.selectbox("Education", ["Secondary / secondary special", "Higher education",
                                              "Incomplete higher", "Lower secondary", "Academic degree"])
        contract = a.selectbox("Contract type", ["Cash loans", "Revolving loans"])
        income = b.number_input("Annual income", 25_000, 5_000_000, 150_000, step=10_000)
        credit = b.number_input("Credit amount", 40_000, 4_000_000, 500_000, step=10_000)
        annuity = b.number_input("Annual instalment (annuity)", 1_000, 300_000, 25_000, step=1_000)
        goods = b.number_input("Goods price", 40_000, 4_000_000, 450_000, step=10_000)
        ext = {}
        for i in (1, 2, 3):
            use = c.checkbox(f"External score {i} available", True, key=f"u{i}")
            val = c.slider(f"External score {i}", 0.0, 1.0, 0.5, key=f"s{i}")
            ext[f"EXT_SOURCE_{i}"] = val if use else np.nan
        hist = c.checkbox("Has repayment history in our records", True)
        late = c.slider("Share of past instalments paid late", 0.0, 1.0, 0.05)
        refused = c.slider("Share of previous applications refused", 0.0, 1.0, 0.0)
        util = c.slider("Average credit-card utilisation", 0.0, 1.5, 0.3)
        cutoff = st.slider("Approval cutoff (max PD)", 0.02, 0.40, 0.14, 0.01)
        go = st.form_submit_button("Score applicant")

    if go:
        vals = dict(DAYS_BIRTH=-age * 365, DAYS_EMPLOYED=-employed * 365, NAME_EDUCATION_TYPE=education,
                    NAME_CONTRACT_TYPE=contract, AMT_INCOME_TOTAL=income, AMT_CREDIT=credit,
                    AMT_ANNUITY=annuity, AMT_GOODS_PRICE=goods, CNT_FAM_MEMBERS=2, **ext)
        vals.update(has_inst=int(hist), has_prev=int(hist), has_cc=int(hist),
                    inst_late_share=late if hist else np.nan,
                    prev_refused_share=refused if hist else np.nan,
                    cc_util_avg=util if hist else np.nan)
        vals = {k: v for k, v in vals.items() if k in feats or k.startswith("EXT_")}
        X = build_row(feats, cat_feats, **vals)
        p = float(model.predict_proba(X)[:, 1][0])
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted default probability", f"{100 * p:.1f}%")
        m2.metric("Risk band", band(p))
        m3.metric("Decision at cutoff", "Approve" if p < cutoff else "Decline")

        contrib = pd.Series(model.predict(X, pred_contrib=True)[0][:-1], index=X.columns)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).head(8).index)[::-1]
        def lab(n):
            v = X[n].iloc[0]
            return f"{n} = {'missing' if pd.isna(v) else (round(float(v), 3) if not isinstance(v, str) else v)}"
        labels = [lab(n) for n in top.index]
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.barh(labels, top.values, color=["#d62728" if v > 0 else "#1f77b4" for v in top.values])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Contribution to risk (log-odds): red raises risk, blue lowers it")
        st.pyplot(fig)
        st.caption("Fields not asked for are treated as missing, which LightGBM handles natively. "
                   "Contributions are exact tree-SHAP values computed by LightGBM.")