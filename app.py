"""Employee Attrition Risk Analytics Dashboard — Palo Alto Networks Dataset."""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

st.set_page_config(page_title="Palo Alto Networks | Attrition Risk Analytics", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

RANDOM_STATE = 42
SAT_LABELS = {1: "1 - Low", 2: "2 - Medium", 3: "3 - High", 4: "4 - Very High"}
EDU_LABELS = {1: "Below College", 2: "College", 3: "Bachelor", 4: "Master", 5: "Doctor"}
TIER_COLORS = {"Low Risk": "#16a34a", "Medium Risk": "#d97706", "High Risk": "#dc2626"}
TIER_ORDER = ["Low Risk", "Medium Risk", "High Risk"]

st.markdown("""<style>
.block-container { padding-top: 1.4rem; padding-bottom: 2.0rem; }
.kpi-card { border: 1px solid rgba(128,128,128,0.25); border-radius: 10px; padding: 0.85rem 1rem; background: rgba(128,128,128,0.06); height: 100%; }
.kpi-label { font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; opacity: 0.75; margin-bottom: 0.2rem; }
.kpi-value { font-size: 1.65rem; font-weight: 700; line-height: 1.15; }
.kpi-sub { font-size: 0.78rem; opacity: 0.75; margin-top: 0.2rem; }
.risk-badge { display: inline-block; padding: 0.28rem 0.75rem; border-radius: 999px; font-weight: 700; font-size: 0.86rem; color: #fff; }
</style>""", unsafe_allow_html=True)

def theme_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=16, r=16, t=42, b=16), font=dict(size=12))
    return fig

def kpi_html(label: str, value: str, sub: str = "", accent: str = "") -> str:
    style = f"color:{accent};" if accent else ""
    return f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value" style="{style}">{value}</div><div class="kpi-sub">{sub}</div></div>'

def risk_tier_one(p: float, low_t: float, high_t: float) -> str:
    return "High Risk" if p >= high_t else ("Medium Risk" if p >= low_t else "Low Risk")

def risk_tiers(probs: pd.Series, low_t: float, high_t: float) -> pd.Series:
    return pd.Series(np.where(probs >= high_t, "High Risk", np.where(probs >= low_t, "Medium Risk", "Low Risk")), index=probs.index)

def resolve_csv_path() -> Path:
    here = Path(__file__).resolve().parent
    for p in [Path("Palo Alto Networks.csv"), here / "Palo Alto Networks.csv", here / "data" / "Palo Alto Networks.csv"]:
        if p.exists():
            return p
    raise FileNotFoundError("Could not find 'Palo Alto Networks.csv'. Place it next to app.py.")

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["IncomeToExperienceRatio"] = out["MonthlyIncome"] / (out["TotalWorkingYears"] + 1.0)
    out["PromotionDelayRatio"] = out["YearsSinceLastPromotion"] / (out["YearsAtCompany"] + 1.0)
    out["PromotionDelayedFlag"] = ((out["YearsAtCompany"] >= 3) & (out["YearsSinceLastPromotion"] >= 2)).astype(int)
    eng_cols = ["JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction", "JobInvolvement", "WorkLifeBalance"]
    out["EngagementCompositeScore"] = out[eng_cols].mean(axis=1)
    out["WorkloadStressFlag"] = ((out["OverTime"] == "Yes") & (out["WorkLifeBalance"] <= 2)).astype(int)
    out["TenureToAgeRatio"] = out["YearsAtCompany"] / out["Age"].clip(lower=1)
    out["IncomePerJobLevel"] = out["MonthlyIncome"] / out["JobLevel"].clip(lower=1)
    return out

def reason_codes(row: pd.Series, role_medians: dict) -> list[str]:
    out = []
    if row["WorkloadStressFlag"] == 1:
        out.append("Workload stress (OverTime + low Work-Life Balance)")
    elif row["OverTime"] == "Yes":
        out.append("Works overtime")
    if row["BusinessTravel"] == "Travel_Frequently":
        out.append("Frequent business travel")
    for col, lbl in [("JobSatisfaction", "job satisfaction"), ("EnvironmentSatisfaction", "environment satisfaction"), ("WorkLifeBalance", "work-life balance"), ("JobInvolvement", "job involvement")]:
        if row[col] <= 2:
            out.append(f"Low {lbl} ({int(row[col])}/4)")
    med = role_medians.get(row["JobRole"], row["MonthlyIncome"])
    if row["MonthlyIncome"] < 0.85 * med:
        out.append(f"Pay below role median (${int(row['MonthlyIncome']):,} vs ${int(med):,})")
    if row["PromotionDelayedFlag"] == 1:
        y = int(row["YearsSinceLastPromotion"])
        out.append(f"Promotion delay ({y} yr" + ("" if y == 1 else "s") + " since last)")
    if row["StockOptionLevel"] == 0:
        out.append("No stock options")
    if row["YearsAtCompany"] <= 2:
        y = int(row["YearsAtCompany"])
        out.append(f"Early tenure ({y} yr" + ("" if y == 1 else "s") + ")")
    if row["DistanceFromHome"] >= 15:
        out.append(f"Long commute ({int(row['DistanceFromHome'])} mi)")
    if row["MaritalStatus"] == "Single":
        out.append("Single marital status (higher baseline mobility)")
    return out or ["No major heuristic risk flags triggered"]

def hr_actions(row: pd.Series, role_medians: dict) -> list[str]:
    acts = []
    if row["OverTime"] == "Yes" or row["WorkloadStressFlag"] == 1:
        acts.append("Audit workload and overtime allocation; rebalance sprint/shift capacity.")
    med = role_medians.get(row["JobRole"], row["MonthlyIncome"])
    if row["MonthlyIncome"] < 0.85 * med or row["StockOptionLevel"] == 0:
        acts.append("Benchmark total compensation and review equity/retention refreshers.")
    if row["PromotionDelayedFlag"] == 1:
        acts.append("Schedule a career-path check-in with clear promotion milestones.")
    if row["JobSatisfaction"] <= 2 or row["EnvironmentSatisfaction"] <= 2:
        acts.append("Hold a confidential stay interview focused on role fit and team environment.")
    if row["BusinessTravel"] == "Travel_Frequently":
        acts.append("Explore travel rotation or hybrid/remote alternatives.")
    if row["YearsAtCompany"] <= 2:
        acts.append("Strengthen onboarding mentorship and 90-day check-in cadence.")
    return acts or ["Maintain regular recognition and periodic growth check-ins."]

def make_prep(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])

def get_models() -> dict:
    return {
        "Logistic Regression (Calibrated)": (lambda: LogisticRegression(C=0.5, max_iter=1500, random_state=RANDOM_STATE), False),
        "Logistic Regression (Balanced)": (lambda: LogisticRegression(C=0.5, max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE), False),
        "Random Forest (Balanced)": (lambda: RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=4, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1), False),
        "Gradient Boosting": (lambda: GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE), False),
        "Gradient Boosting (Weighted)": (lambda: GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE), True),
    }

def cv_roc_auc(model_fn, use_sw: bool, X: pd.DataFrame, y: np.ndarray, num_cols, cat_cols, cv) -> np.ndarray:
    scores = []
    for tr, va in cv.split(X, y):
        pipe = Pipeline([("prep", make_prep(num_cols, cat_cols)), ("model", model_fn())])
        if use_sw:
            pipe.fit(X.iloc[tr], y[tr], model__sample_weight=compute_sample_weight("balanced", y[tr]))
        else:
            pipe.fit(X.iloc[tr], y[tr])
        scores.append(roc_auc_score(y[va], pipe.predict_proba(X.iloc[va])[:, 1]))
    return np.array(scores)

@st.cache_resource(show_spinner="Training attrition models & computing out-of-fold risk scores...")
def load_and_train():
    raw = pd.read_csv(resolve_csv_path())
    raw.columns = [c.strip() for c in raw.columns]
    raw["Attrition"] = raw["Attrition"].map({"Yes": 1, "No": 0}).astype(int) if raw["Attrition"].dtype == object else raw["Attrition"].astype(int)
    df = raw.copy()
    df.insert(0, "EmployeeID", [f"EMP-{i + 1:04d}" for i in range(len(df))])
    df_fe = engineer_features(df)

    feature_cols = [c for c in df_fe.columns if c not in ("Attrition", "EmployeeID")]
    X, y = df_fe[feature_cols], df_fe["Attrition"].values
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    specs = get_models()
    bm_rows, roc_data, pr_data, test_probs = [], {}, {}, {}
    for name, (mfn, use_sw) in specs.items():
        pipe = Pipeline([("prep", make_prep(num_cols, cat_cols)), ("model", mfn())])
        if use_sw:
            pipe.fit(X_tr, y_tr, model__sample_weight=compute_sample_weight("balanced", y_tr))
        else:
            pipe.fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_te)[:, 1]
        preds = (probs >= 0.50).astype(int)
        cv_sc = cv_roc_auc(mfn, use_sw, X, y, num_cols, cat_cols, cv)
        bm_rows.append({
            "Model": name, "Accuracy": accuracy_score(y_te, preds), "Precision": precision_score(y_te, preds, zero_division=0),
            "Recall": recall_score(y_te, preds, zero_division=0), "F1-Score": f1_score(y_te, preds, zero_division=0),
            "ROC-AUC": roc_auc_score(y_te, probs), "PR-AUC": average_precision_score(y_te, probs),
            "Brier Score": brier_score_loss(y_te, probs), "CV Mean": cv_sc.mean(), "CV Std": cv_sc.std(),
        })
        fpr, tpr, _ = roc_curve(y_te, probs)
        pr_p, pr_r, _ = precision_recall_curve(y_te, probs)
        roc_data[name] = (fpr, tpr, roc_auc_score(y_te, probs))
        pr_data[name] = (pr_r, pr_p, average_precision_score(y_te, probs))
        test_probs[name] = probs

    champ_oof = Pipeline([("prep", make_prep(num_cols, cat_cols)), ("model", specs["Logistic Regression (Calibrated)"][0]())])
    oof_probs = cross_val_predict(champ_oof, X, y, cv=cv, method="predict_proba")[:, 1]

    lr_full = Pipeline([("prep", make_prep(num_cols, cat_cols)), ("model", specs["Logistic Regression (Calibrated)"][0]())]).fit(X, y)
    rf_full = Pipeline([("prep", make_prep(num_cols, cat_cols)), ("model", specs["Random Forest (Balanced)"][0]())]).fit(X, y)
    gb_full = Pipeline([("prep", make_prep(num_cols, cat_cols)), ("model", specs["Gradient Boosting"][0]())]).fit(X, y)

    feat_names = [f.replace("num__", "").replace("cat__", "") for f in lr_full.named_steps["prep"].get_feature_names_out()]
    importances = {
        "Logistic Regression (Signed Coefs)": pd.DataFrame({"Feature": feat_names, "Importance": lr_full.named_steps["model"].coef_[0]}),
        "Random Forest (Importance)": pd.DataFrame({"Feature": feat_names, "Importance": rf_full.named_steps["model"].feature_importances_}),
        "Gradient Boosting (Importance)": pd.DataFrame({"Feature": feat_names, "Importance": gb_full.named_steps["model"].feature_importances_}),
    }

    role_medians = df_fe.groupby("JobRole")["MonthlyIncome"].median().to_dict()
    df_fe["RiskProbability"] = oof_probs
    df_fe["FullModelProb"] = lr_full.predict_proba(X)[:, 1]
    df_fe["ReasonCodes"] = df_fe.apply(lambda r: reason_codes(r, role_medians), axis=1)
    df_fe["TopDrivers"] = df_fe["ReasonCodes"].apply(lambda lst: "; ".join(lst[:3]))

    return {
        "df": df_fe, "feature_cols": feature_cols, "feature_names": feat_names, "lr_full": lr_full,
        "importances": importances, "benchmark": pd.DataFrame(bm_rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True),
        "roc_data": roc_data, "pr_data": pr_data, "test_probs": test_probs, "y_test": y_te,
        "role_medians": role_medians, "oof_auc": roc_auc_score(y, oof_probs), "oof_brier": brier_score_loss(y, oof_probs),
    }

def employee_contribs(row_df: pd.DataFrame, lr_full: Pipeline, feat_names: list[str]) -> pd.DataFrame:
    x_t = lr_full.named_steps["prep"].transform(row_df)[0]
    vals = x_t * lr_full.named_steps["model"].coef_[0]
    out = pd.DataFrame({"Feature": feat_names, "Contribution": vals, "Abs": np.abs(vals)})
    return out[out["Abs"] > 1e-6].sort_values("Abs", ascending=False)

# --- Load data & models ---
try:
    B = load_and_train()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

df_all = B["df"].copy()
feature_cols, lr_full, feat_names, role_medians, bm_df = B["feature_cols"], B["lr_full"], B["feature_names"], B["role_medians"], B["benchmark"]

# --- Sidebar filters & sliders ---
st.sidebar.title("🎛️ Filters & Controls")
all_depts = sorted(df_all["Department"].unique().tolist())
sel_depts = st.sidebar.multiselect("Department", all_depts, default=all_depts) or all_depts
avail_roles = sorted(df_all.loc[df_all["Department"].isin(sel_depts), "JobRole"].unique().tolist())
sel_roles = st.sidebar.multiselect("Job Role", avail_roles, default=avail_roles) or avail_roles
ot_opt = st.sidebar.radio("OverTime Status", ["All", "Yes", "No"], horizontal=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Risk Tier Thresholds")
low_thr = st.sidebar.slider("Low → Medium Cutoff", 0.10, 0.50, 0.30, 0.05, format="%.2f")
high_min = round(low_thr + 0.05, 2)
high_thr = st.sidebar.slider("Medium → High Cutoff", high_min, 0.90, max(0.60, high_min), 0.05, format="%.2f")
sel_tiers = st.sidebar.multiselect("Risk Category", TIER_ORDER, default=TIER_ORDER) or TIER_ORDER

df_all["RiskTier"] = risk_tiers(df_all["RiskProbability"], low_thr, high_thr)
mask = df_all["Department"].isin(sel_depts) & df_all["JobRole"].isin(sel_roles) & df_all["RiskTier"].isin(sel_tiers)
if ot_opt != "All":
    mask &= df_all["OverTime"] == ot_opt
df_filt = df_all.loc[mask].copy()

st.sidebar.markdown("---")
st.sidebar.caption(
    f"**Dataset:** `Palo Alto Networks.csv` ({len(df_all):,} rows × 31 raw cols)  \n"
    f"**Base Attrition:** {int(df_all['Attrition'].sum())} ({df_all['Attrition'].mean():.1%})  \n"
    f"**Scoring Model:** Logistic Regression (5-fold OOF)  \n"
    f"**OOF ROC-AUC:** {B['oof_auc']:.3f} | **Brier:** {B['oof_brier']:.4f}  \n\n"
    "ℹ️ *Employee IDs (`EMP-0001`–`EMP-1470`) are synthetic row identifiers; the source CSV has no ID column.*"
)

# --- Header & KPIs ---
st.title("Employee Attrition Risk Analytics")
st.caption("Palo Alto Networks HR Dataset · Predictive Risk Scoring, Departmental Diagnostics, Explainability & What-If Simulator")
if df_filt.empty:
    st.warning("No employees match the current filters. Broaden at least one sidebar filter.")
    st.stop()

n_filt = len(df_filt)
high_cnt, med_cnt = int((df_filt["RiskTier"] == "High Risk").sum()), int((df_filt["RiskTier"] == "Medium Risk").sum())
k1, k2, k3, k4, k5 = st.columns(5)
k1.markdown(kpi_html("Employees Shown", f"{n_filt:,}", f"of {len(df_all):,} total records"), unsafe_allow_html=True)
k2.markdown(kpi_html("Actual Attrition", f"{df_filt['Attrition'].mean():.1%}", f"{int(df_filt['Attrition'].sum())} historical departures"), unsafe_allow_html=True)
k3.markdown(kpi_html("High-Risk Count", f"{high_cnt:,}", f"{high_cnt/n_filt:.1%} (≥ {high_thr:.0%})", TIER_COLORS["High Risk"]), unsafe_allow_html=True)
k4.markdown(kpi_html("Medium-Risk Count", f"{med_cnt:,}", f"{med_cnt/n_filt:.1%} ({low_thr:.0%}–{high_thr:.0%})", TIER_COLORS["Medium Risk"]), unsafe_allow_html=True)
k5.markdown(kpi_html("Avg Predicted Risk", f"{df_filt['RiskProbability'].mean():.1%}", "5-fold out-of-fold probability"), unsafe_allow_html=True)
st.write("")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Attrition Risk Dashboard", "🧑‍💼 Employee Risk Profile", "🏢 Department Risk View", "🧠 Explainability & What-If"])

# === TAB 1: ATTRITION RISK DASHBOARD ===
with tab1:
    c1, c2 = st.columns([1.25, 1.0])
    with c1:
        fig_h = px.histogram(df_filt, x="RiskProbability", color="RiskTier", nbins=28, color_discrete_map=TIER_COLORS,
                             category_orders={"RiskTier": TIER_ORDER}, title="Predicted Attrition Probability Distribution",
                             labels={"RiskProbability": "Predicted Attrition Probability", "count": "Employees"})
        fig_h.add_vline(x=low_thr, line_dash="dash", line_color=TIER_COLORS["Medium Risk"], annotation_text=f"Med ({low_thr:.0%})", annotation_position="top right")
        fig_h.add_vline(x=high_thr, line_dash="dash", line_color=TIER_COLORS["High Risk"], annotation_text=f"High ({high_thr:.0%})", annotation_position="top right")
        fig_h.update_layout(xaxis_tickformat=".0%", bargap=0.05, legend_title_text="Risk Tier")
        st.plotly_chart(theme_fig(fig_h, 370), width="stretch")

    with c2:
        t_sum = df_filt.groupby("RiskTier", observed=False).agg(
            Employees=("EmployeeID", "count"), ActualLeft=("Attrition", "sum"),
            ActualRate=("Attrition", "mean"), AvgPred=("RiskProbability", "mean")
        ).reindex(TIER_ORDER).fillna(0).reset_index()
        fig_t = px.bar(t_sum, x="RiskTier", y="Employees", color="RiskTier", color_discrete_map=TIER_COLORS,
                       category_orders={"RiskTier": TIER_ORDER}, title="Headcount & Actual Attrition by Risk Tier",
                       text=t_sum.apply(lambda r: f"{int(r['Employees'])} ({r['ActualRate']:.0%} left)" if r["Employees"] > 0 else "0", axis=1))
        fig_t.update_traces(textposition="outside")
        fig_t.update_layout(showlegend=False, xaxis_title="", yaxis_title="Employees")
        st.plotly_chart(theme_fig(fig_t, 370), width="stretch")

    st.subheader("Risk Tier Calibration Check")
    cal = t_sum.copy()
    cal["Share"] = np.where(n_filt > 0, cal["Employees"] / n_filt, 0.0)
    cal = cal[["RiskTier", "Employees", "Share", "ActualLeft", "AvgPred", "ActualRate"]]
    cal.columns = ["Risk Tier", "Employees", "Share", "Actual Departures", "Avg Predicted Risk", "Observed Attrition Rate"]
    st.dataframe(cal.style.format({"Employees": "{:,.0f}", "Share": "{:.1%}", "Actual Departures": "{:,.0f}", "Avg Predicted Risk": "{:.1%}", "Observed Attrition Rate": "{:.1%}"}), hide_index=True, width="stretch")

    st.subheader("Actionable Employee Watchlist")
    wl_n = st.slider("Max rows shown in table", 10, 200, 30, 10)
    wl = df_filt.sort_values("RiskProbability", ascending=False)[[
        "EmployeeID", "Department", "JobRole", "RiskTier", "RiskProbability", "Attrition",
        "MonthlyIncome", "OverTime", "YearsAtCompany", "EngagementCompositeScore",
        "WorkloadStressFlag", "PromotionDelayedFlag", "TopDrivers"
    ]].copy()
    for col in ("Attrition", "WorkloadStressFlag", "PromotionDelayedFlag"):
        wl[col] = wl[col].map({1: "Yes", 0: "No"})
    wl.columns = ["Employee ID", "Department", "Job Role", "Risk Tier", "Risk Prob.", "Actual Left", "Monthly Income", "OverTime", "Yrs @ Co.", "Engagement (1–4)", "Stress Flag", "Promo Delay", "Top Flagged Drivers"]
    st.dataframe(wl.head(wl_n).style.format({"Risk Prob.": "{:.1%}", "Monthly Income": "${:,.0f}", "Engagement (1–4)": "{:.2f}"}), hide_index=True, width="stretch")
    st.download_button(f"⬇️ Download Filtered Watchlist CSV ({len(wl):,} rows)", wl.to_csv(index=False).encode("utf-8"), "attrition_risk_watchlist.csv", "text/csv")

# === TAB 2: EMPLOYEE RISK PROFILE ===
with tab2:
    st.subheader("Individual Employee Risk Lookup")
    emp_sorted = df_filt.sort_values("RiskProbability", ascending=False)
    labels = {r["EmployeeID"]: f"{r['EmployeeID']}  ·  {r['JobRole']} ({r['Department']})  ·  {r['RiskProbability']:.1%} [{r['RiskTier']}]" for _, r in emp_sorted.iterrows()}
    sel_emp = st.selectbox("Select Employee ID (highest to lowest risk in active filters)", emp_sorted["EmployeeID"].tolist(), format_func=lambda e: labels[e])
    row = df_all.loc[df_all["EmployeeID"] == sel_emp].iloc[0]
    p_val, tier_val, bcol = float(row["RiskProbability"]), str(row["RiskTier"]), TIER_COLORS[str(row["RiskTier"])]

    pl, pr = st.columns([1.0, 1.35])
    with pl:
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number", value=p_val * 100, number={"suffix": "%", "valueformat": ".1f"},
            title={"text": f"{sel_emp} — Attrition Risk"},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"}, "bar": {"color": bcol, "thickness": 0.28},
                "steps": [
                    {"range": [0, low_thr * 100], "color": "rgba(22,163,74,0.25)"},
                    {"range": [low_thr * 100, high_thr * 100], "color": "rgba(217,119,6,0.28)"},
                    {"range": [high_thr * 100, 100], "color": "rgba(220,38,38,0.28)"},
                ],
                "threshold": {"line": {"color": "rgba(100,116,139,0.95)", "width": 3}, "thickness": 0.85, "value": high_thr * 100},
            },
        ))
        st.plotly_chart(theme_fig(fig_g, 300), width="stretch")
        outcome = "Left Company (Attrition = 1)" if row["Attrition"] == 1 else "Retained (Attrition = 0)"
        st.markdown(f'<div style="text-align:center;"><span class="risk-badge" style="background:{bcol};">{tier_val.upper()}</span><div style="margin-top:0.5rem;font-size:0.86rem;opacity:0.8;">Historical Outcome: <b>{outcome}</b></div></div>', unsafe_allow_html=True)

    with pr:
        st.markdown(f"#### {sel_emp} — Profile Snapshot")
        for items in [
            [("Department", row["Department"]), ("Job Role", row["JobRole"]), ("Age / Marital", f"{int(row['Age'])} · {row['MaritalStatus']}")],
            [("Monthly Income", f"${int(row['MonthlyIncome']):,}"), ("OverTime", row["OverTime"]), ("Business Travel", row["BusinessTravel"].replace("_", " "))],
            [("Years @ Co. / Role", f"{int(row['YearsAtCompany'])} / {int(row['YearsInCurrentRole'])}"), ("Since Promotion", f"{int(row['YearsSinceLastPromotion'])} yrs"), ("Engagement Score", f"{row['EngagementCompositeScore']:.2f} / 4.00")],
            [("Job Satisfaction", SAT_LABELS[int(row["JobSatisfaction"])]), ("Work-Life Balance", SAT_LABELS[int(row["WorkLifeBalance"])]), ("Education", EDU_LABELS[int(row["Education"])])],
        ]:
            cols = st.columns(3)
            for col_obj, (lbl, val) in zip(cols, items):
                col_obj.metric(lbl, val)

    st.markdown("---")
    dl, dr = st.columns([1.3, 1.0])
    with dl:
        cdf = employee_contribs(pd.DataFrame([row[feature_cols]]), lr_full, feat_names).head(12).sort_values("Contribution")
        cdf["Direction"] = np.where(cdf["Contribution"] > 0, "Increases Risk", "Lowers Risk")
        fig_c = px.bar(cdf, x="Contribution", y="Feature", color="Direction", orientation="h",
                       color_discrete_map={"Increases Risk": "#dc2626", "Lowers Risk": "#16a34a"},
                       title="Top Individual Log-Odds Drivers (Logistic Regression)",
                       labels={"Contribution": "Log-Odds Contribution vs. Average Employee", "Feature": ""})
        fig_c.add_vline(x=0, line_color="rgba(128,128,128,0.6)")
        st.plotly_chart(theme_fig(fig_c, 390), width="stretch")
    with dr:
        st.markdown("#### Flagged Risk Factors")
        for r_txt in row["ReasonCodes"]:
            st.markdown(f"- {r_txt}")
        st.markdown("#### Suggested HR Actions")
        for a_txt in hr_actions(row, role_medians):
            st.markdown(f"- {a_txt}")
        st.caption("Note: Linear contributions reflect model associations, not proof of individual causation.")

# === TAB 3: DEPARTMENT-LEVEL RISK VIEW ===
with tab3:
    dept_agg = df_filt.groupby("Department", observed=False).agg(
        Employees=("EmployeeID", "count"), ActualRate=("Attrition", "mean"), AvgPredRisk=("RiskProbability", "mean"),
        HighRisk=("RiskTier", lambda s: int((s == "High Risk").sum())), MediumRisk=("RiskTier", lambda s: int((s == "Medium Risk").sum())),
        LowRisk=("RiskTier", lambda s: int((s == "Low Risk").sum())),
    ).reset_index().sort_values("AvgPredRisk", ascending=False)

    r1l, r1r = st.columns(2)
    with r1l:
        d_long = dept_agg.melt("Department", ["AvgPredRisk", "ActualRate"], "Metric", "Rate")
        d_long["Metric"] = d_long["Metric"].map({"AvgPredRisk": "Predicted Avg Risk", "ActualRate": "Actual Attrition Rate"})
        fig_d = px.bar(d_long, x="Department", y="Rate", color="Metric", barmode="group", text_auto=".1%",
                       color_discrete_map={"Predicted Avg Risk": "#2563eb", "Actual Attrition Rate": "#dc2626"},
                       title="Predicted Risk vs. Actual Attrition by Department", labels={"Rate": "Rate", "Department": ""})
        fig_d.update_layout(yaxis_tickformat=".0%", legend_title_text="")
        st.plotly_chart(theme_fig(fig_d, 360), width="stretch")

    with r1r:
        d_tier = dept_agg.melt("Department", ["LowRisk", "MediumRisk", "HighRisk"], "Tier", "Count")
        d_tier["Tier"] = d_tier["Tier"].map({"LowRisk": "Low Risk", "MediumRisk": "Medium Risk", "HighRisk": "High Risk"})
        fig_ds = px.bar(d_tier, x="Department", y="Count", color="Tier", color_discrete_map=TIER_COLORS,
                        category_orders={"Tier": TIER_ORDER}, title="Risk Tier Headcount by Department", text="Count",
                        labels={"Count": "Employees", "Department": ""})
        st.plotly_chart(theme_fig(fig_ds, 360), width="stretch")

    r2l, r2r = st.columns([1.25, 1.0])
    with r2l:
        role_agg = df_filt.groupby(["Department", "JobRole"], observed=False).agg(
            Employees=("EmployeeID", "count"), ActualLeft=("Attrition", "sum"), ActualRate=("Attrition", "mean"),
            AvgPredRisk=("RiskProbability", "mean"), HighRisk=("RiskTier", lambda s: int((s == "High Risk").sum())),
            AvgIncome=("MonthlyIncome", "mean"), OverTimeRate=("OverTime", lambda s: (s == "Yes").mean()),
        ).reset_index().sort_values("AvgPredRisk", ascending=True)
        fig_r = px.bar(role_agg, x="AvgPredRisk", y="JobRole", color="Department", orientation="h",
                       text=role_agg.apply(lambda r: f"{r['AvgPredRisk']:.1%} (n={int(r['Employees'])})", axis=1),
                       title="Average Predicted Risk by Job Role", labels={"AvgPredRisk": "Avg Predicted Risk", "JobRole": ""})
        fig_r.update_traces(textposition="outside")
        fig_r.update_layout(xaxis_tickformat=".0%")
        st.plotly_chart(theme_fig(fig_r, 420), width="stretch")

    with r2r:
        ot_dept = df_filt.groupby(["Department", "OverTime"], observed=False).agg(ActualRate=("Attrition", "mean")).reset_index()
        fig_ot = px.bar(ot_dept, x="Department", y="ActualRate", color="OverTime", barmode="group", text_auto=".1%",
                        color_discrete_map={"No": "#16a34a", "Yes": "#dc2626"},
                        title="Actual Attrition: OverTime vs. No OverTime", labels={"ActualRate": "Actual Attrition Rate", "Department": ""})
        fig_ot.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(theme_fig(fig_ot, 420), width="stretch")

    st.subheader("Department & Job Role Risk Summary")
    rd = role_agg.sort_values("AvgPredRisk", ascending=False)[["Department", "JobRole", "Employees", "ActualLeft", "ActualRate", "AvgPredRisk", "HighRisk", "OverTimeRate", "AvgIncome"]].copy()
    rd.columns = ["Department", "Job Role", "Employees", "Actual Left", "Actual Rate", "Avg Predicted Risk", "High-Risk Count", "OverTime Rate", "Avg Monthly Income"]
    st.dataframe(rd.style.format({"Actual Rate": "{:.1%}", "Avg Predicted Risk": "{:.1%}", "OverTime Rate": "{:.1%}", "Avg Monthly Income": "${:,.0f}"}), hide_index=True, width="stretch")
    st.download_button("⬇️ Download Role Risk Summary CSV", rd.to_csv(index=False).encode("utf-8"), "department_role_risk_summary.csv", "text/csv")

# === TAB 4: EXPLAINABILITY, WHAT-IF & BENCHMARK ===
with tab4:
    st.subheader("1. Global Feature Importance")
    imp_choice = st.selectbox("Model view", list(B["importances"].keys()))
    top_k = st.slider("Top features shown", 8, 25, 15, 1)
    idf = B["importances"][imp_choice].copy()
    if "Signed" in imp_choice:
        itop = idf.assign(Abs=idf["Importance"].abs()).sort_values("Abs", ascending=False).head(top_k).sort_values("Importance")
        itop["Effect"] = np.where(itop["Importance"] > 0, "Increases Attrition Risk", "Reduces Attrition Risk")
        fig_i = px.bar(itop, x="Importance", y="Feature", color="Effect", orientation="h",
                       color_discrete_map={"Increases Attrition Risk": "#dc2626", "Reduces Attrition Risk": "#16a34a"},
                       title=f"Top {top_k} Standardized Logistic Regression Coefficients", labels={"Importance": "Coefficient (log-odds)", "Feature": ""})
        fig_i.add_vline(x=0, line_color="rgba(128,128,128,0.6)")
    else:
        itop = idf.sort_values("Importance", ascending=False).head(top_k).sort_values("Importance")
        fig_i = px.bar(itop, x="Importance", y="Feature", orientation="h", color="Importance", color_continuous_scale="Blues",
                       title=f"Top {top_k} Features — {imp_choice}", labels={"Importance": "Normalized Importance", "Feature": ""})
        fig_i.update_layout(coloraxis_showscale=False)
    st.plotly_chart(theme_fig(fig_i, 440), width="stretch")

    st.markdown("---")
    st.subheader("2. Interactive What-If Retention Simulator")
    st.caption("Both baseline and simulated scores use the same full-dataset Logistic Regression model for an apples-to-apples delta (model sensitivity, not causal guarantees).")
    sim_id = st.selectbox("Starting employee", df_filt.sort_values("RiskProbability", ascending=False)["EmployeeID"].tolist(), key="sim_emp")
    b_row = df_all.loc[df_all["EmployeeID"] == sim_id].iloc[0]
    b_prob = float(b_row["FullModelProb"])
    b_tier = risk_tier_one(b_prob, low_thr, high_thr)

    s1, s2, s3 = st.columns(3)
    with s1:
        sim_ot = st.selectbox("OverTime", ["No", "Yes"], index=0 if b_row["OverTime"] == "No" else 1)
        sim_inc = st.slider("Monthly Income ($)", 1000, 20000, int(b_row["MonthlyIncome"]), 250)
        t_opts = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
        sim_trv = st.selectbox("Business Travel", t_opts, index=t_opts.index(b_row["BusinessTravel"]))
        sim_dst = st.slider("Distance From Home (mi)", 1, 30, int(b_row["DistanceFromHome"]))
    with s2:
        sim_js = st.slider("Job Satisfaction (1–4)", 1, 4, int(b_row["JobSatisfaction"]))
        sim_es = st.slider("Environment Satisfaction (1–4)", 1, 4, int(b_row["EnvironmentSatisfaction"]))
        sim_wlb = st.slider("Work-Life Balance (1–4)", 1, 4, int(b_row["WorkLifeBalance"]))
        sim_inv = st.slider("Job Involvement (1–4)", 1, 4, int(b_row["JobInvolvement"]))
    with s3:
        sim_rs = st.slider("Relationship Satisfaction (1–4)", 1, 4, int(b_row["RelationshipSatisfaction"]))
        sim_stk = st.slider("Stock Option Level (0–3)", 0, 3, int(b_row["StockOptionLevel"]))
        sim_pro = st.slider("Years Since Last Promotion", 0, 15, int(b_row["YearsSinceLastPromotion"]))

    drop_cols = {"RiskProbability", "FullModelProb", "ReasonCodes", "TopDrivers", "RiskTier", "IncomeToExperienceRatio", "PromotionDelayRatio", "PromotionDelayedFlag", "EngagementCompositeScore", "WorkloadStressFlag", "TenureToAgeRatio", "IncomePerJobLevel"}
    sim_df = pd.DataFrame([b_row[[c for c in df_all.columns if c not in drop_cols]]])
    for col, val in [("OverTime", sim_ot), ("MonthlyIncome", sim_inc), ("BusinessTravel", sim_trv), ("DistanceFromHome", sim_dst),
                     ("JobSatisfaction", sim_js), ("EnvironmentSatisfaction", sim_es), ("WorkLifeBalance", sim_wlb), ("JobInvolvement", sim_inv),
                     ("RelationshipSatisfaction", sim_rs), ("StockOptionLevel", sim_stk), ("YearsSinceLastPromotion", sim_pro)]:
        sim_df.loc[:, col] = val
    sim_prob = float(lr_full.predict_proba(engineer_features(sim_df)[feature_cols])[0, 1])
    sim_tier = risk_tier_one(sim_prob, low_thr, high_thr)

    w1, w2, w3, w4 = st.columns([1, 1, 1, 1.5])
    w1.metric("Baseline Risk", f"{b_prob:.1%}", b_tier)
    w2.metric("Simulated Risk", f"{sim_prob:.1%}", f"{(sim_prob - b_prob) * 100:+.1f} pp", delta_color="inverse")
    w3.metric("Tier Shift", f"{b_tier.split()[0]} → {sim_tier.split()[0]}")
    with w4:
        fig_s = go.Figure(go.Bar(x=["Baseline", "Simulated"], y=[b_prob, sim_prob], marker_color=[TIER_COLORS[b_tier], TIER_COLORS[sim_tier]], text=[f"{b_prob:.1%}", f"{sim_prob:.1%}"], textposition="outside"))
        fig_s.add_hline(y=low_thr, line_dash="dash", line_color=TIER_COLORS["Medium Risk"])
        fig_s.add_hline(y=high_thr, line_dash="dash", line_color=TIER_COLORS["High Risk"])
        fig_s.update_layout(yaxis_range=[0, max(1.0, b_prob + 0.15, sim_prob + 0.15)], yaxis_tickformat=".0%", title="Before vs. After Simulation")
        st.plotly_chart(theme_fig(fig_s, 230), width="stretch")

    st.markdown("---")
    st.subheader("3. Model Comparison & Evaluation (80/20 Stratified Test Set @ 0.50)")
    bmd = bm_df.copy()
    bmd["5-Fold CV ROC-AUC"] = bmd.apply(lambda r: f"{r['CV Mean']:.4f} ± {r['CV Std']:.4f}", axis=1)
    bmd = bmd[["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC", "Brier Score", "5-Fold CV ROC-AUC"]]
    st.dataframe(bmd.style.format({"Accuracy": "{:.2%}", "Precision": "{:.2%}", "Recall": "{:.2%}", "F1-Score": "{:.4f}", "ROC-AUC": "{:.4f}", "PR-AUC": "{:.4f}", "Brier Score": "{:.4f}"}), hide_index=True, width="stretch")

    rl, rr = st.columns(2)
    y_test = B["y_test"]
    with rl:
        fig_roc = go.Figure()
        for nm, (fpr, tpr, auc_v) in B["roc_data"].items():
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{nm} ({auc_v:.3f})"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random (0.500)", line=dict(dash="dash", color="gray")))
        fig_roc.update_layout(title="ROC Curves (Test Set)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate (Recall)", legend=dict(font=dict(size=10), y=0.02, x=0.98, xanchor="right", yanchor="bottom"))
        st.plotly_chart(theme_fig(fig_roc, 390), width="stretch")
    with rr:
        fig_pr = go.Figure()
        for nm, (rc, pc, ap_v) in B["pr_data"].items():
            fig_pr.add_trace(go.Scatter(x=rc, y=pc, mode="lines", name=f"{nm} ({ap_v:.3f})"))
        fig_pr.add_hline(y=float(y_test.mean()), line_dash="dash", line_color="gray", annotation_text=f"Baseline ({y_test.mean():.1%})", annotation_position="top right")
        fig_pr.update_layout(title="Precision-Recall Curves (Test Set)", xaxis_title="Recall", yaxis_title="Precision", legend=dict(font=dict(size=10), y=0.98, x=0.98, xanchor="right", yanchor="top"))
        st.plotly_chart(theme_fig(fig_pr, 390), width="stretch")

    st.markdown("#### Threshold Explorer & Confusion Matrix")
    cl, cr = st.columns([1.0, 1.2])
    with cl:
        sel_m = st.selectbox("Model to inspect", bm_df["Model"].tolist(), key="cm_m")
        eval_t = st.slider("Classification Threshold", 0.10, 0.90, 0.50, 0.05, key="cm_t")
        preds_s = (B["test_probs"][sel_m] >= eval_t).astype(int)
        t1, t2 = st.columns(2)
        t1.metric("Accuracy", f"{accuracy_score(y_test, preds_s):.2%}")
        t2.metric("Precision", f"{precision_score(y_test, preds_s, zero_division=0):.2%}")
        t3, t4 = st.columns(2)
        t3.metric("Recall", f"{recall_score(y_test, preds_s, zero_division=0):.2%}")
        t4.metric("F1-Score", f"{f1_score(y_test, preds_s, zero_division=0):.4f}")
        st.caption(f"Test set: **{len(y_test)}** employees (**{int(y_test.sum())}** left, **{int((y_test==0).sum())}** stayed).")
    with cr:
        fig_cm = px.imshow(confusion_matrix(y_test, preds_s), text_auto=True, x=["Predicted Stay", "Predicted Leave"], y=["Actual Stay", "Actual Leave"], color_continuous_scale="Blues", title=f"Confusion Matrix — {sel_m} @ {eval_t:.2f}")
        fig_cm.update_layout(coloraxis_showscale=False)
        st.plotly_chart(theme_fig(fig_cm, 310), width="stretch")
