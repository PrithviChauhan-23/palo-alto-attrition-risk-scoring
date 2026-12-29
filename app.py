"""Employee Attrition Risk Dashboard — Palo Alto Networks Dataset."""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

# ---------------------------------------------------------------------------
# Configuration & palette
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Employee Attrition Risk",
    layout="wide",
    initial_sidebar_state="expanded",
)

RANDOM_STATE = 42
SAT_LABELS = {1: "1 / Low", 2: "2 / Medium", 3: "3 / High", 4: "4 / Very High"}
EDU_LABELS = {1: "Below College", 2: "College", 3: "Bachelor", 4: "Master", 5: "Doctor"}

TIER_ORDER = ["Low Risk", "Medium Risk", "High Risk"]
TIER_COLORS = {
    "Low Risk": "#3B6E5C",     # muted sage
    "Medium Risk": "#B7791F",  # muted ochre
    "High Risk": "#A63A3A",    # muted brick
}
PALETTE = {
    "slate": "#334155",
    "steel": "#2B5B84",
    "muted": "#64748B",
    "grid": "rgba(148, 163, 184, 0.20)",
    "axis": "rgba(148, 163, 184, 0.35)",
}
MODEL_COLORS = {
    "Logistic Regression (Calibrated)": "#2B5B84",
    "Logistic Regression (Balanced)": "#64748B",
    "Random Forest (Balanced)": "#3B6E5C",
    "Gradient Boosting": "#B7791F",
    "Gradient Boosting (Weighted)": "#94A3B8",
}

FONT_STACK = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"

# Minimal CSS on native Streamlit elements; works cleanly in light and dark mode.
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1240px;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(148, 163, 184, 0.25);
        }
        [data-testid="stMetric"] {
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 6px;
            padding: 12px 14px;
            background: transparent;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.75rem;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            opacity: 0.72;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.50rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
        }
        [data-testid="stMetricDelta"] {
            font-size: 0.80rem;
        }
        h1 {
            font-size: 1.7rem !important;
            font-weight: 600 !important;
            letter-spacing: -0.02em;
            padding-bottom: 0.1rem !important;
        }
        h2, h3 {
            font-weight: 600 !important;
            letter-spacing: -0.01em;
        }
        .subtitle {
            color: #64748B;
            font-size: 0.90rem;
            margin-top: -0.35rem;
            margin-bottom: 1.1rem;
        }
        .note {
            color: #64748B;
            font-size: 0.82rem;
            margin-top: -0.45rem;
            margin-bottom: 0.65rem;
        }
        .tier-tag {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid currentColor;
            letter-spacing: 0.02em;
        }
        hr {
            margin: 1.25rem 0;
            border-color: rgba(148, 163, 184, 0.22);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers & domain logic
# ---------------------------------------------------------------------------
def base_fig(fig: go.Figure, height: int = 340, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=margin or dict(l=12, r=18, t=48, b=20),
        font=dict(family=FONT_STACK, size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="left",
            x=0,
            title_text="",
            font=dict(size=11),
        ),
        hoverlabel=dict(bgcolor="#1E293B", font_color="#F8FAFC", bordercolor="#1E293B"),
    )
    fig.update_xaxes(showgrid=False, linecolor=PALETTE["axis"], tickfont=dict(size=11))
    fig.update_yaxes(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["axis"], tickfont=dict(size=11))
    return fig


def risk_tier_one(p: float, low_t: float, high_t: float) -> str:
    pr = round(float(p), 6)
    if pr >= round(float(high_t), 6):
        return "High Risk"
    if pr >= round(float(low_t), 6):
        return "Medium Risk"
    return "Low Risk"


def risk_tiers(probs: pd.Series, low_t: float, high_t: float) -> pd.Series:
    p = probs.astype(float).round(6)
    lt = round(float(low_t), 6)
    ht = round(float(high_t), 6)
    return pd.Series(
        np.where(p >= ht, "High Risk", np.where(p >= lt, "Medium Risk", "Low Risk")),
        index=probs.index,
    )


def resolve_csv_path() -> Path:
    here = Path(__file__).resolve().parent
    for p in [
        Path("Palo Alto Networks.csv"),
        here / "Palo Alto Networks.csv",
        here / "data" / "Palo Alto Networks.csv",
    ]:
        if p.exists():
            return p
    raise FileNotFoundError("Could not find 'Palo Alto Networks.csv'. Place it next to app.py.")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["IncomeToExperienceRatio"] = out["MonthlyIncome"] / (out["TotalWorkingYears"] + 1.0)
    out["PromotionDelayRatio"] = out["YearsSinceLastPromotion"] / (out["YearsAtCompany"] + 1.0)
    out["PromotionDelayedFlag"] = ((out["YearsAtCompany"] >= 3) & (out["YearsSinceLastPromotion"] >= 2)).astype(int)
    eng_cols = [
        "JobSatisfaction",
        "EnvironmentSatisfaction",
        "RelationshipSatisfaction",
        "JobInvolvement",
        "WorkLifeBalance",
    ]
    out["EngagementCompositeScore"] = out[eng_cols].mean(axis=1)
    out["WorkloadStressFlag"] = ((out["OverTime"] == "Yes") & (out["WorkLifeBalance"] <= 2)).astype(int)
    out["TenureToAgeRatio"] = out["YearsAtCompany"] / out["Age"].clip(lower=1)
    out["IncomePerJobLevel"] = out["MonthlyIncome"] / out["JobLevel"].clip(lower=1)
    return out


def reason_codes(row: pd.Series, role_medians: dict) -> list[str]:
    out = []
    if row["WorkloadStressFlag"] == 1:
        out.append("Workload stress (overtime + low work-life balance)")
    elif row["OverTime"] == "Yes":
        out.append("Works overtime")
    if row["BusinessTravel"] == "Travel_Frequently":
        out.append("Frequent business travel")
    for col, lbl in [
        ("JobSatisfaction", "job satisfaction"),
        ("EnvironmentSatisfaction", "environment satisfaction"),
        ("WorkLifeBalance", "work-life balance"),
        ("JobInvolvement", "job involvement"),
    ]:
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
    return out or ["No major rule-based risk flags triggered"]


def hr_actions(row: pd.Series, role_medians: dict) -> list[str]:
    acts = []
    if row["OverTime"] == "Yes" or row["WorkloadStressFlag"] == 1:
        acts.append("Review workload and overtime allocation across the team.")
    med = role_medians.get(row["JobRole"], row["MonthlyIncome"])
    if row["MonthlyIncome"] < 0.85 * med or row["StockOptionLevel"] == 0:
        acts.append("Benchmark total compensation and review equity refresh eligibility.")
    if row["PromotionDelayedFlag"] == 1:
        acts.append("Hold a career-path discussion with clear promotion milestones.")
    if row["JobSatisfaction"] <= 2 or row["EnvironmentSatisfaction"] <= 2:
        acts.append("Schedule a stay interview covering role fit and team environment.")
    if row["BusinessTravel"] == "Travel_Frequently":
        acts.append("Consider travel rotation or remote/hybrid alternatives.")
    if row["YearsAtCompany"] <= 2:
        acts.append("Add mentoring support and structured 90-day check-ins.")
    return acts or ["Maintain regular recognition and scheduled growth check-ins."]


# ---------------------------------------------------------------------------
# Model training (cached across reruns)
# ---------------------------------------------------------------------------
def make_prep(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])


def get_models() -> dict:
    return {
        "Logistic Regression (Calibrated)": (
            lambda: LogisticRegression(C=0.5, max_iter=1500, random_state=RANDOM_STATE),
            False,
        ),
        "Logistic Regression (Balanced)": (
            lambda: LogisticRegression(C=0.5, max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE),
            False,
        ),
        "Random Forest (Balanced)": (
            lambda: RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        ),
        "Gradient Boosting": (
            lambda: GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE
            ),
            False,
        ),
        "Gradient Boosting (Weighted)": (
            lambda: GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE
            ),
            True,
        ),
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


@st.cache_resource(show_spinner="Training attrition models and computing out-of-fold scores...")
def load_and_train() -> dict:
    raw = pd.read_csv(resolve_csv_path())
    raw.columns = [c.strip() for c in raw.columns]
    if raw["Attrition"].dtype == object:
        raw["Attrition"] = raw["Attrition"].astype(str).str.strip().map({"Yes": 1, "No": 0}).astype(int)
    else:
        raw["Attrition"] = raw["Attrition"].astype(int)

    df = raw.copy()
    df.insert(0, "EmployeeID", [f"EMP-{i + 1:04d}" for i in range(len(df))])
    df_fe = engineer_features(df)

    feature_cols = [c for c in df_fe.columns if c not in ("Attrition", "EmployeeID")]
    X, y = df_fe[feature_cols], df_fe["Attrition"].values
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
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
            "Model": name,
            "Accuracy": accuracy_score(y_te, preds),
            "Precision": precision_score(y_te, preds, zero_division=0),
            "Recall": recall_score(y_te, preds, zero_division=0),
            "F1-Score": f1_score(y_te, preds, zero_division=0),
            "ROC-AUC": roc_auc_score(y_te, probs),
            "PR-AUC": average_precision_score(y_te, probs),
            "Brier Score": brier_score_loss(y_te, probs),
            "CV Mean": cv_sc.mean(),
            "CV Std": cv_sc.std(),
        })
        fpr, tpr, _ = roc_curve(y_te, probs)
        pr_p, pr_r, _ = precision_recall_curve(y_te, probs)
        roc_data[name] = (fpr, tpr, roc_auc_score(y_te, probs))
        pr_data[name] = (pr_r, pr_p, average_precision_score(y_te, probs))
        test_probs[name] = probs

    champ_oof = Pipeline([
        ("prep", make_prep(num_cols, cat_cols)),
        ("model", specs["Logistic Regression (Calibrated)"][0]()),
    ])
    oof_probs = cross_val_predict(champ_oof, X, y, cv=cv, method="predict_proba")[:, 1]

    lr_full = Pipeline([
        ("prep", make_prep(num_cols, cat_cols)),
        ("model", specs["Logistic Regression (Calibrated)"][0]()),
    ]).fit(X, y)
    rf_full = Pipeline([
        ("prep", make_prep(num_cols, cat_cols)),
        ("model", specs["Random Forest (Balanced)"][0]()),
    ]).fit(X, y)
    gb_full = Pipeline([
        ("prep", make_prep(num_cols, cat_cols)),
        ("model", specs["Gradient Boosting"][0]()),
    ]).fit(X, y)

    feat_names = [
        f.replace("num__", "").replace("cat__", "")
        for f in lr_full.named_steps["prep"].get_feature_names_out()
    ]
    importances = {
        "Logistic Regression (Signed Coefs)": pd.DataFrame({
            "Feature": feat_names,
            "Importance": lr_full.named_steps["model"].coef_[0],
        }),
        "Random Forest (Importance)": pd.DataFrame({
            "Feature": feat_names,
            "Importance": rf_full.named_steps["model"].feature_importances_,
        }),
        "Gradient Boosting (Importance)": pd.DataFrame({
            "Feature": feat_names,
            "Importance": gb_full.named_steps["model"].feature_importances_,
        }),
    }

    role_medians = df_fe.groupby("JobRole")["MonthlyIncome"].median().to_dict()
    df_fe["RiskProbability"] = oof_probs
    df_fe["FullModelProb"] = lr_full.predict_proba(X)[:, 1]
    df_fe["ReasonCodes"] = df_fe.apply(lambda r: reason_codes(r, role_medians), axis=1)
    df_fe["TopDrivers"] = df_fe["ReasonCodes"].apply(lambda lst: "; ".join(lst[:3]))

    return {
        "raw_cols": [c for c in raw.columns if c != "Attrition"],
        "df": df_fe,
        "feature_cols": feature_cols,
        "feature_names": feat_names,
        "lr_full": lr_full,
        "importances": importances,
        "benchmark": pd.DataFrame(bm_rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True),
        "roc_data": roc_data,
        "pr_data": pr_data,
        "test_probs": test_probs,
        "y_test": y_te,
        "role_medians": role_medians,
        "oof_auc": roc_auc_score(y, oof_probs),
        "oof_brier": brier_score_loss(y, oof_probs),
    }


def employee_contribs(row_df: pd.DataFrame, lr_full: Pipeline, feat_names: list[str]) -> pd.DataFrame:
    x_t = lr_full.named_steps["prep"].transform(row_df)[0]
    vals = x_t * lr_full.named_steps["model"].coef_[0]
    out = pd.DataFrame({"Feature": feat_names, "Contribution": vals, "Abs": np.abs(vals)})
    return out[out["Abs"] > 1e-6].sort_values("Abs", ascending=False)


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------
def build_risk_histogram(df: pd.DataFrame, low_t: float, high_t: float) -> go.Figure:
    """Exact 5% bins aligned to slider increments so bars never mix risk tiers."""
    probs_pct = np.round(df["RiskProbability"].to_numpy(dtype=float) * 100.0, 4)
    bin_idx = np.clip(np.floor(probs_pct / 5.0).astype(int), 0, 19)
    counts = np.bincount(bin_idx, minlength=20)

    low_pct = int(round(low_t * 100))
    high_pct = int(round(high_t * 100))

    centers = (np.arange(20) * 5.0 + 2.5) / 100.0
    bin_labels = [f"{i * 5}–{(i + 1) * 5}%" for i in range(20)]
    tier_per_bin = np.array([
        "High Risk" if i * 5 >= high_pct else ("Medium Risk" if i * 5 >= low_pct else "Low Risk")
        for i in range(20)
    ])

    fig = go.Figure()
    for tier in TIER_ORDER:
        mask = tier_per_bin == tier
        if not mask.any():
            continue
        fig.add_trace(
            go.Bar(
                x=centers[mask],
                y=counts[mask],
                width=0.045,
                name=tier,
                marker_color=TIER_COLORS[tier],
                customdata=np.array(bin_labels)[mask],
                hovertemplate="<b>%{customdata}</b><br>Employees: %{y}<br>Tier: " + tier + "<extra></extra>",
            )
        )

    fig.add_vline(x=low_t, line_width=1.4, line_dash="dash", line_color=TIER_COLORS["Medium Risk"])
    fig.add_vline(x=high_t, line_width=1.4, line_dash="dash", line_color=TIER_COLORS["High Risk"])

    close = abs(high_t - low_t) <= 0.14
    fig.add_annotation(
        x=low_t, y=1.01, yref="paper", text=f"Med ({low_pct}%)",
        showarrow=False, xanchor="right" if close else "center",
        font=dict(size=11, color=TIER_COLORS["Medium Risk"]),
    )
    fig.add_annotation(
        x=high_t, y=1.01, yref="paper", text=f"High ({high_pct}%)",
        showarrow=False, xanchor="left" if close else "center",
        font=dict(size=11, color=TIER_COLORS["High Risk"]),
    )

    fig.update_layout(barmode="overlay", bargap=0.05)
    base_fig(fig, height=340, margin=dict(l=12, r=18, t=58, b=24))
    fig.update_xaxes(title_text="Predicted probability", range=[0.0, 1.0], tickformat=".0%", dtick=0.1)
    fig.update_yaxes(title_text="Employees")
    return fig


def build_risk_bullet(p_val: float, low_t: float, high_t: float) -> go.Figure:
    """Clean horizontal risk scale replacing a rainbow gauge."""
    fig = go.Figure()
    zones = [
        ("Low", low_t * 100, "rgba(59, 110, 92, 0.20)"),
        ("Medium", (high_t - low_t) * 100, "rgba(183, 121, 31, 0.22)"),
        ("High", (1.0 - high_t) * 100, "rgba(166, 58, 58, 0.22)"),
    ]
    for label, span, color in zones:
        fig.add_trace(
            go.Bar(
                y=[""], x=[span], orientation="h", name=label,
                marker_color=color, hoverinfo="skip", showlegend=False, width=0.52,
            )
        )
    tier = risk_tier_one(p_val, low_t, high_t)
    fig.add_trace(
        go.Scatter(
            x=[p_val * 100], y=[""], mode="markers",
            marker=dict(size=14, color=TIER_COLORS[tier], line=dict(width=2, color="#FFFFFF")),
            hovertemplate=f"Score: {p_val:.1%} ({tier})<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_vline(x=low_t * 100, line_width=1.2, line_dash="dash", line_color=TIER_COLORS["Medium Risk"])
    fig.add_vline(x=high_t * 100, line_width=1.2, line_dash="dash", line_color=TIER_COLORS["High Risk"])
    fig.update_layout(
        barmode="stack",
        height=92,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=6, r=10, t=12, b=28),
        font=dict(family=FONT_STACK, size=11),
    )
    fig.update_xaxes(range=[0, 100], ticksuffix="%", dtick=20, showgrid=False, linecolor=PALETTE["axis"])
    fig.update_yaxes(showticklabels=False, showgrid=False)
    return fig


def build_confusion_heatmap(cm: np.ndarray, model_name: str, eval_t: float) -> go.Figure:
    z = cm.astype(float)
    zmax = max(float(z.max()), 1.0)
    text_colors = [["#F8FAFC" if v / zmax > 0.52 else "#1E293B" for v in row] for row in z]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Predicted Stay", "Predicted Leave"],
            y=["Actual Stay", "Actual Leave"],
            colorscale=[[0.0, "#F1F5F9"], [0.5, "#6488A4"], [1.0, "#1E3A5F"]],
            showscale=False,
            hovertemplate="%{y} / %{x}: %{z:.0f}<extra></extra>",
        )
    )
    for i in range(2):
        for j in range(2):
            fig.add_annotation(
                x=j, y=i, text=f"{int(cm[i, j])}",
                showarrow=False,
                font=dict(size=16, color=text_colors[i][j], family=FONT_STACK),
            )
    fig.update_layout(
        title=dict(text=f"{model_name} @ {eval_t:.2f}", font=dict(size=13)),
        height=290,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=16, r=16, t=44, b=20),
        font=dict(family=FONT_STACK, size=12),
    )
    fig.update_yaxes(autorange="reversed")
    return fig


# ---------------------------------------------------------------------------
# App layout
# ---------------------------------------------------------------------------
def main() -> None:
    try:
        B = load_and_train()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    df_all = B["df"].copy()
    feature_cols = B["feature_cols"]
    lr_full = B["lr_full"]
    feat_names = B["feature_names"]
    role_medians = B["role_medians"]
    bm_df = B["benchmark"]

    # ---- Sidebar ----------------------------------------------------------
    with st.sidebar:
        st.subheader("Filters")
        all_depts = sorted(df_all["Department"].unique().tolist())
        sel_depts = st.multiselect("Department", all_depts, default=all_depts) or all_depts
        avail_roles = sorted(df_all.loc[df_all["Department"].isin(sel_depts), "JobRole"].unique().tolist())
        sel_roles = st.multiselect("Job role", avail_roles, default=avail_roles) or avail_roles
        ot_opt = st.radio("Overtime", ["All", "Yes", "No"], horizontal=True)

        st.divider()
        st.subheader("Risk thresholds")
        low_thr = st.slider("Medium risk cutoff", 0.10, 0.50, 0.30, 0.05, format="%.2f")
        high_min = round(low_thr + 0.05, 2)
        high_thr = st.slider("High risk cutoff", high_min, 0.90, max(0.60, high_min), 0.05, format="%.2f")
        sel_tiers = st.multiselect("Show tiers", TIER_ORDER, default=TIER_ORDER) or TIER_ORDER

        st.divider()
        st.caption(
            f"Source: `Palo Alto Networks.csv` ({len(df_all):,} rows, 31 cols)\n\n"
            f"Baseline attrition: {int(df_all['Attrition'].sum())} ({df_all['Attrition'].mean():.1%})\n\n"
            f"Scoring: 5-fold OOF Logistic Regression  \n"
            f"ROC-AUC: {B['oof_auc']:.3f} · Brier: {B['oof_brier']:.4f}\n\n"
            "Note: IDs (`EMP-0001`–`EMP-1470`) are synthetic row identifiers."
        )

    df_all["RiskTier"] = risk_tiers(df_all["RiskProbability"], low_thr, high_thr)
    mask = (
        df_all["Department"].isin(sel_depts)
        & df_all["JobRole"].isin(sel_roles)
        & df_all["RiskTier"].isin(sel_tiers)
    )
    if ot_opt != "All":
        mask &= df_all["OverTime"] == ot_opt
    df_filt = df_all.loc[mask].copy()

    # ---- Header -----------------------------------------------------------
    st.title("Employee Attrition Risk")
    st.markdown(
        f'<div class="subtitle">'
        f"Palo Alto Networks dataset · {len(df_all):,} employees · "
        f"5-fold OOF ROC-AUC {B['oof_auc']:.3f}"
        f"</div>",
        unsafe_allow_html=True,
    )

    if df_filt.empty:
        st.warning("No employees match the current filters. Adjust the sidebar selections.")
        st.stop()

    n_filt = len(df_filt)
    high_cnt = int((df_filt["RiskTier"] == "High Risk").sum())
    med_cnt = int((df_filt["RiskTier"] == "Medium Risk").sum())
    low_pct_lbl = int(round(low_thr * 100))
    high_pct_lbl = int(round(high_thr * 100))

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Employees", f"{n_filt:,}", f"of {len(df_all):,} total")
    k2.metric("Actual attrition", f"{df_filt['Attrition'].mean():.1%}", f"{int(df_filt['Attrition'].sum())} departed")
    k3.metric(f"High risk (≥{high_pct_lbl}%)", f"{high_cnt:,}", f"{high_cnt / n_filt:.1%} of view")
    k4.metric(
        f"Medium ({low_pct_lbl}–{high_pct_lbl - 1}%)",
        f"{med_cnt:,}",
        f"{med_cnt / n_filt:.1%} of view",
    )
    k5.metric("Avg predicted risk", f"{df_filt['RiskProbability'].mean():.1%}", "5-fold OOF mean")

    st.write("")
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Overview", "Employee Profile", "Departments", "Model & What-If"]
    )

    # =======================================================================
    # TAB 1: OVERVIEW
    # =======================================================================
    with tab1:
        c1, c2 = st.columns([1.3, 1.0], gap="large")
        with c1:
            st.subheader("Risk score distribution")
            st.markdown(
                '<div class="note">Fixed 5% bins aligned to the threshold sliders so tier colors split cleanly at each cutoff.</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(build_risk_histogram(df_filt, low_thr, high_thr), width="stretch")

        with c2:
            st.subheader("Headcount by risk tier")
            st.markdown(
                '<div class="note">Bar labels show employee count and observed departure rate.</div>',
                unsafe_allow_html=True,
            )
            t_sum = (
                df_filt.groupby("RiskTier", observed=False)
                .agg(
                    Employees=("EmployeeID", "count"),
                    ActualLeft=("Attrition", "sum"),
                    ActualRate=("Attrition", "mean"),
                    AvgPred=("RiskProbability", "mean"),
                )
                .reindex(TIER_ORDER)
                .fillna(0)
                .reset_index()
            )
            fig_t = go.Figure(
                go.Bar(
                    x=t_sum["RiskTier"],
                    y=t_sum["Employees"],
                    marker_color=[TIER_COLORS[t] for t in t_sum["RiskTier"]],
                    text=[
                        f"{int(r['Employees']):,} ({r['ActualRate']:.0%})" if r["Employees"] > 0 else "0"
                        for _, r in t_sum.iterrows()
                    ],
                    textposition="outside",
                    hovertemplate="%{x}<br>Employees: %{y:,}<extra></extra>",
                )
            )
            max_cnt = max(float(t_sum["Employees"].max()), 1.0)
            base_fig(fig_t, height=340, margin=dict(l=12, r=18, t=34, b=24))
            fig_t.update_yaxes(title_text="Employees", range=[0, max_cnt * 1.18])
            fig_t.update_xaxes(title_text=None)
            st.plotly_chart(fig_t, width="stretch")

        st.subheader("Tier calibration")
        cal = t_sum.copy()
        cal["SharePct"] = np.where(n_filt > 0, cal["Employees"] / n_filt * 100.0, 0.0)
        cal["AvgPredPct"] = cal["AvgPred"] * 100.0
        cal["ActualRatePct"] = cal["ActualRate"] * 100.0
        cal_disp = cal[["RiskTier", "Employees", "SharePct", "ActualLeft", "AvgPredPct", "ActualRatePct"]]
        cal_disp.columns = [
            "Risk Tier", "Employees", "Share", "Actual Departures", "Avg Predicted", "Observed Rate",
        ]
        st.dataframe(
            cal_disp,
            hide_index=True,
            width="stretch",
            column_config={
                "Employees": st.column_config.NumberColumn("Employees", format="%d"),
                "Share": st.column_config.NumberColumn("Share", format="%.1f%%"),
                "Actual Departures": st.column_config.NumberColumn("Actual Departures", format="%d"),
                "Avg Predicted": st.column_config.NumberColumn("Avg Predicted", format="%.1f%%"),
                "Observed Rate": st.column_config.NumberColumn("Observed Rate", format="%.1f%%"),
            },
        )

        st.subheader("Watchlist")
        wctrl1, wctrl2 = st.columns([2.2, 1.0])
        with wctrl1:
            wl_n = st.slider("Rows displayed", 10, 200, 30, 10)
        wl_raw = df_filt.sort_values("RiskProbability", ascending=False)[[
            "EmployeeID", "Department", "JobRole", "RiskTier", "RiskProbability",
            "Attrition", "MonthlyIncome", "OverTime", "YearsAtCompany",
            "EngagementCompositeScore", "WorkloadStressFlag", "PromotionDelayedFlag", "TopDrivers",
        ]].copy()

        for col in ("Attrition", "WorkloadStressFlag", "PromotionDelayedFlag"):
            wl_raw[col] = wl_raw[col].map({1: "Yes", 0: "No"})

        wl_export = wl_raw.copy()
        wl_export.columns = [
            "Employee ID", "Department", "Job Role", "Risk Tier", "Risk Prob.",
            "Actual Left", "Monthly Income", "OverTime", "Yrs @ Co.",
            "Engagement (1-4)", "Stress Flag", "Promo Delay", "Top Drivers",
        ]

        wl_disp = wl_raw.head(wl_n).copy()
        wl_disp["RiskProbability"] = wl_disp["RiskProbability"] * 100.0
        wl_disp.columns = [
            "ID", "Department", "Job Role", "Tier", "Risk %",
            "Left", "Monthly Income", "OverTime", "Tenure",
            "Engagement", "Stress", "Promo Delay", "Top Drivers",
        ]

        with wctrl2:
            st.write("")
            st.download_button(
                f"Export CSV ({len(wl_export):,} rows)",
                data=wl_export.to_csv(index=False).encode("utf-8"),
                file_name="attrition_risk_watchlist.csv",
                mime="text/csv",
                width="stretch",
            )

        st.dataframe(
            wl_disp,
            hide_index=True,
            width="stretch",
            column_config={
                "ID": st.column_config.TextColumn("ID", width="small"),
                "Tier": st.column_config.TextColumn("Tier", width="small"),
                "Risk %": st.column_config.ProgressColumn(
                    "Risk %", min_value=0.0, max_value=100.0, format="%.1f%%"
                ),
                "Monthly Income": st.column_config.NumberColumn("Monthly Income", format="$%d"),
                "Tenure": st.column_config.NumberColumn("Tenure (yrs)", format="%d"),
                "Engagement": st.column_config.NumberColumn("Engagement", format="%.2f"),
                "Top Drivers": st.column_config.TextColumn("Top Drivers", width="large"),
            },
        )

    # =======================================================================
    # TAB 2: EMPLOYEE PROFILE
    # =======================================================================
    with tab2:
        emp_sorted = df_filt.sort_values("RiskProbability", ascending=False)
        labels = {
            r["EmployeeID"]: f"{r['EmployeeID']}  ·  {r['JobRole']}  ·  {r['RiskProbability']:.1%} ({r['RiskTier']})"
            for _, r in emp_sorted.iterrows()
        }
        sel_emp = st.selectbox(
            "Select employee (sorted by risk)",
            emp_sorted["EmployeeID"].tolist(),
            format_func=lambda e: labels[e],
        )
        row = df_all.loc[df_all["EmployeeID"] == sel_emp].iloc[0]
        p_val = float(row["RiskProbability"])
        tier_val = str(row["RiskTier"])
        bcol = TIER_COLORS[tier_val]
        outcome = "Left company" if row["Attrition"] == 1 else "Retained"

        pl, pr = st.columns([1.0, 1.4], gap="large")
        with pl:
            st.markdown(
                f"**{sel_emp}** &nbsp; "
                f'<span class="tier-tag" style="color:{bcol};">{tier_val} · {p_val:.1%}</span>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(build_risk_bullet(p_val, low_thr, high_thr), width="stretch")
            st.caption(f"Historical outcome: **{outcome}** · Cutoffs: Med {low_thr:.0%}, High {high_thr:.0%}")

            st.markdown("**Flagged factors**")
            for txt in row["ReasonCodes"]:
                st.markdown(f"- {txt}")

            st.markdown("**Suggested follow-up**")
            for txt in hr_actions(row, role_medians):
                st.markdown(f"- {txt}")

        with pr:
            st.markdown("**Profile summary**")
            profile_rows = [
                ("Department", row["Department"]),
                ("Job role", row["JobRole"]),
                ("Age / Marital status", f"{int(row['Age'])} / {row['MaritalStatus']}"),
                ("Monthly income", f"${int(row['MonthlyIncome']):,}"),
                ("Overtime", row["OverTime"]),
                ("Business travel", row["BusinessTravel"].replace("_", " ")),
                ("Years at company / role", f"{int(row['YearsAtCompany'])} / {int(row['YearsInCurrentRole'])}"),
                ("Years since promotion", f"{int(row['YearsSinceLastPromotion'])}"),
                ("Engagement composite", f"{row['EngagementCompositeScore']:.2f} / 4.00"),
                ("Job satisfaction", SAT_LABELS[int(row["JobSatisfaction"])]),
                ("Work-life balance", SAT_LABELS[int(row["WorkLifeBalance"])]),
                ("Education", EDU_LABELS[int(row["Education"])]),
            ]
            st.dataframe(
                pd.DataFrame(profile_rows, columns=["Field", "Value"]),
                hide_index=True,
                width="stretch",
            )

            st.markdown("**Individual log-odds drivers (Logistic Regression)**")
            cdf = (
                employee_contribs(pd.DataFrame([row[feature_cols]]), lr_full, feat_names)
                .head(12)
                .sort_values("Contribution")
            )
            bar_cols = [
                TIER_COLORS["High Risk"] if v > 0 else TIER_COLORS["Low Risk"]
                for v in cdf["Contribution"]
            ]
            fig_c = go.Figure(
                go.Bar(
                    x=cdf["Contribution"],
                    y=cdf["Feature"],
                    orientation="h",
                    marker_color=bar_cols,
                    hovertemplate="%{y}<br>Log-odds: %{x:+.3f}<extra></extra>",
                )
            )
            fig_c.add_vline(x=0, line_width=1, line_color=PALETTE["axis"])
            base_fig(fig_c, height=340, margin=dict(l=12, r=18, t=12, b=24))
            fig_c.update_xaxes(title_text="Log-odds shift vs. average employee (positive raises risk)")
            fig_c.update_yaxes(title_text=None)
            st.plotly_chart(fig_c, width="stretch")
            st.caption("Linear contributions indicate model associations rather than causal effects.")

    # =======================================================================
    # TAB 3: DEPARTMENTS
    # =======================================================================
    with tab3:
        dept_agg = (
            df_filt.groupby("Department", observed=False)
            .agg(
                Employees=("EmployeeID", "count"),
                ActualRate=("Attrition", "mean"),
                AvgPredRisk=("RiskProbability", "mean"),
                HighRisk=("RiskTier", lambda s: int((s == "High Risk").sum())),
                MediumRisk=("RiskTier", lambda s: int((s == "Medium Risk").sum())),
                LowRisk=("RiskTier", lambda s: int((s == "Low Risk").sum())),
            )
            .reset_index()
            .sort_values("AvgPredRisk", ascending=False)
        )

        r1l, r1r = st.columns(2, gap="large")
        with r1l:
            st.subheader("Predicted vs. actual by department")
            fig_d = go.Figure()
            fig_d.add_trace(
                go.Bar(
                    x=dept_agg["Department"], y=dept_agg["AvgPredRisk"],
                    name="Avg predicted risk", marker_color=PALETTE["slate"],
                    text=[f"{v:.1%}" for v in dept_agg["AvgPredRisk"]], textposition="outside",
                )
            )
            fig_d.add_trace(
                go.Bar(
                    x=dept_agg["Department"], y=dept_agg["ActualRate"],
                    name="Actual attrition", marker_color=PALETTE["steel"],
                    text=[f"{v:.1%}" for v in dept_agg["ActualRate"]], textposition="outside",
                )
            )
            max_r = max(float(dept_agg[["AvgPredRisk", "ActualRate"]].max().max()), 0.05)
            fig_d.update_layout(barmode="group")
            base_fig(fig_d, height=340, margin=dict(l=12, r=18, t=48, b=24))
            fig_d.update_yaxes(tickformat=".0%", range=[0, max_r * 1.24], title_text="Rate")
            st.plotly_chart(fig_d, width="stretch")

        with r1r:
            st.subheader("Risk tier headcount by department")
            fig_ds = go.Figure()
            for col_k, label_k in [("LowRisk", "Low Risk"), ("MediumRisk", "Medium Risk"), ("HighRisk", "High Risk")]:
                fig_ds.add_trace(
                    go.Bar(
                        x=dept_agg["Department"], y=dept_agg[col_k],
                        name=label_k, marker_color=TIER_COLORS[label_k],
                        text=dept_agg[col_k], textposition="inside",
                    )
                )
            fig_ds.update_layout(barmode="stack")
            base_fig(fig_ds, height=340, margin=dict(l=12, r=18, t=48, b=24))
            fig_ds.update_yaxes(title_text="Employees")
            st.plotly_chart(fig_ds, width="stretch")

        r2l, r2r = st.columns([1.25, 1.0], gap="large")
        role_agg = (
            df_filt.groupby(["Department", "JobRole"], observed=False)
            .agg(
                Employees=("EmployeeID", "count"),
                ActualLeft=("Attrition", "sum"),
                ActualRate=("Attrition", "mean"),
                AvgPredRisk=("RiskProbability", "mean"),
                HighRisk=("RiskTier", lambda s: int((s == "High Risk").sum())),
                AvgIncome=("MonthlyIncome", "mean"),
                OverTimeRate=("OverTime", lambda s: (s == "Yes").mean()),
            )
            .reset_index()
            .sort_values("AvgPredRisk", ascending=True)
        )
        with r2l:
            st.subheader("Average predicted risk by role")
            dept_colors = {
                "Sales": PALETTE["steel"],
                "Research & Development": PALETTE["slate"],
                "Human Resources": "#7C8B99",
            }
            fig_r = go.Figure()
            for dept in sorted(role_agg["Department"].unique()):
                sub = role_agg[role_agg["Department"] == dept]
                fig_r.add_trace(
                    go.Bar(
                        x=sub["AvgPredRisk"], y=sub["JobRole"],
                        name=dept, orientation="h",
                        marker_color=dept_colors.get(dept, PALETTE["slate"]),
                        text=[f"{r['AvgPredRisk']:.1%} (n={int(r['Employees'])})" for _, r in sub.iterrows()],
                        textposition="outside",
                    )
                )
            max_role = max(float(role_agg["AvgPredRisk"].max()), 0.05)
            base_fig(fig_r, height=400, margin=dict(l=12, r=24, t=48, b=24))
            fig_r.update_xaxes(tickformat=".0%", range=[0, max_role * 1.32], title_text="Avg predicted risk")
            fig_r.update_yaxes(categoryorder="array", categoryarray=role_agg["JobRole"].tolist())
            st.plotly_chart(fig_r, width="stretch")

        with r2r:
            st.subheader("Attrition by overtime")
            ot_dept = (
                df_filt.groupby(["Department", "OverTime"], observed=False)
                .agg(ActualRate=("Attrition", "mean"))
                .reset_index()
            )
            fig_ot = go.Figure()
            for ot_val, color_val in [("No", TIER_COLORS["Low Risk"]), ("Yes", TIER_COLORS["High Risk"])]:
                sub = ot_dept[ot_dept["OverTime"] == ot_val]
                fig_ot.add_trace(
                    go.Bar(
                        x=sub["Department"], y=sub["ActualRate"],
                        name=f"OverTime: {ot_val}", marker_color=color_val,
                        text=[f"{v:.1%}" for v in sub["ActualRate"]], textposition="outside",
                    )
                )
            max_ot = max(float(ot_dept["ActualRate"].max()), 0.05)
            fig_ot.update_layout(barmode="group")
            base_fig(fig_ot, height=400, margin=dict(l=12, r=18, t=48, b=24))
            fig_ot.update_yaxes(tickformat=".0%", range=[0, max_ot * 1.24], title_text="Actual attrition")
            st.plotly_chart(fig_ot, width="stretch")

        st.subheader("Role summary")
        rd_export = role_agg.sort_values("AvgPredRisk", ascending=False)[[
            "Department", "JobRole", "Employees", "ActualLeft",
            "ActualRate", "AvgPredRisk", "HighRisk", "OverTimeRate", "AvgIncome",
        ]].copy()
        rd_disp = rd_export.copy()
        for pct_col in ("ActualRate", "AvgPredRisk", "OverTimeRate"):
            rd_disp[pct_col] = rd_disp[pct_col] * 100.0

        rd_export.columns = [
            "Department", "Job Role", "Employees", "Actual Left",
            "Actual Rate", "Avg Predicted Risk", "High-Risk Count", "OverTime Rate", "Avg Monthly Income",
        ]
        rd_disp.columns = rd_export.columns

        st.dataframe(
            rd_disp,
            hide_index=True,
            width="stretch",
            column_config={
                "Employees": st.column_config.NumberColumn("Employees", format="%d"),
                "Actual Left": st.column_config.NumberColumn("Actual Left", format="%d"),
                "Actual Rate": st.column_config.NumberColumn("Actual Rate", format="%.1f%%"),
                "Avg Predicted Risk": st.column_config.NumberColumn("Avg Predicted Risk", format="%.1f%%"),
                "High-Risk Count": st.column_config.NumberColumn("High-Risk n", format="%d"),
                "OverTime Rate": st.column_config.NumberColumn("OverTime Rate", format="%.1f%%"),
                "Avg Monthly Income": st.column_config.NumberColumn("Avg Monthly Income", format="$%d"),
            },
        )
        st.download_button(
            "Export role summary CSV",
            data=rd_export.to_csv(index=False).encode("utf-8"),
            file_name="department_role_risk_summary.csv",
            mime="text/csv",
        )

    # =======================================================================
    # TAB 4: MODEL & WHAT-IF
    # =======================================================================
    with tab4:
        st.subheader("What-if simulator")
        st.markdown(
            '<div class="note">Baseline and scenario probabilities both use the full-dataset Logistic Regression fit for an apples-to-apples delta.</div>',
            unsafe_allow_html=True,
        )
        sim_id = st.selectbox(
            "Starting employee",
            df_filt.sort_values("RiskProbability", ascending=False)["EmployeeID"].tolist(),
            key="sim_emp",
        )
        b_row = df_all.loc[df_all["EmployeeID"] == sim_id].iloc[0]
        b_prob = float(b_row["FullModelProb"])
        b_tier = risk_tier_one(b_prob, low_thr, high_thr)

        inc_min = int(df_all["MonthlyIncome"].min())
        inc_max = int(df_all["MonthlyIncome"].max())
        inc_val = min(max(int(b_row["MonthlyIncome"]), inc_min), inc_max)
        t_opts = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
        trv_default = t_opts.index(b_row["BusinessTravel"]) if b_row["BusinessTravel"] in t_opts else 0

        s1, s2, s3 = st.columns(3)
        with s1:
            sim_ot = st.selectbox("Overtime", ["No", "Yes"], index=0 if b_row["OverTime"] == "No" else 1)
            sim_inc = st.slider("Monthly income ($)", inc_min, inc_max, inc_val, 250)
            sim_trv = st.selectbox("Business travel", t_opts, index=trv_default)
            sim_dst = st.slider("Distance from home (mi)", 1, 30, int(np.clip(b_row["DistanceFromHome"], 1, 30)))
        with s2:
            sim_js = st.slider("Job satisfaction (1–4)", 1, 4, int(b_row["JobSatisfaction"]))
            sim_es = st.slider("Environment satisfaction (1–4)", 1, 4, int(b_row["EnvironmentSatisfaction"]))
            sim_wlb = st.slider("Work-life balance (1–4)", 1, 4, int(b_row["WorkLifeBalance"]))
            sim_inv = st.slider("Job involvement (1–4)", 1, 4, int(b_row["JobInvolvement"]))
        with s3:
            sim_rs = st.slider("Relationship satisfaction (1–4)", 1, 4, int(b_row["RelationshipSatisfaction"]))
            sim_stk = st.slider("Stock option level (0–3)", 0, 3, int(b_row["StockOptionLevel"]))
            sim_pro = st.slider("Years since promotion", 0, 15, int(np.clip(b_row["YearsSinceLastPromotion"], 0, 15)))

        # Construct clean raw row dict before re-engineering features (avoids pandas dtype warnings)
        sim_dict = {c: b_row[c] for c in B["raw_cols"]}
        sim_dict.update({
            "OverTime": sim_ot,
            "MonthlyIncome": sim_inc,
            "BusinessTravel": sim_trv,
            "DistanceFromHome": sim_dst,
            "JobSatisfaction": sim_js,
            "EnvironmentSatisfaction": sim_es,
            "WorkLifeBalance": sim_wlb,
            "JobInvolvement": sim_inv,
            "RelationshipSatisfaction": sim_rs,
            "StockOptionLevel": sim_stk,
            "YearsSinceLastPromotion": sim_pro,
        })
        sim_prob = float(lr_full.predict_proba(engineer_features(pd.DataFrame([sim_dict]))[feature_cols])[0, 1])
        sim_tier = risk_tier_one(sim_prob, low_thr, high_thr)

        w1, w2, w3, w4 = st.columns([1, 1, 1, 1.4])
        w1.metric("Baseline", f"{b_prob:.1%}", b_tier)
        w2.metric("Scenario", f"{sim_prob:.1%}", f"{(sim_prob - b_prob) * 100:+.1f} pp", delta_color="inverse")
        w3.metric("Tier shift", f"{b_tier.split()[0]} → {sim_tier.split()[0]}")
        with w4:
            fig_s = go.Figure(
                go.Bar(
                    x=["Baseline", "Scenario"],
                    y=[b_prob, sim_prob],
                    marker_color=[TIER_COLORS[b_tier], TIER_COLORS[sim_tier]],
                    text=[f"{b_prob:.1%}", f"{sim_prob:.1%}"],
                    textposition="outside",
                )
            )
            fig_s.add_hline(y=low_thr, line_width=1.2, line_dash="dash", line_color=TIER_COLORS["Medium Risk"])
            fig_s.add_hline(y=high_thr, line_width=1.2, line_dash="dash", line_color=TIER_COLORS["High Risk"])
            base_fig(fig_s, height=220, margin=dict(l=12, r=12, t=18, b=20))
            fig_s.update_yaxes(range=[0, max(1.0, b_prob + 0.16, sim_prob + 0.16)], tickformat=".0%")
            st.plotly_chart(fig_s, width="stretch")

        st.divider()
        st.subheader("Global feature importance")
        fc1, fc2 = st.columns([1.4, 1.0])
        with fc1:
            imp_choice = st.selectbox("Model view", list(B["importances"].keys()))
        with fc2:
            top_k = st.slider("Features shown", 8, 25, 15, 1)

        idf = B["importances"][imp_choice].copy()
        if "Signed" in imp_choice:
            itop = (
                idf.assign(Abs=idf["Importance"].abs())
                .sort_values("Abs", ascending=False)
                .head(top_k)
                .sort_values("Importance")
            )
            fig_i = go.Figure(
                go.Bar(
                    x=itop["Importance"], y=itop["Feature"], orientation="h",
                    marker_color=[TIER_COLORS["High Risk"] if v > 0 else TIER_COLORS["Low Risk"] for v in itop["Importance"]],
                    hovertemplate="%{y}<br>Coef: %{x:+.3f}<extra></extra>",
                )
            )
            fig_i.add_vline(x=0, line_width=1, line_color=PALETTE["axis"])
            x_label = "Standardized coefficient (log-odds)"
        else:
            itop = idf.sort_values("Importance", ascending=False).head(top_k).sort_values("Importance")
            fig_i = go.Figure(
                go.Bar(
                    x=itop["Importance"], y=itop["Feature"], orientation="h",
                    marker_color=PALETTE["slate"],
                    hovertemplate="%{y}<br>Importance: %{x:.4f}<extra></extra>",
                )
            )
            x_label = "Importance"
        base_fig(fig_i, height=max(320, 24 * top_k + 60), margin=dict(l=12, r=20, t=16, b=26))
        fig_i.update_xaxes(title_text=x_label)
        st.plotly_chart(fig_i, width="stretch")

        st.divider()
        st.subheader("Model benchmark (80/20 stratified split @ 0.50)")
        bmd = bm_df.copy()
        for col in ("Accuracy", "Precision", "Recall"):
            bmd[col] = bmd[col] * 100.0
        bmd["5-Fold CV ROC-AUC"] = bmd.apply(lambda r: f"{r['CV Mean']:.4f} ± {r['CV Std']:.4f}", axis=1)
        bmd = bmd[[
            "Model", "Accuracy", "Precision", "Recall",
            "F1-Score", "ROC-AUC", "PR-AUC", "Brier Score", "5-Fold CV ROC-AUC",
        ]]
        st.dataframe(
            bmd,
            hide_index=True,
            width="stretch",
            column_config={
                "Accuracy": st.column_config.NumberColumn("Accuracy", format="%.1f%%"),
                "Precision": st.column_config.NumberColumn("Precision", format="%.1f%%"),
                "Recall": st.column_config.NumberColumn("Recall", format="%.1f%%"),
                "F1-Score": st.column_config.NumberColumn("F1", format="%.4f"),
                "ROC-AUC": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
                "PR-AUC": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
                "Brier Score": st.column_config.NumberColumn("Brier", format="%.4f"),
            },
        )

        rl, rr = st.columns(2, gap="large")
        y_test = B["y_test"]
        with rl:
            st.markdown("**ROC curves (test set)**")
            fig_roc = go.Figure()
            for nm, (fpr, tpr, auc_v) in B["roc_data"].items():
                is_champ = nm == "Logistic Regression (Calibrated)"
                fig_roc.add_trace(
                    go.Scatter(
                        x=fpr, y=tpr, mode="lines",
                        name=f"{nm} ({auc_v:.3f})",
                        line=dict(color=MODEL_COLORS.get(nm, PALETTE["slate"]), width=2.4 if is_champ else 1.4),
                    )
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1], y=[0, 1], mode="lines", name="Random (0.500)",
                    line=dict(dash="dash", color="rgba(148,163,184,0.7)", width=1.1),
                )
            )
            base_fig(fig_roc, height=360, margin=dict(l=12, r=16, t=18, b=30))
            fig_roc.update_layout(
                legend=dict(orientation="v", yanchor="bottom", y=0.02, xanchor="right", x=0.98, font=dict(size=10))
            )
            fig_roc.update_xaxes(title_text="False Positive Rate")
            fig_roc.update_yaxes(title_text="True Positive Rate")
            st.plotly_chart(fig_roc, width="stretch")

        with rr:
            st.markdown("**Precision-recall curves (test set)**")
            fig_pr = go.Figure()
            for nm, (rc, pc, ap_v) in B["pr_data"].items():
                is_champ = nm == "Logistic Regression (Calibrated)"
                fig_pr.add_trace(
                    go.Scatter(
                        x=rc, y=pc, mode="lines",
                        name=f"{nm} ({ap_v:.3f})",
                        line=dict(color=MODEL_COLORS.get(nm, PALETTE["slate"]), width=2.4 if is_champ else 1.4),
                    )
                )
            fig_pr.add_hline(
                y=float(y_test.mean()), line_dash="dash",
                line_color="rgba(148,163,184,0.7)", line_width=1.1,
                annotation_text=f"Baseline ({y_test.mean():.1%})", annotation_position="top right",
            )
            base_fig(fig_pr, height=360, margin=dict(l=12, r=16, t=18, b=30))
            fig_pr.update_layout(
                legend=dict(orientation="v", yanchor="top", y=0.98, xanchor="right", x=0.98, font=dict(size=10))
            )
            fig_pr.update_xaxes(title_text="Recall")
            fig_pr.update_yaxes(title_text="Precision")
            st.plotly_chart(fig_pr, width="stretch")

        st.markdown("**Threshold explorer & confusion matrix**")
        cl, cr = st.columns([1.0, 1.2], gap="large")
        with cl:
            sel_m = st.selectbox("Model", bm_df["Model"].tolist(), key="cm_m")
            eval_t = st.slider("Classification threshold", 0.10, 0.90, 0.50, 0.05, key="cm_t")
            preds_s = (B["test_probs"][sel_m] >= eval_t).astype(int)
            t1, t2 = st.columns(2)
            t1.metric("Accuracy", f"{accuracy_score(y_test, preds_s):.1%}")
            t2.metric("Precision", f"{precision_score(y_test, preds_s, zero_division=0):.1%}")
            t3, t4 = st.columns(2)
            t3.metric("Recall", f"{recall_score(y_test, preds_s, zero_division=0):.1%}")
            t4.metric("F1-score", f"{f1_score(y_test, preds_s, zero_division=0):.4f}")
            st.caption(f"Test split: {len(y_test)} employees ({int(y_test.sum())} left, {int((y_test == 0).sum())} stayed).")
        with cr:
            st.plotly_chart(
                build_confusion_heatmap(confusion_matrix(y_test, preds_s), sel_m, eval_t),
                width="stretch",
            )


if __name__ == "__main__":
    main()
