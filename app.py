import pandas as pd
import plotly.express as px
import streamlit as st
from attrition_analysis import load_data, train_and_compare

st.set_page_config(page_title="Attrition Risk Scoring", layout="wide")
st.title("Employee Attrition Risk Scoring — Palo Alto Networks")

df = load_data()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Employees", f"{len(df):,}")
c2.metric("Attrition Rate", f"{df['Attrition'].mean() * 100:.1f}%")
c3.metric("Median Monthly Income", f"${df['MonthlyIncome'].median():,.0f}")
c4.metric("OverTime Share", f"{(df['OverTime'] == 'Yes').mean() * 100:.1f}%")

tab1, tab2 = st.tabs(["EDA & Risk Drivers", "Model Comparison"])

with tab1:
    dept_attr = df.groupby("Department", as_index=False)["Attrition"].mean()
    dept_attr["Attrition %"] = dept_attr["Attrition"] * 100
    st.plotly_chart(px.bar(dept_attr, x="Department", y="Attrition %", title="Attrition Rate by Department"), use_container_width=True)

    if "OverTime" in df.columns:
        ot_attr = df.groupby("OverTime", as_index=False)["Attrition"].mean()
        ot_attr["Attrition %"] = ot_attr["Attrition"] * 100
        st.plotly_chart(px.bar(ot_attr, x="OverTime", y="Attrition %", title="Attrition Rate by OverTime"), use_container_width=True)

    st.dataframe(df.head(50), use_container_width=True)

with tab2:
    with st.spinner("Training models..."):
        results, _ = train_and_compare(df)
    st.dataframe(results, use_container_width=True)
