import streamlit as st
import pandas as pd
import os

st.set_page_config(
    page_title="Crop AI Dashboard",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 Global Crop Recommendation Dashboard")
st.write("Explore crop and soil information from the dataset.")

DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    "data",
    "crop_recommendation_geo.csv"
)

df = pd.read_csv(DATA_PATH)

st.metric("Total Records", f"{len(df):,}")
st.metric("Crop Classes", df["label"].nunique())
st.metric("Soil & Weather Features", len(df.columns) - 2)

st.subheader("Crop Distribution")
st.bar_chart(df["label"].value_counts())

st.subheader("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)
