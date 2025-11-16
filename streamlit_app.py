# streamlit_app.py
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

st.set_page_config(page_title="COPLA Furnace Efficiency Chatbot", layout="wide")
st.title("COPLA Industrial Furnace Efficiency Chatbot")

st.markdown(
    "Upload CSV (features only) or enter single-sample parameters (key=value) to predict `%_fuel_saved_(of_60_kg_per_h)`."
)

@st.cache_resource
def load_model(path="model_pipeline.pkl"):
    try:
        model = joblib.load(path)
        return model
    except Exception as e:
        st.error(f"Model not found at {path}: {e}")
        return None

model = load_model()

col1, col2 = st.columns(2)

with col1:
    st.header("Batch prediction (CSV)")
    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.write("Preview:", df.head())
        if st.button("Predict CSV"):
            try:
                preds = model.predict(df)
                df_out = df.copy()
                df_out["predicted_%_fuel_saved"] = preds
                st.dataframe(df_out.head(20))
                st.download_button("Download predictions", df_out.to_csv(index=False).encode("utf-8"), "predictions.csv")
            except Exception as e:
                st.error(f"Prediction failed: {e}")

with col2:
    st.header("Single sample (chat-style)")
    sample = st.text_area("Enter comma-separated key=value pairs", value="Tair_in_k=650, ΔT_K=350, ΔQ_air_kJ_per_h=140700, Fuel_saved_ΔM_f_kg_per_h=5")
    if st.button("Predict sample"):
        try:
            entries = [x.strip() for x in sample.split(",")]
            data = {}
            for e in entries:
                if "=" in e:
                    k,v = e.split("=",1)
                    data[k.strip()] = float(v)
            df_row = pd.DataFrame([data])
            st.write("Parsed sample:", df_row)
            pred = model.predict(df_row)[0]
            st.success(f"Predicted % fuel saved: {pred:.4f} (of 60 kg/h)")
        except Exception as e:
            st.error(f"Failed to parse/predict: {e}")

if st.button("Show sample training columns and instructions"):
    st.info("Make sure the feature column names in your CSV match the ones in the training data. If you trained the model with columns: Tair_in_k, ΔT_K, ΔQ_air_kJ_per_h, ΔQ_air_MJ_per_h, Fuel_saved_ΔM_f_kg_per_h — include those in the same format.")
