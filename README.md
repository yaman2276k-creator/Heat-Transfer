# COPLA Furnace Efficiency Predictor - Quick Start

This repository contains a small ML training script and a Streamlit app to predict
the percentage fuel saved (%_fuel_saved_(of_60_kg_per_h)) for a COPLA industrial furnace.

## Files included
- train_model.py      : Train a model locally (expects `air_preheat_150_rows.csv` in same folder).
- streamlit_app.py    : Streamlit web app for batch and single-sample predictions.
- requirements.txt    : Python dependencies.
- (model file not included) You should produce `model_pipeline.pkl` by running training or use the model from Colab outputs.

## Quick usage (recommended via Google Colab)
1. Open Google Colab and upload your dataset `air_preheat_150_rows.csv`.
2. Run a training cell (example in repository README) to generate `model_pipeline.pkl` inside `outputs/`.
3. Download `outputs/model_pipeline.pkl` and add it to the project root (same folder as streamlit_app.py).
4. Install dependencies and run the app locally:
   ```bash
   pip install -r requirements.txt
   streamlit run streamlit_app.py
   ```
5. Or create a GitHub repo with these files + `model_pipeline.pkl` and deploy to Streamlit Cloud (https://streamlit.io/cloud).

## Notes
- Ensure your CSV feature columns exactly match the names used during training.
- If you trained using different features, either retrain or edit the app to accept those column names.
