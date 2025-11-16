# train_model.py
import pandas as pd
import joblib, os
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GridSearchCV, cross_val_predict
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

DATA_PATH = "air_preheat_150_rows.csv"  # put your CSV here
TARGET = "%_fuel_saved_(of_60_kg_per_h)"

if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    num_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    preproc = ColumnTransformer([("num", num_pipeline, num_cols)])

    ridge_pipe = Pipeline([("preproc", preproc), ("model", Ridge())])
    rf_pipe = Pipeline([("preproc", preproc), ("model", RandomForestRegressor(random_state=42))])

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    ridge_gs = GridSearchCV(ridge_pipe, {"model__alpha":[0.1,1,10]}, cv=cv, scoring="r2", n_jobs=-1).fit(X,y)
    rf_gs = GridSearchCV(rf_pipe, {"model__n_estimators":[100], "model__max_depth":[5,None]}, cv=cv, scoring="r2", n_jobs=-1).fit(X,y)

    best = rf_gs if rf_gs.best_score_ > ridge_gs.best_score_ else ridge_gs
    print("Selected best:", "RandomForest" if best is rf_gs else "Ridge", "CV R2:", best.best_score_)

    y_pred = cross_val_predict(best.best_estimator_, X, y, cv=cv, n_jobs=-1)
    rmse = mean_squared_error(y, y_pred, squared=False)
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    print("Final CV RMSE:", rmse, "MAE:", mae, "R2:", r2)

    best_est = best.best_estimator_
    best_est.fit(X, y)
    os.makedirs("outputs", exist_ok=True)
    joblib.dump(best_est, "outputs/model_pipeline.pkl")
    print("Model saved to outputs/model_pipeline.pkl")
