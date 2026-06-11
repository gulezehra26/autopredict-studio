import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


def train_regression_models(df, target_column, feature_columns):
    """
    Train regression models using selected features and target column.
    The best model is selected using R2 score.
    """

    X = df[feature_columns].copy()
    y = df[target_column].copy()

    # Clean target column
    y = y.replace([np.inf, -np.inf], np.nan)

    valid_rows = y.notna()
    X = X[valid_rows]
    y = y[valid_rows]

    # Remove text columns with too many unique values
    dropped_columns = []

    for column in X.select_dtypes(include=["object"]).columns:
        if X[column].nunique() > 20:
            dropped_columns.append(column)
            X = X.drop(columns=[column])

    # Convert text columns to numeric columns
    X = pd.get_dummies(X, drop_first=True)

    # Clean feature values
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    X = X.dropna(axis=1)

    if X.shape[1] > 500:
        raise ValueError(
            f"Too many features after encoding: {X.shape[1]}. "
            "Please select fewer columns or use a simpler dataset."
        )

    feature_names = X.columns.tolist()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=8,
            random_state=42
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=10,
            max_depth=8,
            random_state=42,
            n_jobs=-1
        )
    }

    results = []
    best_model = None
    best_model_name = ""
    best_score = -999

    for model_name, model in models.items():

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        results.append({
            "Model": model_name,
            "R2 Score": round(r2, 4),
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2)
        })

        if r2 > best_score:
            best_score = r2
            best_model = model
            best_model_name = model_name

    results_df = pd.DataFrame(results)

    os.makedirs("models", exist_ok=True)

    joblib.dump(best_model, "models/best_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(feature_names, "models/feature_names.pkl")
    joblib.dump(best_model_name, "models/best_model_name.pkl")
    joblib.dump(best_score, "models/best_score.pkl")

    return results_df, best_model_name, best_score, feature_names, dropped_columns


def predict_from_input(input_df):
    """
    Predict output using the saved best model.
    """

    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    feature_names = joblib.load("models/feature_names.pkl")

    input_df = pd.get_dummies(input_df, drop_first=True)

    # Match prediction input columns with training columns
    input_df = input_df.reindex(columns=feature_names, fill_value=0)

    input_df = input_df.replace([np.inf, -np.inf], np.nan)
    input_df = input_df.fillna(0)

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)

    return prediction[0]