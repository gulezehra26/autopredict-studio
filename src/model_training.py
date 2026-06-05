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


def train_regression_models(df, target_column):
    
    #Train regression models and select the best model using R2 score.

    # Separate input features and output target
    X = df.drop(columns=[target_column])
    y = df[target_column]
    # Clean target values
    y = y.replace([np.inf, -np.inf], np.nan)

    valid_rows = y.notna()
    X = X[valid_rows]
    y = y[valid_rows]

    # Remove text columns with too many unique values
    for column in X.select_dtypes(include=["object"]).columns:

        unique_count = X[column].nunique()

    # Drop high cardinality text columns
        if unique_count > 20:
            X = X.drop(columns=[column])

    # Convert remaining categorical columns into numeric columns
    X = pd.get_dummies(X, drop_first=True)
    # Replace infinite values with NaN
    X = X.replace([np.inf, -np.inf], np.nan)

    # Fill remaining missing numeric values with median
    X = X.fillna(X.median(numeric_only=True))

    # Remove any columns that still contain invalid values
    X = X.dropna(axis=1)

    # Safety check after encoding
    if X.shape[1] > 500:
        raise ValueError(
            f"Too many features after encoding: {X.shape[1]}. "
            "Please upload a simpler dataset."
        )

    # Save feature names after one-hot encoding
    feature_names = X.columns.tolist()

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split data into training and testing parts
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42
    )

    # Define lightweight regression models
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

    # Train and evaluate each model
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

        # Select best model
        if r2 > best_score:
            best_score = r2
            best_model = model
            best_model_name = model_name

    results_df = pd.DataFrame(results)

    # Create models folder if it does not exist
    os.makedirs("models", exist_ok=True)

    # Save best model and scaler
    joblib.dump(best_model, "models/best_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(feature_names, "models/feature_names.pkl")

    return results_df, best_model_name, best_score, feature_names