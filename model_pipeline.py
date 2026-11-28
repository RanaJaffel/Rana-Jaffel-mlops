
"""Machine Learning pipeline for customer churn prediction."""

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


# Configuration
DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

FEATURES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

TARGET = "Exited"


def charger(data_path=DATA_PATH):
    """Load the customer churn dataset."""
    data = pd.read_csv(data_path)
    print("Data loaded successfully.")
    return data


def prepare_data(data_path=DATA_PATH):
    """Prepare the dataset and normalize its features."""
    data = charger(data_path)

    # Remove columns that are not used by the model
    data = data.drop(
        columns=["Surname", "Geography", "RowNumber", "CustomerId"]
    )

    # Remove rows containing missing values
    data = data.dropna()

    # Encode Gender using a consistent mapping
    gender_mapping = {"Female": 0, "Male": 1}

    data["Gender"] = data["Gender"].map(gender_mapping)

    if data["Gender"].isna().any():
        raise ValueError("Unknown gender value found in the dataset.")

    # Separate features and target
    x = data[FEATURES]
    y = data[TARGET]

    # Split the dataset
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=1
    )

    # Fit the scaler only on training data
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # Save the fitted scaler for future predictions
    joblib.dump(scaler, SCALER_PATH)

    print("Data prepared successfully.")

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):
    """Train the Random Forest model."""
    if len(x_train) == 0:
        raise ValueError("Training data cannot be empty.")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=1
    )

    model.fit(x_train, y_train)

    print("Model trained successfully.")
    return model


def evaluate_model(model, x_test, y_test):
    """Evaluate the model accuracy."""
    if len(x_test) == 0:
        raise ValueError("Test data cannot be empty.")

    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")

    return accuracy


def save_model(model, model_path=MODEL_PATH):
    """Save the trained model."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path=MODEL_PATH):
    """Load the saved model."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict_model(model, customer_data, scaler_path=SCALER_PATH):
    """Predict churn for one or several customers."""
    # Convert input into a DataFrame if necessary
    if isinstance(customer_data, dict):
        customer_data = pd.DataFrame([customer_data])
    elif not isinstance(customer_data, pd.DataFrame):
        customer_data = pd.DataFrame(customer_data)

    # Check required features
    missing_columns = set(FEATURES) - set(customer_data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # Keep the same feature order used during training
    customer_data = customer_data[FEATURES].copy()

    # Apply the same gender encoding
    gender_mapping = {"Female": 0, "Male": 1}
    customer_data["Gender"] = customer_data["Gender"].replace(
        gender_mapping
    )

    if customer_data.isna().any().any():
        raise ValueError("Customer data contains missing or invalid values.")

    # Load the scaler fitted during training
    scaler = joblib.load(scaler_path)

    # Apply the same normalization
    customer_data_scaled = scaler.transform(customer_data)

    # Make predictions
    predictions = model.predict(customer_data_scaled)

    return predictions

