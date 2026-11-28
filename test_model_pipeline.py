
"""Unit tests for the customer churn machine learning pipeline."""

import numpy as np
import pandas as pd
import pytest

from model_pipeline import (
    charger,
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict_model,
)


@pytest.fixture
def dataset_path(tmp_path):
    """Create a temporary customer churn dataset."""

    data = pd.DataFrame({
        "RowNumber": range(1, 101),
        "CustomerId": range(1001, 1101),
        "Surname": [f"Client{i}" for i in range(100)],
        "Geography": ["France", "Spain"] * 50,
        "Gender": ["Male", "Female"] * 50,
        "CreditScore": [600 + i % 100 for i in range(100)],
        "Age": [25 + i % 40 for i in range(100)],
        "Tenure": [i % 10 for i in range(100)],
        "Balance": [1000.0 + i * 100 for i in range(100)],
        "NumOfProducts": [1 + i % 3 for i in range(100)],
        "HasCrCard": [i % 2 for i in range(100)],
        "IsActiveMember": [(i + 1) % 2 for i in range(100)],
        "EstimatedSalary": [30000.0 + i * 1000 for i in range(100)],
        "Exited": [i % 2 for i in range(100)],
    })

    path = tmp_path / "test_churn.csv"
    data.to_csv(path, index=False)

    return str(path)


@pytest.fixture
def prepared_data(dataset_path):
    """Prepare the dataset."""
    return prepare_data(dataset_path)


@pytest.fixture
def trained_model(prepared_data):
    """Train a model using prepared data."""
    x_train, _, y_train, _ = prepared_data
    return train_model(x_train, y_train)


# Tests for charger()

def test_charger_normal(dataset_path):
    data = charger(dataset_path)

    assert isinstance(data, pd.DataFrame)
    assert len(data) == 100


def test_charger_missing_file():
    with pytest.raises(FileNotFoundError):
        charger("fichier_inexistant.csv")


# Tests for prepare_data()

def test_prepare_data_normal(prepared_data):
    x_train, x_test, y_train, y_test = prepared_data

    assert len(x_train) > 0
    assert len(x_test) > 0
    assert len(y_train) > 0
    assert len(y_test) > 0


def test_prepare_data_missing_file():
    with pytest.raises(FileNotFoundError):
        prepare_data("fichier_inexistant.csv")


# Tests for train_model()

def test_train_model_normal(trained_model):
    assert trained_model is not None
    assert hasattr(trained_model, "predict")


def test_train_model_empty_data():
    with pytest.raises(ValueError):
        train_model(np.empty((0, 9)), np.array([]))


# Tests for evaluate_model()

def test_evaluate_model_normal(prepared_data, trained_model):
    _, x_test, _, y_test = prepared_data

    accuracy = evaluate_model(trained_model, x_test, y_test)

    assert 0 <= accuracy <= 1


def test_evaluate_model_incompatible_data(prepared_data, trained_model):
    _, x_test, _, y_test = prepared_data

    with pytest.raises(ValueError):
        evaluate_model(trained_model, x_test, y_test[:-1])


# Tests for save_model()

def test_save_model_normal(tmp_path, trained_model):
    model_path = tmp_path / "test_model.joblib"

    save_model(trained_model, str(model_path))

    assert model_path.exists()


def test_save_model_invalid_path(trained_model):
    with pytest.raises(FileNotFoundError):
        save_model(
            trained_model,
            "dossier_inexistant/model.joblib"
        )


# Tests for load_model()

def test_load_model_normal(tmp_path, trained_model):
    model_path = tmp_path / "test_model.joblib"

    save_model(trained_model, str(model_path))
    loaded_model = load_model(str(model_path))

    assert loaded_model is not None
    assert hasattr(loaded_model, "predict")


def test_load_model_missing_file():
    with pytest.raises(FileNotFoundError):
        load_model("modele_inexistant.joblib")


# Tests for predict_model()

def test_predict_model_normal(dataset_path, trained_model):
    data = charger(dataset_path)

    customer = data.drop(
        columns=["RowNumber", "CustomerId", "Surname", "Exited"]
    ).iloc[[0]]

    prediction = predict_model(trained_model, customer)

    assert prediction is not None
    assert len(prediction) == 1
    assert prediction[0] in [0, 1]


def test_predict_model_invalid_data(trained_model):
    customer = np.array([[100]])

    with pytest.raises((ValueError, KeyError)):
        predict_model(trained_model, customer)
